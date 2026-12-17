//! Compare incremental behavior scores, action replay and a learner update on the same two histories.

use pretty_assertions::assert_eq;
use ryft_core::{
    Array, DataType, Exp, FillLike, Mul, Neg, Parameterized, Reduce, ReductionKind, Softmax, Sub, differentiate_at,
};
use ryft_models::{
    DecoderInputs, Inkling2Cache, Inkling2Configuration, Inkling2Decoder, RenderedConversation, scoring,
};
use ryft_optimizers::apply_updates;

/// Keeps the loop, local and global attention, routed experts and a padded vocabulary small enough for eager AD.
fn configuration() -> Inkling2Configuration {
    let json = r#"{"text_config": {
        "hidden_size": 8, "num_hidden_layers": 3, "vocab_size": 16, "unpadded_vocab_size": 13,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4, "swa_num_attention_heads": 2,
        "swa_num_key_value_heads": 1, "swa_head_dim": 4, "d_rel": 2, "rel_extent": 4, "sliding_window_size": 3,
        "local_layer_ids": [0, 2], "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6, "qk_l2_clip_threshold": 2.5, "rel_l2_clip_threshold": 1.5,
        "sconv_kernel_size": 2, "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 1,
        "n_routed_experts": 3, "num_experts_per_tok": 2, "intermediate_size": 8, "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0, "route_scale": 2.0,
        "loop_config": {"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 2}
    }}"#;
    Inkling2Configuration::from_json(json).unwrap().with_compute_type(DataType::F32)
}

/// Forks after the shared prompt. Each branch feeds its first action and any observation back into the same
/// decoder before scoring the continuation. Use the entire usable vocabulary with no sampling transformations.
fn behavior(configuration: &Inkling2Configuration, decoder: &Inkling2Decoder<Array>, observation: i32) -> Vec<f32> {
    let model = configuration.bind(decoder).unwrap();
    let extend = |cache: &Inkling2Cache<Array>, tokens: Vec<i32>| {
        let length = tokens.len();
        let tokens = Array::matrix(1, length, tokens).unwrap();
        let active = Array::matrix(1, length, vec![true; length]).unwrap();
        let rows = Array::vector(vec![length as i32 - 1]).unwrap();
        model.extend(&tokens, &active, cache, &rows).unwrap()
    };
    let score = |state: &Array, token: i32| {
        let logits = model.project(state).unwrap();
        let labels = Array::vector(vec![token]).unwrap();
        let loss = logits.softmax_cross_entropy_with_integer_labels(&labels, 1).unwrap();
        -loss.elements::<f32>().unwrap()[0]
    };

    let cache = Inkling2Cache::zeros(configuration, 1, 5).unwrap();
    let (first, prompt) = extend(&cache, vec![1, 2]);
    let (with_tool, _) = extend(&prompt, vec![3, observation]);
    let (direct, _) = extend(&prompt, vec![4]);
    vec![score(&first, 3), score(&with_tool, 9), score(&first, 4), score(&direct, 8)]
}

#[test]
fn test_inkling_2_action_replay() {
    let configuration = configuration();
    let decoder = Inkling2Decoder::random(&configuration, 7).unwrap();
    let recorded = behavior(&configuration, &decoder, 7);

    // Token 7 is a tool observation. It conditions only the first branch's second action.
    let changed = behavior(&configuration, &decoder, 6);
    assert_eq!(changed[0], recorded[0]);
    assert!((changed[1] - recorded[1]).abs() > 1e-4);
    assert_eq!(changed[2..], recorded[2..]);

    // Keep the original action identifiers. The observation's own prediction has zero weight and its hidden
    // state supplies the score for the following action. No prediction crosses the packed document boundary.
    let with_tool =
        RenderedConversation::new(vec![1, 2, 3, 7, 9], vec![false, false, true, false, true], vec![]).unwrap();
    let direct = RenderedConversation::new(vec![1, 2, 4, 8], vec![false, false, true, true], vec![]).unwrap();
    let (inputs, targets) = DecoderInputs::pack(&[with_tool, direct], 9).unwrap();
    let weights = targets.weights().elements::<f32>().unwrap();
    let labels = targets.labels().elements::<i32>().unwrap();
    let (rows, actions): (Vec<_>, Vec<_>) = weights
        .iter()
        .enumerate()
        .filter_map(|(row, &weight)| (weight > 0.).then_some((row as i32, labels[row])))
        .unzip();
    assert_eq!(rows, vec![1, 3, 6, 7]);
    assert_eq!(actions, vec![3, 9, 4, 8]);

    let rows = Array::vector(rows).unwrap();
    let labels = Array::vector(actions).unwrap();
    let ratios = |decoder: &Inkling2Decoder<Array>| {
        let model = configuration.bind(decoder).unwrap();
        let states = scoring::select_rows(&model.hidden_states(&inputs).unwrap(), &rows).unwrap();
        let scores = model.score(&states, &labels, 5).unwrap();
        scores
            .elements::<f32>()
            .unwrap()
            .iter()
            .zip(&recorded)
            .map(|(p, q)| (p - q).exp())
            .collect::<Vec<_>>()
    };
    for ratio in ratios(&decoder) {
        assert!((ratio - 1.).abs() < 1e-4, "ratio {ratio}");
    }

    // Only the decoder is differentiated. Behavior log probabilities and advantages are fixed observations.
    let learner = |scores: Vec<f32>| {
        let behavior = Array::vector(scores).unwrap();
        let advantages = Array::vector(vec![1f32, 1., -0.5, -0.5]).unwrap();
        differentiate_at(decoder.clone())
            .with_captures((inputs.clone(), rows.clone(), labels.clone(), behavior, advantages))
            .value_and_gradient(|decoder, (inputs, rows, labels, behavior, advantages)| {
                let model = configuration.bind(&decoder)?;
                let states = scoring::select_rows(&model.hidden_states(&inputs)?, &rows)?;
                let current = model.score(&states, &labels, 5)?;
                let ratios = Sub::sub(&current, &behavior)?.exp()?;
                Mul::mul(&advantages, &ratios)?.reduce(&[0], ReductionKind::Sum)?.neg()
            })
            .unwrap()
    };

    // At unit ratios the gradient is that of signed, summed cross entropy. Halving one stored probability
    // doubles exactly that action's contribution. This oracle projects every position and class in one pass.
    let oracle = |weight: f32| {
        let weights = Array::matrix(1, 9, vec![0f32, 1., 0., weight, 0., 0., -0.5, -0.5, 0.]).unwrap();
        differentiate_at(decoder.clone())
            .with_captures((inputs.clone(), targets.labels().clone(), weights))
            .gradient(|decoder, (inputs, labels, weights)| {
                let logits = configuration.bind(&decoder)?.logits(&inputs)?;
                let losses = logits.softmax_cross_entropy_with_integer_labels(&labels, 2)?;
                Mul::mul(&losses, &weights)?.reduce(&[0, 1], ReductionKind::Sum)
            })
            .unwrap()
    };

    let (loss, gradient) = learner(recorded.clone());
    assert!((loss.elements::<f32>().unwrap()[0] + 1.).abs() < 1e-4);
    let mut perturbed = recorded.clone();
    perturbed[1] -= std::f32::consts::LN_2;
    let (loss, doubled) = learner(perturbed);
    assert!((loss.elements::<f32>().unwrap()[0] + 2.).abs() < 1e-4);
    for (actual, expected) in [(&gradient, oracle(1.)), (&doubled, oracle(2.))] {
        for ((path, leaf), reference) in actual.named_parameters().zip(expected.parameters()) {
            let values = leaf.elements::<f32>().unwrap();
            let targets = reference.elements::<f32>().unwrap();
            assert_eq!(values.len(), targets.len());
            for (&value, target) in values.iter().zip(targets) {
                assert!((value - target).abs() < 1e-4 * (1. + target.abs()), "{path}: {value} vs {target}");
            }
        }
    }

    // Publish an independent updated realization. Readers pinned to the original still reproduce the rollout.
    let updates = gradient.try_map_parameters(|g| Mul::mul(&g, &g.fill_like(-1e-4f32)?)).unwrap();
    let published = apply_updates(decoder.clone(), updates).unwrap();
    let updated = ratios(&published);
    assert!(updated.iter().any(|ratio| (ratio - 1.).abs() > 1e-3));
    let rescored = behavior(&configuration, &published, 7);
    for ((new, old), ratio) in rescored.iter().zip(&recorded).zip(updated) {
        assert!(((new - old).exp() - ratio).abs() < 1e-4);
    }
    assert_eq!(behavior(&configuration, &decoder, 7), recorded);
}
