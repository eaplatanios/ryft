//! Compare incremental behavior scores, action replay and a learner update on the same two histories, and score a
//! rollout through a renderer from its sampled tokens.

use std::slice::from_ref;

use pretty_assertions::assert_eq;
use ryft_core::{
    Array, DataType, Exp, FillLike, Mul, Neg, Parameterized, Reduce, ReductionKind, Softmax, Sub, differentiate_at,
};
use ryft_models::{DecoderInputs, Inkling2Cache, Inkling2Configuration, Inkling2Decoder, scoring};
use ryft_optimizers::Optimizable;
use ryft_sequences::{
    Conversation, HuggingFaceTokenizer, InklingRenderer, InklingTemplate, Message, Projection, RenderedConversation,
    Renderer, ResponseTokens, Role, SpecialTokenEncoding, TokenId, Tokenizer,
};

/// Definition of a `tokenizer.json` with one token for each character of the rollout, the merged token `ll` and the
/// special tokens of Inkling 2.
const TOKENIZER: &str = r#"{
    "added_tokens": [
        {"id": 20, "content": "<|message_user|>", "special": true},
        {"id": 21, "content": "<|message_model|>", "special": true},
        {"id": 22, "content": "<|message_system|>", "special": true},
        {"id": 23, "content": "<|message_tool|>", "special": true},
        {"id": 24, "content": "<|content_text|>", "special": true},
        {"id": 25, "content": "<|content_image|>", "special": true},
        {"id": 26, "content": "<|content_thinking|>", "special": true},
        {"id": 27, "content": "<|content_xml|>", "special": true},
        {"id": 28, "content": "<|content_invoke_tool_json|>", "special": true},
        {"id": 29, "content": "<|content_invoke_tool_text|>", "special": true},
        {"id": 30, "content": "<|content_tool_error|>", "special": true},
        {"id": 31, "content": "<|end_message|>", "special": true},
        {"id": 32, "content": "<|content_model_end_sampling|>", "special": true},
        {"id": 33, "content": "<|unused_200054|>", "special": true}
    ],
    "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false},
    "decoder": {"type": "ByteLevel"},
    "model": {
        "type": "BPE",
        "vocab": {
            ".": 0, "0": 1, "9": 2, ":": 3, "H": 4, "T": 5, "e": 6, "f": 7, "g": 8, "h": 9, "i": 10, "k": 11, "l": 12,
            "n": 13, "o": 14, "r": 15, "t": 16, "v": 17, "Ġ": 18, "ll": 19
        },
        "merges": [["l", "l"]]
    }
}"#;

/// Keeps the loop, local and global attention, routed experts and a padded vocabulary small enough for eager AD. The
/// vocabulary has `vocabulary_size` tokens, of which the first `usable_vocabulary_size` are usable.
fn configuration(vocabulary_size: usize, usable_vocabulary_size: usize) -> Inkling2Configuration {
    let json = format!(
        r#"{{"text_config": {{
        "hidden_size": 8, "num_hidden_layers": 3, "vocab_size": {vocabulary_size},
        "unpadded_vocab_size": {usable_vocabulary_size},
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4, "swa_num_attention_heads": 2,
        "swa_num_key_value_heads": 1, "swa_head_dim": 4, "d_rel": 2, "rel_extent": 4, "sliding_window_size": 3,
        "local_layer_ids": [0, 2], "log_scaling_n_floor": 4, "log_scaling_alpha": 0.1,
        "rms_norm_eps": 1e-6, "qk_l2_clip_threshold": 2.5, "rel_l2_clip_threshold": 1.5,
        "sconv_kernel_size": 2, "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 1,
        "n_routed_experts": 3, "num_experts_per_tok": 2, "intermediate_size": 8, "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0, "route_scale": 2.0,
        "loop_config": {{"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 2}}
    }}}}"#,
    );
    Inkling2Configuration::from_json(&json).unwrap().with_compute_type(DataType::F32).unwrap()
}

/// Forks after the shared prompt. Each branch feeds its first action and any observation back into the same
/// decoder before scoring the continuation. Use the entire usable vocabulary with no sampling transformations.
fn behavior(configuration: &Inkling2Configuration, decoder: &Inkling2Decoder<Array>, observation: i32) -> Vec<f32> {
    let model = configuration.bind(decoder).unwrap();
    let extend = |cache: &Inkling2Cache<Array>, tokens: Vec<i32>| {
        let length = tokens.len();
        let start = cache.lengths().elements::<i32>().unwrap()[0];
        let inputs = DecoderInputs::new(
            Array::matrix(1, length, tokens).unwrap(),
            Array::matrix(1, length, (start..start + length as i32).collect()).unwrap(),
            Array::matrix(1, length, vec![0i32; length]).unwrap(),
            Array::matrix(1, length, vec![true; length]).unwrap(),
        );
        let rows = Array::vector(vec![length as i32 - 1]).unwrap();
        model.extend(&inputs, cache, &rows, None).unwrap()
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
    let configuration = configuration(16, 13);
    let decoder = Inkling2Decoder::random(&configuration, 7).unwrap();
    let recorded = behavior(&configuration, &decoder, 7);

    // Token 7 is a tool observation. It conditions only the first branch's second action.
    let changed = behavior(&configuration, &decoder, 6);
    assert_eq!(changed[0], recorded[0]);
    assert!((changed[1] - recorded[1]).abs() > 1e-4);
    assert_eq!(changed[2..], recorded[2..]);

    // Keep the original action identifiers. The observation's own prediction has zero weight and its hidden
    // state supplies the score for the following action. No prediction crosses the packed document boundary.
    let with_tool = RenderedConversation::new(vec![1, 2, 3, 7, 9], vec![false, false, true, false, true]).unwrap();
    let direct = RenderedConversation::new(vec![1, 2, 4, 8], vec![false, false, true, true]).unwrap();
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
        let states = scoring::select_rows(&model.hidden_states(&inputs, None).unwrap(), &rows).unwrap();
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
                let states = scoring::select_rows(&model.hidden_states(&inputs, None)?, &rows)?;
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
    let update = gradient.try_map_parameters(|g| Mul::mul(&g, &g.fill_like(-1e-4f32)?)).unwrap();
    let published = decoder.clone().apply_update(update).unwrap();
    let updated = ratios(&published);
    assert!(updated.iter().any(|ratio| (ratio - 1.).abs() > 1e-3));
    let rescored = behavior(&configuration, &published, 7);
    for ((new, old), ratio) in rescored.iter().zip(&recorded).zip(updated) {
        assert!(((new - old).exp() - ratio).abs() < 1e-4);
    }
    assert_eq!(behavior(&configuration, &decoder, 7), recorded);
}

#[test]
fn test_inkling_2_sampled_token_rollout() {
    let configuration = configuration(36, 34);
    let decoder = Inkling2Decoder::random(&configuration, 7).unwrap();
    let model = configuration.bind(&decoder).unwrap();
    let renderer =
        InklingRenderer::new(HuggingFaceTokenizer::from_json(TOKENIZER).unwrap(), InklingTemplate::V2).unwrap();
    let encode = |text: &str| renderer.tokenizer().encode(text, SpecialTokenEncoding::Parse).unwrap();

    // The policy keeps one cache for the episode. Each prompt extends the tokens that the policy has read, so the cache
    // takes only the new ones, and the state after them scores the next action.
    let mut cache = Inkling2Cache::zeros(&configuration, 1, 64).unwrap();
    let mut context = Vec::<TokenId>::new();
    let mut cached = 0;
    let mut recorded = Vec::new();
    let mut conversation = Conversation::new(vec![Message::text(Role::User, "Hi")]);
    let mut respelled = conversation.clone();

    // The policy continues an authored `hel` with `lo`. Encoding `hello` would merge the last token of the prompt
    // with the first action. The policy samples the entire second response.
    for (prefix, continuation, observation) in
        [(Some("hel"), "lo", Some("gone")), (None, "<|message_model|><|content_text|>fine", None)]
    {
        let base = renderer.render_prompt(&conversation).unwrap();
        let continued = prefix.map(|prefix| {
            let message = Message::text(Role::Assistant, prefix).with_is_complete(false);
            renderer.render_prompt(&conversation.clone().with_message(message)).unwrap()
        });
        let prompt = continued.as_ref().unwrap_or(&base);

        context.extend_from_slice(prompt.tokens().strip_prefix(context.as_slice()).unwrap());
        let sampled = [encode(continuation), encode("<|end_message|><|content_model_end_sampling|>")].concat();
        for &action in &sampled {
            let tokens = &context[cached..];
            let positions = (cached as i32..context.len() as i32).collect();
            let inputs = DecoderInputs::new(
                Array::matrix(1, tokens.len(), tokens.iter().map(|&token| token as i32).collect()).unwrap(),
                Array::matrix(1, tokens.len(), positions).unwrap(),
                Array::matrix(1, tokens.len(), vec![0i32; tokens.len()]).unwrap(),
                Array::matrix(1, tokens.len(), vec![true; tokens.len()]).unwrap(),
            );
            let rows = Array::vector(vec![tokens.len() as i32 - 1]).unwrap();
            let (state, next) = model.extend(&inputs, &cache, &rows, None).unwrap();
            let logits = model.project(&state).unwrap();
            let labels = Array::vector(vec![action as i32]).unwrap();
            let loss = logits.softmax_cross_entropy_with_integer_labels(&labels, 1).unwrap();
            recorded.push(-loss.elements::<f32>().unwrap()[0]);
            cache = next;
            cached = context.len();
            context.push(action);
        }

        let (response, _) = renderer.response_parser(prompt).unwrap().parse(&sampled).unwrap();
        respelled = respelled.with_message(response.clone());
        let response_tokens = ResponseTokens::from_prompts(&base, prompt, sampled).unwrap();
        conversation = conversation.with_message(response.with_response_tokens(response_tokens));
        if let Some(observation) = observation {
            respelled = respelled.with_message(Message::text(Role::User, observation));
            conversation = conversation.with_message(Message::text(Role::User, observation));
        }
    }

    // The episode is one sequence that holds exactly the tokens that the policy read and sampled. Rendering the parsed
    // responses instead merges the two `l` tokens, which gives the learner a context that the policy never had.
    let (episode, alignment) = renderer.render_with_alignment(&conversation).unwrap().into_parts();
    let episode = episode.into_rendered();
    assert_eq!(episode, renderer.render(&conversation).unwrap());
    assert_eq!(episode.tokens(), context);
    assert_eq!(episode.sampled_spans(), &[39..43, 50..58]);
    assert_eq!(&episode.supervision()[34..43], &[true; 9]);
    assert_eq!(renderer.render(&respelled).unwrap().tokens().len(), context.len() - 1);

    // The alignment covers the entire message, including the authored prefix.
    for (message, span) in [(1, 34..43), (3, 50..58)] {
        let ranges = alignment.targets(from_ref(&(message..message + 1)), Projection::Contained);
        assert_eq!(ranges.as_deref(), Ok(from_ref(&span)));
    }

    // The sampled spans are the actions. The learner scores each one from the state of the token before it and gets
    // the scores that the policy recorded.
    let (rows, labels): (Vec<_>, Vec<_>) = episode
        .sampled_spans()
        .iter()
        .flat_map(|span| span.clone())
        .map(|position| (position as i32 - 1, episode.tokens()[position] as i32))
        .unzip();
    let (inputs, _) = DecoderInputs::pack(&[episode], context.len()).unwrap();
    let rows = Array::vector(rows).unwrap();
    let states = scoring::select_rows(&model.hidden_states(&inputs, None).unwrap(), &rows).unwrap();
    let scores = model.score(&states, &Array::vector(labels).unwrap(), 5).unwrap().elements::<f32>().unwrap();
    assert_eq!(scores.len(), recorded.len());
    for (score, behavior) in scores.iter().zip(&recorded) {
        assert!((score - behavior).abs() < 1e-4, "score {score} vs {behavior}");
    }
}
