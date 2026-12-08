"""Unit and live coverage for the Ryft/JAX differential-testing harness."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from ryft.jax import differential_testing
from ryft.jax.differential_testing import (
    SCHEMA,
    CaseComparison,
    DifferentialObservation,
    StableHloCollective,
    StagingObservation,
    collectives_inside_branches,
    compare_case,
    differential_cases,
    main,
    observation_payload,
    parse_observation,
    project_collective_stablehlo,
    repo_root,
    run_comparison,
)
from ryft.jax.differential_testing_cases import _placement_forward_derivative_references


GROUPED_STABLEHLO = "\n".join(
    (
        '%0 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, '
        "replica_groups = dense<[[0, 2], [3, 1]]> : tensor<2x2xi64>}>",
        '%1 = "stablehlo.reduce_scatter"(%arg0) <{'
        "replica_groups = dense<[[0, 2], [3, 1]]> : tensor<2x2xi64>, scatter_dimension = 0 : i64}>",
        '%2 = "stablehlo.all_to_all"(%arg0) <{concat_dimension = 0 : i64, '
        "replica_groups = dense<[[0, 2], [3, 1]]> : tensor<2x2xi64>, "
        "split_count = 2 : i64, split_dimension = 0 : i64}>",
    )
)


GROUPED_COLLECTIVES = (
    StableHloCollective("all_gather", ((0, 2), (3, 1)), (("all_gather_dim", 0),)),
    StableHloCollective("reduce_scatter", ((0, 2), (3, 1)), (("scatter_dimension", 0),)),
    StableHloCollective(
        "all_to_all",
        ((0, 2), (3, 1)),
        (("concat_dimension", 0), ("split_count", 2), ("split_dimension", 0)),
    ),
)

MISSING_ALL_FAMILIES = "all_gather, reduce_scatter, all_to_all"


def grouped_observation() -> DifferentialObservation:
    """Returns one minimal exact-parity grouped-collective observation."""

    return DifferentialObservation(
        schema=SCHEMA,
        case_id="grouped_shape_changing_collectives",
        observations={"all_gather": ((0.0, 1.0), (2.0, 3.0))},
        stablehlo=GROUPED_STABLEHLO,
    )


class DifferentialTestingTest(unittest.TestCase):
    """Covers schema validation, StableHLO projection, and relationship-aware comparison."""

    maxDiff = None

    def test_registry(self) -> None:
        cases = differential_cases()
        self.assertEqual(
            [
                (case.case_id, case.relationship, bool(case.collectives), bool(case.stablehlo_patterns))
                for case in cases[:10]
            ],
            [
                ("grouped_shape_changing_collectives", "parity", True, False),
                ("pshuffle", "parity", True, False),
                ("pswapaxes", "parity", True, False),
                ("data_dependent_prefix_take", "ryft_exceeds_jax", False, False),
                ("scaled_dot_and_matmul", "parity", False, True),
                ("block_scaled_dot", "parity", False, True),
                ("dot_product_attention", "parity", False, True),
                ("negative_dynamic_slice", "parity", False, True),
                ("condition_varying_predicate_gradient", "ryft_exceeds_jax", False, False),
                ("placement_forward_derivatives", None, False, False),
            ],
        )
        self.assertEqual(len({case.case_id for case in cases}), len(cases))
        self.assertTrue(cases[10:])
        self.assertTrue(all(
            case.reference is not None
            and case.suite in ("collectives", "rematerialization", *differential_testing.CUDA_SUITES)
            for case in cases[10:]
        ))
        rematerialization_cases = [case for case in cases if case.suite == "rematerialization"]
        self.assertEqual(
            [case.case_id for case in rematerialization_cases],
            [
                "rematerialization_nothing_saveable",
                "rematerialization_everything_saveable",
                "rematerialization_dots_saveable",
                "rematerialization_dots_with_no_batch_dims_saveable",
                "rematerialization_save_only_these_names",
                "rematerialization_save_any_names_but_these",
                "rematerialization_save_from_both_policies",
                "rematerialization_save_and_offload_only_these_names",
                "rematerialization_dots_saveable_call",
                "rematerialization_dots_saveable_composite",
                "rematerialization_dots_saveable_condition",
                "rematerialization_dots_saveable_scan",
                "rematerialization_dots_saveable_nested_scan",
                "rematerialization_dots_saveable_condition_in_scan",
                "rematerialization_dots_saveable_known_condition",
                "rematerialization_dots_saveable_known_scan",
                "rematerialization_dots_saveable_known_composite",
                "rematerialization_offloaded_known_scan",
                "rematerialization_offloaded_carried_scan",
                "rematerialization_nested_policies",
            ],
        )
        self.assertTrue(all(
            case.relationship == "parity" and case.stablehlo_patterns and not case.collectives
            for case in rematerialization_cases
        ))

    def test_observation_schema(self) -> None:
        observation = parse_observation(
            {
                "schema": SCHEMA,
                "case_id": "data_dependent_prefix_take",
                "observations": {"two_matches": [[10, 20]], "zero_matches": [[]]},
                "staging": {"status": "rejected", "category": "concretization"},
            }
        )
        self.assertEqual(
            observation,
            DifferentialObservation(
                schema=SCHEMA,
                case_id="data_dependent_prefix_take",
                observations={"two_matches": ((10.0, 20.0),), "zero_matches": ((),)},
                staging=StagingObservation(status="rejected", category="concretization"),
            ),
        )
        self.assertEqual(
            observation_payload(observation)["staging"],
            {"status": "rejected", "category": "concretization"},
        )
        self.assertEqual(
            parse_observation(
                {
                    "schema": SCHEMA,
                    "case_id": "case",
                    "observations": {},
                    "staging": {"status": "unsafe", "category": "collective_inside_branch"},
                }
            ).staging,
            StagingObservation(status="unsafe", category="collective_inside_branch"),
        )
        with self.assertRaisesRegex(ValueError, "unsupported differential observation schema 'old'"):
            parse_observation({"schema": "old"})
        with self.assertRaisesRegex(ValueError, "staging.status.*unsupported value 'unknown'"):
            parse_observation(
                {
                    "schema": SCHEMA,
                    "case_id": "case",
                    "observations": {},
                    "staging": {"status": "unknown"},
                }
            )
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "observations.output.*must be finite"):
                parse_observation(
                    {"schema": SCHEMA, "case_id": "case", "observations": {"output": [[value]]}}
                )
        with self.assertRaisesRegex(ValueError, "observations.output.*must be representable as f32"):
            parse_observation({"schema": SCHEMA, "case_id": "case", "observations": {"output": [[1e300]]}})

    def test_parse_observation_rounds_to_f32(self) -> None:
        # The shortest `f32` decimal and the exact decimal of the same `f32` value parse to the same observation.
        for value in (-2.4882812, -2.48828125):
            observation = parse_observation(
                {"schema": SCHEMA, "case_id": "case", "observations": {"output": [[value]]}}
            )
            self.assertEqual(observation.observations, {"output": ((-2.48828125,),)})

    def test_collective_stablehlo_projection(self) -> None:
        self.assertEqual(project_collective_stablehlo(GROUPED_STABLEHLO), GROUPED_COLLECTIVES)
        with self.assertRaisesRegex(ValueError, "stablehlo.all_gather is missing replica/source-target groups"):
            project_collective_stablehlo('"stablehlo.all_gather"(%0) <{all_gather_dim = 0 : i64}>')

    def test_collective_stablehlo_projection_reductions_and_singleton_groups(self) -> None:
        self.assertEqual(
            project_collective_stablehlo(
                '"stablehlo.all_reduce"(%arg0) <{replica_groups = dense<0> : tensor<1x1xi64>}> ({\n'
                '  stablehlo.add %left, %right : tensor<f32>\n})'
            ),
            (StableHloCollective("all_reduce", ((0,),), ()),),
        )

    def test_collective_stablehlo_projection_mesh_axes_groups(self) -> None:
        mesh_axes = '#stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [{axes}]>'
        x = '#stablehlo.axis_ref<name = "x">'
        y = '#stablehlo.axis_ref<name = "y">'

        def module(mesh: str, axes: str) -> str:
            return (
                f"sdy.mesh @mesh = {mesh}\n"
                f'%0 = "stablehlo.all_reduce"(%arg0) <{{replica_groups = {mesh_axes.format(axes=axes)}}}>'
            )

        # Groups enumerate the named axes row-major and are ordered row-major over the remaining axes.
        mesh = '<["x"=2, "y"=2]>'
        self.assertEqual(project_collective_stablehlo(module(mesh, x))[0].groups, ((0, 2), (1, 3)))
        self.assertEqual(project_collective_stablehlo(module(mesh, y))[0].groups, ((0, 1), (2, 3)))
        self.assertEqual(project_collective_stablehlo(module(mesh, f"{y}, {x}"))[0].groups, ((0, 2, 1, 3),))

        # Explicit device identifiers replace the row-major device order.
        permuted = '<["x"=2, "y"=2], device_ids=[3, 1, 2, 0]>'
        self.assertEqual(project_collective_stablehlo(module(permuted, x))[0].groups, ((3, 2), (1, 0)))

        with self.assertRaisesRegex(ValueError, "undefined mesh @mesh"):
            project_collective_stablehlo(module(mesh, x).split("\n")[1])
        with self.assertRaisesRegex(ValueError, "unknown mesh axis 'z' of mesh @mesh"):
            project_collective_stablehlo(module(mesh, '#stablehlo.axis_ref<name = "z">'))
        with self.assertRaisesRegex(ValueError, "sub-axes of mesh axis 'x' are not supported"):
            sub_axis = (
                '#stablehlo.axis_ref<name = "x", sub_axis_info = #stablehlo.sub_axis_info<pre_size = 1, size = 2>>'
            )
            project_collective_stablehlo(module(mesh, sub_axis))

    def test_exact_parity_comparison(self) -> None:
        observation = grouped_observation()
        self.assertTrue(compare_case("parity", GROUPED_COLLECTIVES, observation, observation).passed())

        changed = DifferentialObservation(
            schema=SCHEMA,
            case_id=observation.case_id,
            observations={"all_gather": ((0.0, 2.0),)},
            stablehlo=observation.stablehlo,
        )
        comparison = compare_case("parity", GROUPED_COLLECTIVES, observation, changed)
        self.assertEqual(len(comparison.differences), 1)
        self.assertTrue(comparison.differences[0].startswith("observations:"))

    def test_exact_parity_comparison_rejects_differing_groups(self) -> None:
        observation = grouped_observation()
        regrouped = DifferentialObservation(
            schema=SCHEMA,
            case_id=observation.case_id,
            observations=observation.observations,
            stablehlo=GROUPED_STABLEHLO.replace("[[0, 2], [3, 1]]", "[[0, 1], [2, 3]]"),
        )
        comparison = compare_case("parity", GROUPED_COLLECTIVES, observation, regrouped)
        self.assertEqual(len(comparison.differences), 1)
        self.assertTrue(comparison.differences[0].startswith("StableHLO collectives: jax "))
        self.assertIn("!= expected", comparison.differences[0])

    def test_compare_case_parity_uses_an_independent_reference_without_stablehlo(self) -> None:
        reference = {"output": ((2.0, 4.0), (1.0, 1.0, 0.0))}
        observation = DifferentialObservation(schema=SCHEMA, case_id="placement", observations=reference)
        comparison = compare_case("parity", (), observation, observation, reference=reference)
        self.assertEqual(comparison.differences, ())

    def test_placement_forward_derivative_references(self) -> None:
        ryft, jax = _placement_forward_derivative_references()
        self.assertEqual((len(ryft), len(jax)), (22, 22))
        self.assertEqual(ryft.keys(), jax.keys())
        self.assertTrue(all(jax.values()))
        self.assertEqual(
            {name for name, rows in ryft.items() if not rows},
            {
                "add_fused_primal",
                "add_fused_tangent",
                "add_saved_committed_tangent",
                "memory_put_fused_primal",
                "memory_put_fused_tangent",
                "memory_put_saved_tangent",
                "device_put_fused_primal",
                "device_put_fused_tangent",
                "device_put_saved_tangent",
            },
        )
        self.assertEqual(
            {name: rows for name, rows in ryft.items() if rows and rows != jax[name]},
            {
                "movable_primal_fused_primal": ((2.0, 4.0), (0.0, 0.0, 0.0)),
                "stop_gradient_fused_tangent": ((3.0, 4.0), (0.0, 0.0, 0.0)),
            },
        )

    def test_exact_parity_comparison_rejects_shared_numerical_error(self) -> None:
        observation = grouped_observation()
        reference = {"all_gather": ((9.0, 1.0), (2.0, 3.0))}
        comparison = compare_case("parity", GROUPED_COLLECTIVES, observation, observation, reference=reference)
        self.assertEqual(
            comparison.differences,
            (
                f"reference observations: ryft {observation.observations!r} != expected {reference!r}",
                f"reference observations: jax {observation.observations!r} != expected {reference!r}",
            ),
        )
        self.assertTrue(
            compare_case(
                "parity", GROUPED_COLLECTIVES, observation, observation, reference=observation.observations,
            ).passed()
        )

    def test_exact_parity_comparison_reference_checks_participant_count_and_output_names(self) -> None:
        observation = grouped_observation()
        for reference in (
            {"all_gather": ((0.0, 1.0),)},
            {"all_gather": ((0.0,), (2.0,))},
            {"different_output": observation.observations["all_gather"]},
        ):
            comparison = compare_case("parity", GROUPED_COLLECTIVES, observation, observation, reference=reference)
            self.assertEqual(len(comparison.differences), 2)
            self.assertTrue(all(
                difference.startswith("reference observations:") for difference in comparison.differences
            ))

    def test_exact_parity_comparison_rejects_empty_projection(self) -> None:
        # A printer or lowering regression that stops emitting recognizable collectives empties both projections
        # symmetrically. The declared expectation is what turns that silent agreement into a named failure.
        empty = DifferentialObservation(
            schema=SCHEMA,
            case_id="grouped_shape_changing_collectives",
            observations={"all_gather": ((0.0, 1.0), (2.0, 3.0))},
            stablehlo="func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {\n  return %arg0 : tensor<4xf32>\n}",
        )
        self.assertEqual(
            compare_case("parity", GROUPED_COLLECTIVES, empty, empty).differences,
            (
                f"StableHLO collectives: ryft module is missing expected collective families {MISSING_ALL_FAMILIES}",
                f"StableHLO collectives: jax module is missing expected collective families {MISSING_ALL_FAMILIES}",
            ),
        )

    def test_exact_parity_comparison_checks_semantic_patterns(self) -> None:
        observation = DifferentialObservation(
            schema=SCHEMA,
            case_id="semantic",
            observations={"output": ((1.0,),)},
            stablehlo='"stablehlo.composite"() {name = "xla.scaled_dot"}',
        )
        self.assertTrue(compare_case("parity", (), observation, observation, ("xla.scaled_dot",)).passed())
        self.assertEqual(
            compare_case("parity", (), observation, observation, ("dimension_numbers",)).differences,
            (
                "StableHLO: Ryft module is missing semantic patterns ('dimension_numbers',)",
                "StableHLO: JAX module is missing semantic patterns ('dimension_numbers',)",
            ),
        )

    def test_ryft_exceeds_jax_comparison(self) -> None:
        observations = {"two_matches": ((10.0, 20.0),), "zero_matches": ((),)}
        ryft_staging = StagingObservation(status="supported", output_type="f32[count]")
        jax_staging = StagingObservation(status="rejected", category="concretization")
        ryft = DifferentialObservation(
            schema=SCHEMA,
            case_id="data_dependent_prefix_take",
            observations=observations,
            staging=ryft_staging,
        )
        jax = DifferentialObservation(
            schema=SCHEMA,
            case_id="data_dependent_prefix_take",
            observations=observations,
            staging=jax_staging,
        )
        self.assertTrue(
            compare_case("ryft_exceeds_jax", (), ryft, jax, ryft_staging=ryft_staging, jax_staging=jax_staging).passed()
        )

        jax_supported = DifferentialObservation(
            schema=SCHEMA,
            case_id=jax.case_id,
            observations=observations,
            staging=StagingObservation(status="supported", output_type="unexpected"),
        )
        self.assertEqual(
            compare_case(
                "ryft_exceeds_jax", (), ryft, jax_supported, ryft_staging=ryft_staging, jax_staging=jax_staging,
            ).differences,
            ("JAX staging: expected StagingObservation(status='rejected', output_type=None, "
             "category='concretization') but got StagingObservation(status='supported', output_type='unexpected', "
             "category=None)",),
        )
        self.assertEqual(
            compare_case("ryft_exceeds_jax", (), ryft, jax).differences,
            ("staging: a `ryft_exceeds_jax` case must declare the staging of both frameworks",),
        )

    def test_ryft_exceeds_jax_comparison_checks_ryft_only_observations_against_the_reference(self) -> None:
        ryft_staging = StagingObservation(status="supported", output_type="f32[1]")
        jax_staging = StagingObservation(status="unsafe", category="collective_inside_branch")
        reference = {"gradient": ((4.0,),), "value": ((2.0,),)}
        ryft = DifferentialObservation(
            schema=SCHEMA, case_id="case", observations=reference, staging=ryft_staging,
        )
        jax = DifferentialObservation(
            schema=SCHEMA, case_id="case", observations={"value": ((2.0,),)}, staging=jax_staging,
        )
        compare = partial(
            compare_case,
            "ryft_exceeds_jax",
            (),
            reference=reference,
            ryft_staging=ryft_staging,
            jax_staging=jax_staging,
        )
        self.assertTrue(compare(ryft, jax).passed())

        wrong_gradient = replace(ryft, observations={"gradient": ((3.0,),), "value": ((2.0,),)})
        self.assertEqual(
            compare(wrong_gradient, jax).differences,
            (f"reference observations: ryft {wrong_gradient.observations!r} != expected {reference!r}",),
        )
        missing_value = replace(ryft, observations={"gradient": ((4.0,),)})
        self.assertEqual(
            compare(missing_value, jax).differences,
            (
                "shared observations: ryft {'value': None} != jax {'value': ((2.0,),)}",
                f"reference observations: ryft {missing_value.observations!r} != expected {reference!r}",
            ),
        )

    def test_collectives_inside_branches(self) -> None:
        all_reduce = (
            '"stablehlo.all_reduce"(%0) <{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({\n'
            '      ^bb0(%arg0: tensor<f32>, %arg1: tensor<f32>):\n'
            '        stablehlo.return %arg0 : tensor<f32>\n'
            '      }) : (tensor<f32>) -> tensor<f32>'
        )
        inside = (
            '    %1 = "stablehlo.case"(%0) ({\n'
            '      stablehlo.return %2 : tensor<f32>\n'
            '    }, {\n'
            f'      %3 = {all_reduce}\n'
            '      stablehlo.return %3 : tensor<f32>\n'
            '    }) : (tensor<i32>) -> tensor<f32>\n'
        )
        outside = (
            '    %1 = "stablehlo.if"(%0) ({\n'
            '      stablehlo.return %2 : tensor<f32>\n'
            '    }, {\n'
            '      stablehlo.return %2 : tensor<f32>\n'
            '    }) : (tensor<i1>) -> tensor<f32>\n'
            f'    %3 = {all_reduce}\n'
        )
        self.assertEqual(collectives_inside_branches(inside), ("all_reduce",))
        self.assertEqual(collectives_inside_branches(outside), ())

    def test_live_data_dependent_comparison(self) -> None:
        comparisons = run_comparison(repo_root(), ("data_dependent_prefix_take",))

        self.assertEqual(comparisons, (CaseComparison(case_id="data_dependent_prefix_take", differences=()),))

    def test_main_collective_suite_selection(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(("--suite", "collectives", "--list")), 0)
        expected = [case.case_id for case in differential_cases() if case.suite == "collectives"]
        self.assertEqual(output.getvalue().splitlines(), expected)
        self.assertNotIn("data_dependent_prefix_take", expected)
        self.assertIn("grouped_shape_changing_collectives", expected)

        errors = StringIO()
        with redirect_stderr(errors):
            self.assertEqual(main(("--suite", "collectives", "--case", "scaled_dot_and_matmul", "--list")), 2)
        self.assertEqual(errors.getvalue(), "case 'scaled_dot_and_matmul' is not in suite 'collectives'\n")

    def test_main_rematerialization_suite_selection(self) -> None:
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(("--suite", "rematerialization", "--list")), 0)
        expected = [case.case_id for case in differential_cases() if case.suite == "rematerialization"]
        self.assertEqual(output.getvalue().splitlines(), expected)
        self.assertIn("rematerialization_dots_saveable", expected)

        errors = StringIO()
        with redirect_stderr(errors):
            self.assertEqual(main(("--suite", "rematerialization", "--case", "pshuffle", "--list")), 2)
        self.assertEqual(errors.getvalue(), "case 'pshuffle' is not in suite 'rematerialization'\n")

    def test_main_cuda_suite_selection(self) -> None:
        cuda_ids = [case.case_id for case in differential_cases() if case.suite == "cuda-collectives"]
        self.assertTrue(cuda_ids)
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(("--suite", "cuda-collectives", "--list")), 0)
        self.assertEqual(output.getvalue().splitlines(), cuda_ids)
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(("--list",)), 0)
        self.assertTrue(set(cuda_ids).isdisjoint(output.getvalue().splitlines()))
        errors = StringIO()
        with redirect_stderr(errors):
            self.assertEqual(main(("--case", cuda_ids[0], "--case", "pshuffle", "--list")), 2)
        self.assertEqual(errors.getvalue(), "CPU and CUDA cases must run in separate invocations\n")

    def test_collect_ryft_observations_cuda_feature(self) -> None:
        case_id = next(case.case_id for case in differential_cases() if case.suite == "cuda-collectives")
        with patch("ryft.jax.differential_testing._run_emitter", return_value="[]") as emitter:
            self.assertEqual(differential_testing.collect_ryft_observations(repo_root(), (case_id,)), ())
        self.assertEqual(emitter.call_args.args[0], [
            "cargo", "run", "--quiet", "-p", "ryft-experiments", "--features", "differential-testing,cuda-13",
            "--bin", "differential_testing", "--", "--case", case_id,
        ])

    def test_main_subprocess_configuration(self) -> None:
        with patch("ryft.jax.differential_testing.run_comparison", return_value=()) as comparison:
            self.assertEqual(
                main(("--case", "pshuffle", "--timeout", "60", "--ryft-binary", "/tmp/ryft-emitter")), 0,
            )
        comparison.assert_called_once_with(
            repo_root(), ("pshuffle",), timeout=60, binary=Path("/tmp/ryft-emitter"), log_directory=None,
        )

        errors = StringIO()
        with redirect_stderr(errors):
            self.assertEqual(main(("--timeout", "0", "--list")), 2)
        self.assertEqual(errors.getvalue(), "--timeout must be positive\n")

    def test_main_reports_placement_outcomes(self) -> None:
        case_id = "placement_forward_derivatives"
        ryft_reference, jax_reference = _placement_forward_derivative_references()
        ryft = DifferentialObservation(schema=SCHEMA, case_id=case_id, observations=ryft_reference)
        jax = replace(ryft, observations=jax_reference)
        output = StringIO()
        with (
            patch.object(differential_testing, "collect_ryft_observations", return_value=(ryft,)) as collect_ryft,
            patch.object(differential_testing, "collect_jax_observations", return_value=(jax,)) as collect_jax,
            redirect_stdout(output),
        ):
            self.assertEqual(main(("--case", case_id)), 0)
            names = ("add_fused_primal", "add_fused_tangent")
            ryft_subset = {name: ryft_reference[name] for name in names}
            jax_subset = {name: jax_reference[name] for name in names}
            collect_ryft.return_value = (replace(ryft, observations=ryft_subset),)
            collect_jax.return_value = (replace(jax, observations=jax_subset),)
            with patch(
                "ryft.jax.differential_testing_cases._placement_forward_derivative_references",
                return_value=(ryft_subset, jax_subset),
            ):
                self.assertEqual(main(("--case", case_id)), 0)
            collect_jax.return_value = (jax,)
            changed = {**ryft_reference, "add_fused_primal": jax_reference["add_fused_primal"]}
            collect_ryft.return_value = (replace(ryft, observations=changed),)
            self.assertEqual(main(("--case", case_id)), 1)
            collect_ryft.return_value = (ryft,)
            changed = {**jax_reference, "unexpected": ()}
            del changed["movable_primal_fused_primal"]
            collect_jax.return_value = (replace(jax, observations=changed),)
            self.assertEqual(main(("--case", case_id)), 1)
            staging = StagingObservation(status="supported", output_type="f32[2]")
            collect_jax.return_value = (replace(jax, staging=staging),)
            self.assertEqual(main(("--case", case_id)), 1)
        self.assertEqual(
            output.getvalue().splitlines(),
            [
                f"PASS {case_id} (11 exact matches, 9 expected Ryft rejections, 2 expected placement differences)",
                f"PASS {case_id} (0 exact matches, 2 expected Ryft rejections, 0 expected placement differences)",
                f"FAIL {case_id}",
                "  Ryft observation 'add_fused_primal': ((2.0, 4.0), (1.0, 1.0, 0.0)) != expected ()",
                f"FAIL {case_id}",
                "  JAX observation 'movable_primal_fused_primal': missing",
                "  JAX observation 'unexpected': unexpected ()",
                f"FAIL {case_id}",
                f"  staging: ryft None != jax {staging!r}",
            ],
        )

    def test_main_reports_parity_outcomes(self) -> None:
        output = StringIO()
        comparisons = (CaseComparison("pshuffle", ()), CaseComparison("pshuffle", ("unexpected result",)))
        with (
            patch.object(differential_testing, "run_comparison", side_effect=[comparisons[:1], comparisons[1:]]),
            redirect_stdout(output),
        ):
            self.assertEqual(main(("--case", "pshuffle")), 0)
            self.assertEqual(main(("--case", "pshuffle")), 1)
        self.assertEqual(output.getvalue(), "PASS pshuffle\nFAIL pshuffle\n  unexpected result\n")

    def test_main_subprocess_failure(self) -> None:
        errors = StringIO()
        with (
            patch("ryft.jax.differential_testing.run_comparison", side_effect=RuntimeError("execution timed out")),
            redirect_stderr(errors),
        ):
            self.assertEqual(main(("--case", "pshuffle")), 1)
        self.assertEqual(errors.getvalue(), "execution timed out\n")

    @unittest.skipUnless(os.name == "posix", "process-group cancellation requires POSIX")
    def test_emitter_timeout_terminates_child_processes(self) -> None:
        # The child inherits the output pipe and blocks. After cancellation, communicate() can finish only when
        # the child has also exited; killing just the launcher would leave this test blocked on that pipe.
        program = (
            "import subprocess, sys, threading; "
            "subprocess.Popen([sys.executable, '-c', 'import threading; threading.Event().wait()']); "
            "threading.Event().wait()"
        )
        with self.assertRaises(subprocess.TimeoutExpired):
            differential_testing._run_emitter((sys.executable, "-c", program), repo_root(), timeout=1)


if __name__ == "__main__":
    unittest.main()
