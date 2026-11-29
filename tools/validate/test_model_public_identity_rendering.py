"""Public model labels are rendered without changing canonical research evidence."""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from core.breakout_quality_policy import get_breakout_quality_model_test_settings
from core.breakout_quality_registry import get_continuous_ranker_research_spec
from core.model_public_identity import MODEL_PUBLIC_IDENTITIES, format_model_public_identity
from core.model_research_menu_contract import model_research_menu_items
from core.research_report_contract import table_contract
from services.breakout_quality.model_artifact_readiness import resolve_model_artifact_readiness
from services.breakout_quality.standard_model_sop import standard_model_sop_completeness_issues
from services.research import breakout_quality_application as app
from services.research import model_reporting
from services.research.target_dl_overview import render_target_dl_overview


def _complete_evidence(model_id: str, *, mode: str = "forward_oos") -> dict:
    """Inert complete report fixture; no model or market producer is invoked."""
    scopes = ("validation", "oos", "breakout_candidate_oos")
    metric = {
        "group_count": 8, "mean_daily_spearman": 0.3,
        "global_spearman_vs_raw_target": 0.2, "pairwise_concordance": 0.58,
        "top_score_decile_raw_target_mean": 1.5,
        "bottom_score_decile_raw_target_mean": 0.5,
    }
    alignment = {
        "target_to_full_mfe_daily_spearman": 0.5,
        "target_to_low_adverse_daily_spearman": 0.3,
        "score_to_full_mfe_daily_spearman": 0.4,
        "score_to_low_adverse_daily_spearman": 0.1,
        "joint_quality_evaluation_id": "same_day_min_mfe_safety_percentile_v1",
        "top_10pct": {
            "n": 8, "mfe_pct_mean": 20.0, "adverse_pct_mean": 4.0,
            "joint_quality_pct": 70.0,
        },
    }
    return {
        "model_research_id": model_id,
        "standard_model_sop": {
            "schema": "standard_model_sop_v10", "evaluation_mode": mode,
            "training": {"objective": "synthetic"},
            "split_metrics": {scope: deepcopy(metric) for scope in scopes},
            "upside_downside_alignment_evaluation": {
                scope: deepcopy(alignment) for scope in scopes
            },
            "evaluation_truth": {
                "horizon_bars": 40, "mfe_source": "target_favorable_return",
                "adverse_source": "target_adverse_return_to_peak",
                "joint_quality_id": "same_day_min_mfe_safety_percentile_v1",
                "cohort_identity": {scope: "f" * 64 for scope in scopes},
                "price_truth_identity": {scope: "a" * 64 for scope in scopes},
            },
        },
    }


class ModelPublicIdentityRenderingTests(unittest.TestCase):
    def test_all_approved_allocations_render_labels_without_mutating_evidence(self):
        ids = tuple(entry.canonical_research_id for entry in MODEL_PUBLIC_IDENTITIES)
        for model_id in ids:
            with self.subTest(model_id=model_id):
                evidence = _complete_evidence(model_id)
                before = deepcopy(evidence)
                self.assertEqual(standard_model_sop_completeness_issues(evidence), ())
                expected = format_model_public_identity(model_id)
                self.assertRegex(expected, r"^MR-\d{4}$")
                for target in ("console", "markdown"):
                    rendered = app._render_standard_model_comparison(
                        [{"model_id": model_id, "payload": evidence}], target=target,
                    )
                    self.assertIn(expected, rendered)
                    self.assertNotIn(f"{expected}｜", rendered)
                    self.assertNotIn(model_id, rendered)
                    self.assertIn("0.3000", rendered)
                    self.assertIn("58.00%", rendered)
                self.assertEqual(evidence, before)
                self.assertEqual(
                    app._model_display_id(get_continuous_ranker_research_spec(model_id).profile_name),
                    model_id,
                )

    def test_rolling_and_seed_extensions_share_public_model_labels(self):
        evidence = _complete_evidence("MR-13CJ", mode="rolling_oos")
        view = model_reporting._model_sop_view(evidence)
        view["rolling_specific"] = {
            "fold_count": 6, "fold_months": 12,
            "direction_summary": {"valid_year_count": 6, "positive_spearman_year_count": 5},
            "fold_drift": {"max_adjacent_mean_shift_in_pooled_std": 0.25},
        }
        view["robustness_specific"] = {
            "seed_count": 4, "oos_daily_rho_std": 0.01,
            "oos_pair_std": 0.02, "oos_top_bottom_std": 0.03,
            "oos_top10_joint_quality_std": 0.04,
        }
        views = [{"model_id": "MR-13CJ", "view": view}]
        before = deepcopy(views)
        for target in ("console", "markdown"):
            rendered = model_reporting.render_model_comparison(views, target=target)
            for section in ("Rolling Stability | Fold / Year", "Across-seed Stability"):
                self.assertIn(section, rendered)
            self.assertNotIn("MR-13CJ", rendered)
            self.assertGreaterEqual(rendered.count("MR-0005"), 6)
        self.assertEqual(views, before)

    def test_report_publication_preserves_canonical_machine_and_metadata(self):
        canonical = "MR-13CJ"
        profile = get_continuous_ranker_research_spec(canonical).profile_name
        settings = SimpleNamespace(
            filter_id="breakout_quality_v1", model_architecture="inception_time_v1",
            experiment_profile=profile, seed=42,
        )
        evidence = _complete_evidence(canonical)
        before = deepcopy(evidence)
        expected_identity = {
            "filter_id": settings.filter_id, "architecture": settings.model_architecture,
            "profile": profile,
        }
        with TemporaryDirectory() as td, patch.object(app, "PROJECT_ROOT", Path(td)), \
             patch.object(app, "_run_command", side_effect=AssertionError("Rendering cannot run a producer")):
            source = Path(td) / "source.json"
            source.write_text(json.dumps(evidence), encoding="utf-8")
            readiness = resolve_model_artifact_readiness(
                mode="forward", source_contract=object(), evidence_payload=evidence,
                source_reason=None, source_path=source, report_identity=expected_identity,
            )
            self.assertTrue(readiness.report_only_refresh)
            self.assertEqual(
                tuple(readiness.plan.action_by_key[key].action for key in ("FIT", "SCORE", "EVIDENCE", "REPORT")),
                ("REUSE", "REUSE", "REUSE", "DERIVE"),
            )
            machine_path, markdown_path = app._write_standard_model_sop_report(
                settings, source_payload=evidence, source_path=source,
            )
            machine = json.loads(machine_path.read_text(encoding="utf-8"))
            markdown = markdown_path.read_text(encoding="utf-8")
            self.assertEqual(machine["model_research_id"], canonical)
            self.assertEqual(machine["profile"], profile)
            self.assertEqual(machine["standard_model_sop"], evidence["standard_model_sop"])
            self.assertIn(f"- Profile：`{profile}`", markdown)
            self.assertIn("MR-0005", markdown)

            machine_path, markdown_path = app._write_standard_model_comparison_report(
                [{"model_id": canonical, "settings": settings, "payload": evidence,
                  "source_reports": [source]}], evaluation_mode="forward_oos",
            )
            machine = json.loads(machine_path.read_text(encoding="utf-8"))
            markdown = markdown_path.read_text(encoding="utf-8")
            self.assertEqual(machine["models"][0]["model_id"], canonical)
            self.assertEqual(machine["models"][0]["profile"], profile)
            self.assertIn(f"- Models：`{canonical}`", markdown)
            self.assertIn("MR-0005", markdown)
            self.assertEqual(json.loads(source.read_text(encoding="utf-8")), before)
        self.assertEqual(evidence, before)

    def test_summary_formats_rank_positive_and_holding_without_changing_rows(self):
        report = {
            "rows": [{
                "strategy": "C1", "entry_strategy": "Breakout", "selector": "Direct",
                "target": "T40", "model": "MR-13CJ", "positive_model": "MR-13DL",
                "exit_model": "MR-13E", "rolling_rho": 0.1234,
                "rolling_robustness_mean_romd": 2.34, "oracle_romd": 5.67,
                "win_rate_pct": 56.78,
            }],
            "oracle": {"benchmark": "synthetic", "seeds": (), "period": "", "path": "synthetic"},
        }
        before = deepcopy(report)
        rendered = render_target_dl_overview(report)
        for canonical in ("MR-13CJ", "MR-13DL", "MR-13E"):
            self.assertIn(format_model_public_identity(canonical), rendered)
            self.assertNotIn(canonical, rendered)
        self.assertIn("0.1234", rendered)
        self.assertIn("56.78%", rendered)
        self.assertEqual(len(table_contract(
            "research.target_dl_validation_overview", "comparison", "target_dl",
        ).columns), 13)
        self.assertEqual(report, before)

    def test_menu_keeps_seven_work_items_and_current_canonical_selection(self):
        before_profiles = get_breakout_quality_model_test_settings().model_profiles
        before_training = app.get_breakout_quality_model_research_settings().experiment_profile
        selected_model = get_continuous_ranker_research_spec(before_training).model_research_id
        output = io.StringIO()
        with patch("builtins.input", return_value="0"), \
             patch.object(app, "_recover_pending_model_fit_repairs"), \
             patch.object(app, "_run_command", side_effect=AssertionError("Menu display cannot train")), \
             redirect_stdout(output):
            self.assertEqual(app._interactive_model_research("synthetic"), 0)
        rendered = output.getvalue()
        self.assertIn("Training Model：", rendered)
        training_line = next(line for line in rendered.splitlines() if line.startswith("Training Model："))
        self.assertIn(format_model_public_identity(selected_model), training_line)
        positions = [rendered.index(label) for _choice, _action, label in model_research_menu_items()]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(len(positions), 7)
        comparison_line = next(line for line in rendered.splitlines() if line.startswith("Model Compare/Test List："))
        model_positions = [comparison_line.index(format_model_public_identity(canonical))
                           for canonical, _profile in before_profiles]
        self.assertEqual(model_positions, sorted(model_positions))
        self.assertEqual(get_breakout_quality_model_test_settings().model_profiles, before_profiles)
        self.assertEqual(
            app.get_breakout_quality_model_research_settings().experiment_profile,
            before_training,
        )

    def test_action_details_use_same_label_as_table_and_legacy_labels_survive(self):
        output = io.StringIO()
        rows = [("MR-13CJ", "profile", "BLOCKED", "Missing certified evidence")]
        before = deepcopy(rows)
        with redirect_stdout(output):
            app._print_model_action_status(rows)
        self.assertGreaterEqual(output.getvalue().count("MR-0005"), 2)
        self.assertNotIn("MR-13CJ", output.getvalue())
        self.assertEqual(rows, before)
        for value in ("MODEL-A", "-", "MR-12A"):
            self.assertIn(value, model_reporting._model_identity_text(value))

    def test_application_public_input_reaches_producer_boundary_as_canonical_profile(self):
        profile = get_continuous_ranker_research_spec("MR-13CJ").profile_name
        for arguments in (
            ["--experiment-profile", "MR-0005"],
            ["--experiment-profile=MR-0005"],
            ["--experiment-profile", "MR-13CJ"],
        ):
            with self.subTest(arguments=arguments), patch.object(app, "_run_command", return_value=0) as boundary:
                self.assertEqual(app.main(["synthetic", "train-continuous-ranker", *arguments]), 0)
                command, forwarded = boundary.call_args.args
                self.assertEqual(command, "train-continuous-ranker")
                self.assertIn(profile, " ".join(forwarded))
                self.assertNotIn("MR-0005", " ".join(forwarded))
                self.assertNotIn("MR-13CJ", " ".join(forwarded))
                boundary.assert_called_once()
        for unknown in ("MR-9999", "MR-13DT", "MR-13DU"):
            with self.subTest(unknown=unknown), patch.object(app, "_run_command") as boundary:
                with self.assertRaises(ValueError):
                    app.main(["synthetic", "train-continuous-ranker", "--experiment-profile", unknown])
                boundary.assert_not_called()


if __name__ == "__main__":
    unittest.main()
