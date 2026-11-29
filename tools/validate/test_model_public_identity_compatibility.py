"""Public model names cannot become fitting, replay or storage identities."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from core import breakout_quality_registry as registry
from core import model_public_identity as public
from core.breakout_quality_policy import get_breakout_quality_workflow_settings
from core.strategy_compare_policy import get_strategy_comparison_settings
from filters.breakout_quality.paths import resolve_filter_model_dir
from services.breakout_quality import fitted_model_artifacts as fitted
from services.research.strategy_compare_reuse import _pair_cache_fingerprint_from_payload


class ModelPublicIdentityCompatibilityTests(unittest.TestCase):
    @staticmethod
    def _scientific_payloads():
        return {
            "profiles": {name: profile.as_manifest_payload()
                         for name, profile in registry._EXPERIMENT_PROFILES.items()},
            "specs": {name: spec.as_dict()
                      for name, spec in registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items()},
        }

    @staticmethod
    def _fold_contract(profile):
        settings = get_breakout_quality_workflow_settings(experiment_profile=profile)
        declared = registry.get_breakout_quality_experiment_profile(profile)
        return {
            "filter_id": settings.filter_id, "model_architecture": settings.model_architecture,
            "experiment_profile": profile, "continuous_target_id": settings.continuous_target_id,
            "training_label_scope": settings.training_label_scope,
            "training_sample_scope": settings.training_sample_scope,
            "seed": settings.seed, "model_information_cutoff": "2020-12-31",
            "model_spec": {"architecture": settings.model_architecture},
            "experiment_settings": declared.as_manifest_payload(),
            "training_settings": {"learning_rate": 0.001, "batch_size": 32},
            "source_contract": {"dataset_sha256": "a" * 64, "target_sha256": "b" * 64},
            "lookahead_contract": {"cutoff_exclusive": True},
            "planned_periods": {"validation_start": "2019-01-01", "validation_end": "2020-12-31",
                                "score_start": "2021-01-01", "history_start": "2014-01-01"},
            "observed_periods": {phase: ["2014-01-01", "2020-12-30"]
                                 for phase in ("inner_train", "validation", "final_refit")},
            "group_counts": {"inner_train": 20, "validation": 10, "final_refit": 30},
            "event_row_counts": {"inner_train": 40, "validation": 20, "final_refit": 60},
        }

    def test_all_registered_payloads_and_authorizations_survive_alias_queries(self):
        before = deepcopy(self._scientific_payloads())
        for profile, spec in registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items():
            with self.subTest(profile=profile):
                self.assertIs(public.resolve_model_reference(profile), spec)
                self.assertIs(public.resolve_model_reference(spec.model_research_id), spec)
                public.format_model_public_identity(spec.model_research_id)
        for alias in public.MODEL_PUBLIC_IDENTITIES:
            spec = registry.get_continuous_ranker_research_spec(alias.canonical_research_id)
            with self.subTest(public_id=alias.public_id):
                self.assertIs(public.resolve_model_reference(alias.public_id), spec)
                resolved = public.model_profile_from_reference(alias.public_id)
                self.assertEqual(resolved, spec.profile_name)
                self.assertEqual(asdict(get_breakout_quality_workflow_settings(experiment_profile=resolved)),
                                 asdict(get_breakout_quality_workflow_settings(experiment_profile=spec.profile_name)))
        self.assertEqual(before, self._scientific_payloads())

    def test_public_input_preserves_exact_fitkey_and_original_storage_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for alias in public.MODEL_PUBLIC_IDENTITIES:
                original = registry.get_continuous_ranker_research_spec(alias.canonical_research_id)
                resolved = public.resolve_model_reference(alias.public_id)
                with self.subTest(public_id=alias.public_id):
                    expected = self._fold_contract(original.profile_name)
                    actual = self._fold_contract(resolved.profile_name)
                    self.assertEqual(expected, actual)
                    self.assertEqual(fitted.fold_training_identity(expected), fitted.fold_training_identity(actual))
                    kwargs = dict(project_root=root, filter_id=expected["filter_id"],
                                  model_architecture=expected["model_architecture"])
                    original_path = resolve_filter_model_dir(**kwargs, experiment_profile=original.profile_name)
                    alias_path = resolve_filter_model_dir(**kwargs, experiment_profile=resolved.profile_name)
                    self.assertEqual(alias_path, original_path)
                    self.assertNotIn(alias.public_id, alias_path.parts)
                    # Positive control: a real training change still changes the key.
                    changed = deepcopy(actual)
                    changed["training_settings"]["learning_rate"] *= 2
                    self.assertNotEqual(fitted.fold_training_identity(actual), fitted.fold_training_identity(changed))
            self.assertEqual(list(root.iterdir()), [])

    @staticmethod
    def _pair_key(settings, arm):
        return _pair_cache_fingerprint_from_payload(
            settings_payload=settings.as_dict(), artifact_identities={},
            comparison_period={"start": "2021-01-01", "end": "2021-12-31"},
            off_arm_payload={"arm_id": "fixture_no_dl", "dl_enabled": False},
            on_arm_payload=arm.as_dict(), engine_schema_version=1,
            parameter_evaluation_sha256="c" * 64,
        )

    def test_alias_display_leaves_all_replay_keys_and_versions_canonical(self):
        before_settings = get_strategy_comparison_settings()
        before = deepcopy(before_settings.as_dict())
        keys = {arm.arm_id: self._pair_key(before_settings, arm)
                for arm in before_settings.arms.values()}
        for alias in public.MODEL_PUBLIC_IDENTITIES:
            public.format_model_public_identity(alias.public_id)
            public.resolve_model_reference(alias.public_id)
        public.model_public_identity_contract_payload()
        after = get_strategy_comparison_settings()
        self.assertEqual(before, after.as_dict())
        self.assertEqual(keys, {arm.arm_id: self._pair_key(after, arm) for arm in after.arms.values()})
        changed = deepcopy(after.as_dict())
        changed["max_positions"] += 1
        arm = next(iter(after.arms.values()))
        changed_key = _pair_cache_fingerprint_from_payload(
            settings_payload=changed, artifact_identities={},
            comparison_period={"start": "2021-01-01", "end": "2021-12-31"},
            off_arm_payload={"arm_id": "fixture_no_dl", "dl_enabled": False},
            on_arm_payload=arm.as_dict(), engine_schema_version=1,
            parameter_evaluation_sha256="c" * 64,
        )
        self.assertNotEqual(keys[arm.arm_id], changed_key)

    def test_presentation_contract_mutation_cannot_modify_runtime_allocation(self):
        original = deepcopy(public.model_public_identity_contract_payload())
        disposable = public.model_public_identity_contract_payload()
        disposable["identities"][0]["canonical_research_id"] = "MR-9999"
        disposable["identities"][0]["display_name"] = "corrupted external view"
        first = public.MODEL_PUBLIC_IDENTITIES[0]
        self.assertEqual(public.model_public_identity_contract_payload(), original)
        self.assertEqual(public.resolve_model_reference(first.public_id).model_research_id,
                         first.canonical_research_id)

    def test_display_and_resolution_never_request_fit_replay_or_subprocess(self):
        from services.research import strategy_comparison
        with patch.object(fitted, "resolve_forward_fitted_checkpoint", side_effect=AssertionError("unexpected FIT")), \
             patch.object(fitted, "build_model", side_effect=AssertionError("unexpected model build")), \
             patch.object(strategy_comparison, "run_strategy_comparison", side_effect=AssertionError("unexpected replay")), \
             patch("subprocess.Popen", side_effect=AssertionError("unexpected subprocess")):
            for alias in public.MODEL_PUBLIC_IDENTITIES:
                self.assertIn(alias.public_id, public.format_model_public_identity(alias.canonical_research_id))
                self.assertEqual(public.resolve_model_reference(alias.public_id).model_research_id,
                                 alias.canonical_research_id)
            public.model_public_identity_contract_payload()
            for reference in ("MR-13DT", "MR-13DU", "MR-9999"):
                with self.subTest(reference=reference), self.assertRaises(ValueError):
                    public.resolve_model_reference(reference)

    def test_unapproved_display_name_or_mapping_changes_fail_report_contract_gate(self):
        from core import research_report_contract as reports
        expected = reports.persistent_report_contract_fingerprints()
        affected = {"model.standard_sop", "model.standard_comparison",
                    "research.target_dl_validation_overview"}
        self.assertEqual(reports.validate_approved_persistent_report_contracts(), ())
        for field, changed_value in (("display_name", "Unapproved model name"),
                                     ("canonical_research_id", "MR-9999"),
                                     ("public_id", "MR-9998")):
            mutated = deepcopy(public.model_public_identity_contract_payload())
            mutated["identities"][0][field] = changed_value
            with self.subTest(field=field), patch.object(
                reports, "model_public_identity_contract_payload", return_value=mutated,
            ):
                actual = reports.persistent_report_contract_fingerprints()
                self.assertEqual({name for name in expected if actual[name] != expected[name]}, affected)
                issues = reports.validate_approved_persistent_report_contracts()
                self.assertTrue(issues)
                for report_id in affected:
                    self.assertTrue(any(report_id in issue for issue in issues), report_id)


if __name__ == "__main__":
    unittest.main()
