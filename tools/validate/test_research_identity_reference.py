"""Research IDs are exact registered keys, separate from descriptive metadata."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from core import breakout_quality_registry as registry


class ResearchIdentityReferenceTests(unittest.TestCase):
    def test_retired_model_identities_cannot_resolve_executable_profiles(self):
        from pathlib import Path
        from core.model_public_identity import resolve_model_reference

        text = (Path(__file__).resolve().parents[2] / "doc/BREAKOUT_QUALITY_EXPERIMENT_REGISTRY.md").read_text(encoding="utf-8")
        section = text.split("<!-- implementation-lifecycle -->", 1)[1].split("<!-- /implementation-lifecycle -->", 1)[0]
        retired = set()
        for line in section.splitlines():
            columns = [value.strip() for value in line.strip().strip("|").split("|")]
            if len(columns) == 3 and columns[1] in {"RETIRED", "CANCELLED"}:
                retired.update(value.strip() for value in columns[0].split(",") if value.strip().startswith("MR-"))
        self.assertTrue(retired)
        registered = {spec.model_research_id for spec in registry._CONTINUOUS_RANKER_RESEARCH_SPECS.values()}
        self.assertFalse(registered & retired)
        for identity in retired:
            with self.subTest(identity=identity), self.assertRaises(ValueError):
                resolve_model_reference(identity)

    def test_formal_comparison_entries_resolve_one_registered_dl_model(self):
        from config.breakout_quality import (
            BREAKOUT_QUALITY_MODEL_ARCHITECTURE,
            BREAKOUT_QUALITY_MODEL_TEST_PROFILES,
        )
        from core.model_public_identity import resolve_model_reference
        from filters.breakout_quality.models.architectures import get_architecture_descriptor

        identities = []
        for identity, profile_name in BREAKOUT_QUALITY_MODEL_TEST_PROFILES:
            with self.subTest(identity=identity):
                spec = resolve_model_reference(identity)
                profile = registry.get_breakout_quality_experiment_profile(profile_name)
                self.assertEqual(spec.profile_name, profile_name)
                self.assertIs(spec, registry.get_continuous_ranker_research_spec(profile_name))
                architecture = get_architecture_descriptor(
                    profile.model_architecture or BREAKOUT_QUALITY_MODEL_ARCHITECTURE
                )
                self.assertTrue(architecture.active)
                self.assertTrue(architecture.runtime_builder_key)
                identities.append(spec.model_research_id)
        self.assertEqual(len(identities), len(set(identities)))

    def test_study_metadata_without_a_model_profile_is_not_a_registration(self):
        original = next(iter(registry._CONTINUOUS_RANKER_RESEARCH_SPECS.values()))
        with self.assertRaisesRegex(ValueError, "未知profile"):
            replace(original, profile_name="unregistered_local_probe",
                    model_research_id="MR-9999")
        study = replace(original, model_research_id="MR-9999")
        with patch.dict(registry._CONTINUOUS_RANKER_RESEARCH_SPECS,
                        {"unregistered_local_probe": study}):
            with self.assertRaisesRegex(RuntimeError, "extra_specs"):
                registry._validate_continuous_ranker_research_spec_attachments()

    def test_one_research_id_cannot_attach_to_multiple_registered_model_profiles(self):
        (profile_a, spec_a), (profile_b, spec_b) = list(
            registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items()
        )[:2]
        with patch.dict(registry._CONTINUOUS_RANKER_RESEARCH_SPECS, {
            profile_b: replace(spec_b, model_research_id=spec_a.model_research_id),
        }):
            with self.assertRaisesRegex(RuntimeError, "duplicate_model_research_ids"):
                registry._validate_continuous_ranker_research_spec_attachments()

    def test_compare_summary_and_fit_coverage_audit_share_registered_models(self):
        from config.breakout_quality import BREAKOUT_QUALITY_MODEL_TEST_PROFILES
        from core.model_public_identity import resolve_model_reference
        from core.research_summary import get_research_summary_model_profiles
        from services.audit.dl_fit_sample_coverage import _inventory

        expected = tuple(BREAKOUT_QUALITY_MODEL_TEST_PROFILES)
        self.assertEqual(get_research_summary_model_profiles(), expected)
        self.assertEqual(_inventory(), expected)
        for identity, profile in expected:
            with self.subTest(identity=identity):
                self.assertIs(resolve_model_reference(identity),
                              registry.get_continuous_ranker_research_spec(profile))

    def test_registered_legacy_profiles_and_exact_ids_resolve_same_owner(self):
        for profile, spec in registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items():
            with self.subTest(research_id=spec.model_research_id):
                self.assertIs(registry.get_continuous_ranker_research_spec(profile), spec)
                self.assertIs(registry.get_continuous_ranker_research_spec(profile.upper()), spec)
                self.assertIs(registry.get_continuous_ranker_research_spec(spec.model_research_id), spec)

    def test_numeric_id_is_supported_only_when_explicitly_registered(self):
        profile, original = next(iter(registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items()))
        numeric = replace(original, model_research_id="MR-0001",
                          experiment_name="MR-0001 Example numeric identity", phase="0001")
        with patch.dict(registry._CONTINUOUS_RANKER_RESEARCH_SPECS, {profile: numeric}, clear=True):
            self.assertIs(registry.get_continuous_ranker_research_spec("MR-0001"), numeric)
            self.assertIs(registry.get_continuous_ranker_research_spec(profile), numeric)
            self.assertEqual(numeric.display_name, "Example numeric identity")
        self.assertIs(registry.get_continuous_ranker_research_spec(profile), original)

    def test_display_metadata_does_not_change_scientific_or_artifact_payloads(self):
        for profile, spec in registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items():
            with self.subTest(profile=profile):
                before = json.dumps(spec.as_dict(), sort_keys=True, ensure_ascii=False)
                artifact = registry.get_breakout_quality_experiment_profile(profile).as_manifest_payload()
                expected = spec.experiment_name.removeprefix(f"{spec.model_research_id} ").strip()
                self.assertEqual(spec.display_name, expected)
                self.assertEqual(before, json.dumps(spec.as_dict(), sort_keys=True, ensure_ascii=False))
                self.assertNotIn("display_name", spec.as_dict())
                self.assertEqual(artifact, registry.get_breakout_quality_experiment_profile(profile).as_manifest_payload())

    def test_description_without_identity_prefix_is_preserved(self):
        original = next(iter(registry._CONTINUOUS_RANKER_RESEARCH_SPECS.values()))
        renamed = replace(original, experiment_name="Descriptive experiment name")
        self.assertEqual(renamed.display_name, "Descriptive experiment name")
        unrelated = replace(original, experiment_name="MR-9999 Unrelated prefix")
        self.assertEqual(unrelated.display_name, "MR-9999 Unrelated prefix")

    def test_ambiguous_registered_id_fails_instead_of_selecting_first(self):
        (profile_a, spec_a), (profile_b, spec_b) = list(registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items())[:2]
        duplicate = replace(spec_b, model_research_id=spec_a.model_research_id)
        with patch.dict(registry._CONTINUOUS_RANKER_RESEARCH_SPECS, {profile_b: duplicate}):
            with self.assertRaisesRegex(ValueError, "不唯一"):
                registry.get_continuous_ranker_research_spec(spec_a.model_research_id)
            self.assertIs(registry.get_continuous_ranker_research_spec(profile_a), spec_a)

    def test_unknown_or_partial_identity_never_guesses_a_profile(self):
        profile, original = next(iter(registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items()))
        numeric = replace(original, model_research_id="MR-0001")
        with patch.dict(registry._CONTINUOUS_RANKER_RESEARCH_SPECS, {profile: numeric}, clear=True):
            for value in ("MR-9999", "mr-0001", "0001", "13CJ", "CJ", ""):
                with self.subTest(reference=value), self.assertRaises(ValueError):
                    registry.get_continuous_ranker_research_spec(value)


if __name__ == "__main__":
    unittest.main()
