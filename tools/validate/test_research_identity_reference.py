"""Research IDs are exact registered keys, separate from descriptive metadata."""

from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from core import breakout_quality_registry as registry


class ResearchIdentityReferenceTests(unittest.TestCase):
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
