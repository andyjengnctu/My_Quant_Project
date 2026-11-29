"""Public names preserve original model resolution and permanent allocations."""
from dataclasses import FrozenInstanceError, replace
import json
import unittest
from unittest.mock import patch

from core import breakout_quality_registry as registry
from core import model_public_identity as public


class ModelPublicIdentityTests(unittest.TestCase):
    def test_every_public_reference_resolves_to_original_spec_and_payload(self):
        before_specs = {k: json.dumps(v.as_dict(), sort_keys=True)
                        for k, v in registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items()}
        before_profiles = {k: json.dumps(v.as_manifest_payload(), sort_keys=True)
                           for k, v in registry._EXPERIMENT_PROFILES.items()}
        for entry in public.MODEL_PUBLIC_IDENTITIES:
            expected = registry.get_continuous_ranker_research_spec(entry.canonical_research_id)
            for reference in (entry.public_id, entry.canonical_research_id,
                              expected.profile_name, expected.profile_name.upper()):
                with self.subTest(reference=reference):
                    self.assertIs(public.resolve_model_reference(f" {reference} "), expected)
                    self.assertEqual(public.model_profile_from_reference(reference), expected.profile_name)
        self.assertEqual(before_specs, {k: json.dumps(v.as_dict(), sort_keys=True)
                                      for k, v in registry._CONTINUOUS_RANKER_RESEARCH_SPECS.items()})
        self.assertEqual(before_profiles, {k: json.dumps(v.as_manifest_payload(), sort_keys=True)
                                         for k, v in registry._EXPERIMENT_PROFILES.items()})

    def test_retained_profiles_without_public_id_keep_existing_resolution(self):
        for spec in registry._CONTINUOUS_RANKER_RESEARCH_SPECS.values():
            self.assertIs(public.resolve_model_reference(spec.model_research_id), spec)
            if public.lookup_model_public_identity(spec.model_research_id) is None:
                self.assertEqual(public.format_model_public_identity(spec.model_research_id), spec.model_research_id)

    def test_unknown_partial_and_withdrawn_references_are_never_guessed(self):
        for reference in ("", "CJ", "13CJ", "0005", "5", "mr-0005", "MR-5",
                          "MR-00005", "MR-9999", "MR-13DT", "MR-13DU", "MR-14"):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                public.resolve_model_reference(reference)

    def test_public_name_projection_is_idempotent_and_not_an_execution_validator(self):
        for entry in public.MODEL_PUBLIC_IDENTITIES:
            expected = f"{entry.public_id}｜{entry.display_name}"
            self.assertEqual(public.format_model_public_identity(entry.canonical_research_id), expected)
            self.assertEqual(public.format_model_public_identity(entry.public_id), expected)
            self.assertEqual(public.format_model_public_identity(expected), expected)
        for text in ("-", "MODEL-REUSE", "MR-13DT", "MR-9999", ""):
            self.assertEqual(public.format_model_public_identity(text), text)

    def test_allocation_and_presentation_payload_cannot_mutate_scientific_owner(self):
        entry = public.MODEL_PUBLIC_IDENTITIES[0]
        with self.assertRaises(FrozenInstanceError):
            entry.public_id = "MR-9999"
        payload = public.model_public_identity_contract_payload()
        payload["identities"][0]["public_id"] = "MR-9999"
        self.assertEqual(public.model_public_identity_contract_payload()["identities"][0]["public_id"], entry.public_id)

    def test_allocation_collision_and_noncanonical_number_forms_fail_closed(self):
        a, b = public.MODEL_PUBLIC_IDENTITIES[:2]
        invalid = (
            (a, replace(b, public_id=a.public_id)),
            (a, replace(b, canonical_research_id=a.canonical_research_id)),
            (a, replace(b, canonical_research_id=a.public_id)),
        )
        for entries in invalid:
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                public.validate_model_public_identities(entries)
        for value in ("MR-0000", "MR-1", "MR-00001", "mr-0001"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                public.validate_model_public_identities((replace(a, public_id=value),))

    def test_alias_cannot_shadow_another_registered_canonical_identity(self):
        a, b = public.MODEL_PUBLIC_IDENTITIES[:2]
        spec_a = registry.get_continuous_ranker_research_spec(a.canonical_research_id)
        spec_b = registry.get_continuous_ranker_research_spec(b.canonical_research_id)
        conflicting = replace(spec_b, model_research_id=a.public_id)
        with patch.dict(registry._CONTINUOUS_RANKER_RESEARCH_SPECS, {
            spec_a.profile_name: spec_a, spec_b.profile_name: conflicting,
        }, clear=True), patch.object(registry, "SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES",
                                     (spec_a.profile_name, spec_b.profile_name)):
            with self.assertRaisesRegex(ValueError, "不唯一"):
                public.resolve_model_reference(a.public_id)

    def test_reserved_alias_does_not_resurrect_a_removed_spec(self):
        a, b = public.MODEL_PUBLIC_IDENTITIES[:2]
        remaining = registry.get_continuous_ranker_research_spec(b.canonical_research_id)
        with patch.dict(registry._CONTINUOUS_RANKER_RESEARCH_SPECS,
                        {remaining.profile_name: remaining}, clear=True), \
             patch.object(registry, "SUPPORTED_CONTINUOUS_RANKER_RESEARCH_PROFILES", (remaining.profile_name,)):
            self.assertIsNotNone(public.lookup_model_public_identity(a.public_id))
            with self.assertRaisesRegex(ValueError, "沒有現行研究實作"):
                public.resolve_model_reference(a.public_id)

    def test_formal_cli_normalizes_only_model_reference_values_without_running(self):
        entry = public.MODEL_PUBLIC_IDENTITIES[0]
        profile = public.model_profile_from_reference(entry.public_id)
        args = ["train-continuous-ranker", "--experiment-profile", entry.public_id,
                f"--reference-experiment-profile={entry.canonical_research_id}", "--seed", "42"]
        original = list(args)
        normalized = public.normalize_model_reference_arguments(args)
        self.assertEqual(normalized, ["train-continuous-ranker", "--experiment-profile", profile,
                                      f"--reference-experiment-profile={profile}", "--seed", "42"])
        self.assertEqual(args, original)
        legacy = ["workflow", "--experiment-profile", "unique_group_sampling"]
        self.assertEqual(public.normalize_model_reference_arguments(legacy), legacy)
        self.assertEqual(public.normalize_model_reference_arguments(["--", "--experiment-profile", entry.public_id]),
                         ["--", "--experiment-profile", entry.public_id])
        self.assertEqual(public.normalize_model_reference_arguments(["--experiment-profile"]), ["--experiment-profile"])
        with self.assertRaises(ValueError):
            public.normalize_model_reference_arguments(["--experiment-profile=MR-9999"])


if __name__ == "__main__":
    unittest.main()
