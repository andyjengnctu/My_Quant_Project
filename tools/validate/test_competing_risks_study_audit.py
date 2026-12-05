"""One-time analysis invariants; retire together with the study Audit."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd

from services.audit.competing_risks_positive_study import _bootstrap, _metrics, _verified


class FrozenStudyAnalysisCases(TestCase):
    def _rows(self):
        return pd.DataFrame({
            "date": pd.to_datetime(["2021-01-04"] * 2 + ["2021-01-05"] * 2),
            "raw_netpnl_twd": [-10., 10., 10., -10.],
            "canonical_net_r": [-1., 2., 2., -1.],
            "top10": [True] * 4, "p": [.5, .5, .8, .2],
            "origin": ["A", "B", "A", "B"],
        })

    def test_ties_same_day_weighting_and_strict_half_are_preserved(self):
        observed = _metrics(self._rows(), "p", "top10")
        self.assertAlmostEqual(observed["same_day_AUC"], .75)
        self.assertAlmostEqual(observed["Brier"], .145)
        self.assertAlmostEqual(observed["CE"], -(.5 * np.log(.5) + .5 * np.log(.8)))
        self.assertEqual(observed["Top10_winner_count"], 2)
        self.assertEqual(observed["Top10_winner_retention"], .5)

    def test_paired_origin_bootstrap_and_missing_provenance(self):
        frame = self._rows().assign(control_p=lambda x: x.p, new_p=lambda x: x.p)
        observed = _bootstrap(frame, "top10", "origin")
        for key in ("Brier_delta_95", "CE_delta_95", "Top10_retention_delta_95"):
            self.assertEqual(observed[key], [0., 0.])
        frame.loc[0, "origin"] = None
        self.assertEqual(_bootstrap(frame, "top10", "origin")["status"], "NULL_UNKNOWN_CLUSTER_PROVENANCE")

    def test_changed_original_evidence_blocks(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            (root / "evidence").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "BLOCKED original evidence"):
                _verified(root, "evidence", "a" * 64)
