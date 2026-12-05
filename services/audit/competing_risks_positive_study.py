"""One-time, read-only analysis of the frozen competing-risks study.

Only already-published scores, observed-risk receipts and verified historical
economic outcomes are read. There is no training, target producer or repair.
This implementation and registration retire after the authorized study.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.breakout_quality_policy import get_breakout_quality_workflow_settings
from core.file_integrity import atomic_write_json
from filters.breakout_quality.artifacts import build_file_manifest
from filters.breakout_quality.joint_mfe_d40 import joint_probabilistic_metrics
from filters.breakout_quality.paths import (
    resolve_filter_point_in_time_dir, SELECTION_POINT_IN_TIME_MANIFEST_FILENAME,
    SELECTION_POINT_IN_TIME_SCORE_FILENAME,
)
from filters.breakout_quality.pit_fold_provenance import validate_pit_fold_evidence
from services.breakout_quality.continuous_target_metrics import same_day_binary_concordance


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _verified(root, relative, digest):
    path = root / relative
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"BLOCKED original evidence changed or missing: {relative}")
    return path


def _directory(root, profile):
    settings = get_breakout_quality_workflow_settings(experiment_profile=profile)
    return resolve_filter_point_in_time_dir(root, settings.filter_id, settings.model_architecture, profile)


def collect_status(definition, *, project_root):
    root = Path(project_root)
    source = definition.source
    paths = [root / source["outcomes"], root / source["frozen_contract"]]
    paths += [_directory(root, source[name]) / SELECTION_POINT_IN_TIME_MANIFEST_FILENAME
              for name in ("control_profile", "treatment_profile")]
    missing = [str(p.relative_to(root)) for p in paths if not p.is_file()]
    return {"status": "BLOCKED" if missing else "READY",
            "reason": "Missing published inputs: " + ", ".join(missing) if missing else "Published inputs only; full hashes verified on run",
            "source": {"display": "Frozen study / canonical published PIT / original natural economic outcomes", "missing": missing}}


def _read_scores(root, profile):
    directory = _directory(root, profile)
    path = directory / SELECTION_POINT_IN_TIME_MANIFEST_FILENAME
    manifest = _json(path)
    settings = get_breakout_quality_workflow_settings(experiment_profile=profile)
    if manifest["seed"] != 42 or manifest["fold_count"] != 6:
        raise ValueError("BLOCKED expected Seed42 six-fold Rolling publication")
    validate_pit_fold_evidence(root, filter_id=settings.filter_id,
                              model_architecture=settings.model_architecture,
                              experiment_profile=profile, manifest=manifest)
    score_path = directory / SELECTION_POINT_IN_TIME_SCORE_FILENAME
    if build_file_manifest(score_path) != manifest["artifacts"]["scores"]:
        raise ValueError("BLOCKED aggregate score provenance")
    frame = pd.read_csv(score_path, dtype={"ticker": str}, parse_dates=["date", "model_information_cutoff"])
    if frame.duplicated(["ticker", "date"]).any() or not (frame.model_information_cutoff < frame.date).all():
        raise ValueError("BLOCKED duplicate or non-PIT information dates")
    p = frame.positive_p_positive.to_numpy(dtype=np.float32).astype(float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("BLOCKED invalid full-cycle probabilities")
    frame["positive_p_positive"] = p
    return frame, manifest, directory


def _loss_rows(y, p):
    clipped = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    return (p - y) ** 2, -(y * np.log(clipped) + (1 - y) * np.log1p(-clipped))


def _metrics(frame, column, top10):
    if frame.empty:
        return {"N": 0, "Brier": None, "CE": None, "same_day_AUC": None, "Top10_winner_retention": None}
    y = (frame.raw_netpnl_twd.to_numpy() > 0).astype(int)
    p = frame[column].to_numpy(float)
    # Consume the same categorical probability scoring owner as the model SOP.
    proper = joint_probabilistic_metrics(np.column_stack([1 - p, p]), y,
                                         class_count=2, positive_class=1, input_is_probability=True)
    same_day = same_day_binary_concordance(pd.DataFrame({"date": frame.date,
                                                       "label": y, "target_raw_r": p}))
    winner = frame[top10].to_numpy(bool) & (frame.canonical_net_r.to_numpy() > 1)
    return {"N": len(frame), "dates": int(frame.date.nunique()), "positive_count": int(y.sum()),
            "Brier": proper["joint_event_brier"], "CE": proper["cross_entropy"],
            "same_day_AUC": same_day["mean_date_concordance"], "same_day_evidence": same_day,
            "mean_p": float(p.mean()), "strict_p_gt_half_rate": float((p > .5).mean()),
            "saturated_probability_count": int(((p == 0) | (p == 1)).sum()),
            "probability_quantiles": dict(zip(["min", "p01", "p10", "p50", "p90", "p99", "max"],
                                               np.quantile(p, [0, .01, .1, .5, .9, .99, 1]).tolist())),
            "Top10_winner_count": int(winner.sum()),
            "Top10_winner_admitted": int((winner & (p > .5)).sum()),
            "Top10_winner_retention": float((winner & (p > .5)).sum() / winner.sum()) if winner.any() else None}


def _bootstrap(frame, top10, cluster):
    unknown = int(frame[cluster].isna().sum())
    if unknown or frame.empty:
        return {"status": "NULL_UNKNOWN_CLUSTER_PROVENANCE", "unknown_rows": unknown}
    y = (frame.raw_netpnl_twd.to_numpy() > 0).astype(int)
    b0, c0 = _loss_rows(y, frame.control_p.to_numpy())
    b1, c1 = _loss_rows(y, frame.new_p.to_numpy())
    winner = frame[top10].to_numpy(bool) & (frame.canonical_net_r.to_numpy() > 1)
    values = pd.DataFrame({"cluster": frame[cluster].to_numpy(), "n": 1,
                           "db": b1 - b0, "dc": c1 - c0, "nw": winner.astype(int),
                           "dr": winner * ((frame.new_p.to_numpy() > .5).astype(int)
                                           - (frame.control_p.to_numpy() > .5).astype(int))})
    a = values.groupby("cluster", sort=True).sum().to_numpy(float)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(500):
        sample = a[rng.integers(0, len(a), size=len(a))].sum(axis=0)
        draws.append([sample[1] / sample[0], sample[2] / sample[0], sample[4] / sample[3] if sample[3] else np.nan])
    draws = np.asarray(draws)
    return {"status": "PAIRED_DEPENDENCE_SENSITIVITY", "clusters": len(a), "rows": len(frame),
            "seed": 42, "replicates": 500, "direction": "treatment minus control",
            **{name: np.nanquantile(draws[:, i], [.025, .975]).tolist()
               for i, name in enumerate(["Brier_delta_95", "CE_delta_95", "Top10_retention_delta_95"])}}


def _origins(root, definition, final_proof, inventory):
    base = (root / "outputs/filters/breakout_quality/censored_phase_evidence"
            / definition.source["treatment_profile"] / "seed_42")
    candidates = [p for p in base.glob("*.json")
                  if _json(p)["phase_evidence"]["ordered_risk_sha256"] == final_proof["ordered_risk_sha256"]]
    if len(candidates) != 1:
        raise ValueError("BLOCKED exact published as-of origin index unavailable/ambiguous")
    index = _json(candidates[0])
    if index["input_inventory"] != inventory:
        raise ValueError("BLOCKED risk/outcome market inventory mismatch")
    rows = []
    for receipt in index["artifacts"]:
        path = _verified(root, receipt["path"], receipt["sha256"])
        with np.load(path, allow_pickle=False) as records:
            dates, origins = records["information_date"], records["origin"]
            known = origins != ""
            rows.extend(zip([receipt["ticker"]] * int(known.sum()), dates[known], origins[known]))
    frame = pd.DataFrame(rows, columns=["ticker", "date", "origin"])
    frame["date"] = pd.to_datetime(frame.date)
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("BLOCKED duplicate information-date origins")
    return frame, str(candidates[0].relative_to(root))


def run_formal_audit(definition, *, project_root, quiet=False):
    root = Path(project_root)
    source = definition.source
    frozen = _verified(root, source["frozen_contract"], source["frozen_contract_sha256"])
    original = root / source["original_study"]
    old_manifest = _json(original / "artifact_manifest.json")
    outcomes = _verified(root, source["outcomes"], source["outcomes_sha256"])
    if old_manifest["files"]["analysis_stock_days.csv.gz"]["sha256"] != source["outcomes_sha256"]:
        raise ValueError("BLOCKED original outcome manifest identity")
    protection = _json(root / source["protected_inputs"])
    for name, digest in protection["protected_artifacts"].items():
        _verified(root, name, digest)
    control, control_manifest, _ = _read_scores(root, source["control_profile"])
    treatment, treatment_manifest, directory = _read_scores(root, source["treatment_profile"])
    if control_manifest["source_dataset"]["source_data_inventory"] != treatment_manifest["source_dataset"]["source_data_inventory"]:
        raise ValueError("BLOCKED control/treatment market inventory differs")
    frame = pd.read_csv(outcomes, dtype={"ticker": str}, parse_dates=["date", "maturity"])
    if frame.duplicated(["ticker", "date"]).any():
        raise ValueError("BLOCKED historical outcome duplicates")
    frame["control_p"] = frame.positive_p_positive.to_numpy(dtype=np.float32).astype(float)
    c = control[["ticker", "date", "positive_p_positive"]].rename(columns={"positive_p_positive": "verified_control_p"})
    frame = frame.merge(c, on=["ticker", "date"], validate="one_to_one", how="outer", indicator=True)
    if not (frame._merge == "both").all() or not np.array_equal(frame.control_p, frame.verified_control_p):
        raise ValueError("BLOCKED original control score pairing")
    frame = frame.drop(columns="_merge")
    new = treatment[["ticker", "date", "positive_p_positive"]].rename(columns={"positive_p_positive": "new_p"})
    frame = frame.merge(new, on=["ticker", "date"], validate="one_to_one", how="outer", indicator=True)
    if not (frame._merge == "both").all():
        raise ValueError("BLOCKED treatment stock-day coverage differs")
    frame = frame.drop(columns="_merge")
    priors, fold_evidence, final_proof = {}, [], None
    for row in treatment_manifest["folds"]:
        fold = _json(directory / "folds" / row["fold_id"] / "manifest.json")
        phases = fold["source_contract"]["censored_phase_supervision"]
        proof = phases["final_ids"]
        n0, n1 = proof["selected_nonpositive_events"], proof["selected_positive_events"]
        if min(n0, n1) < 20:
            raise ValueError("BLOCKED lawful class-prior cause support")
        year = pd.Timestamp(fold["planned_periods"]["score_start"]).year
        priors[year] = n1 / (n0 + n1)
        fold_evidence.append({"fold_id": row["fold_id"], "selected_epoch": fold["selected_epoch"],
                              "lawful_prior": priors[year], "risk_phases": phases,
                              "checkpoint": fold["artifacts"]["checkpoint"]})
        final_proof = proof
    frame["lawful_prior"] = frame.date.dt.year.map(priors)
    if frame.lawful_prior.isna().any():
        raise ValueError("BLOCKED score year lacks a pre-fold lawful prior")
    origins, origin_receipt = _origins(root, definition, final_proof,
                                      treatment_manifest["source_dataset"]["source_data_inventory"])
    frame = frame.merge(origins, on=["ticker", "date"], how="left", validate="one_to_one")
    # Fixed chronological blocks use every legal scoring date, including dates
    # with no naturally completed labels. No metric defines block membership.
    calendar = sorted(frame.date.unique())
    frame["date_block"] = frame.date.map({day: i // 20 for i, day in enumerate(calendar)})
    natural = frame.natural.to_numpy(bool)
    if (frame.loc[natural, "forced"].to_numpy(bool).any()
            or not np.isfinite(frame.loc[natural, "raw_netpnl_twd"]).all()
            or (frame.loc[natural, "maturity"] > pd.Timestamp("2026-03-02")).any()):
        raise ValueError("BLOCKED invalid natural full-cycle outcome mask")
    rows, conditions, uncertainty = [], [], {}
    for cohort, scope, top10 in (("Global", np.ones(len(frame), bool), "cx_top10_global"),
                                ("Breakout", frame.breakout.to_numpy(bool), "cx_top10_breakout")):
        for year in [2021, 2022, 2023, 2024, 2025, 2026, "pooled_2021_2025"]:
            period = frame.date.dt.year <= 2025 if isinstance(year, str) else frame.date.dt.year == year
            all_rows = frame.loc[scope & period]
            selected = frame.loc[scope & period & natural]
            row = {"cohort": cohort, "year": year, "stock_days": len(all_rows),
                   "natural": len(selected), "forced": int(all_rows.forced.sum()),
                   "NULL_or_unmatured": int((~all_rows.natural).sum()),
                   "partial_year": year == 2026,
                   **{name: _metrics(selected, column, top10) for name, column in
                      (("control", "control_p"), ("treatment", "new_p"), ("prior", "lawful_prior"))}}
            rows.append(row)
            def require(name, passed):
                conditions.append({"cohort": cohort, "year": year, "criterion": name,
                                   "status": "INCOMPLETE" if passed is None else "PASS" if passed else "FAIL"})
            a, b, prior = row["control"], row["treatment"], row["prior"]
            if year in (2021, 2022, 2023, 2024, 2025):
                for metric in ("Brier", "CE"):
                    require(f"treatment {metric} < lawful FIT prior", b[metric] < prior[metric] if b[metric] is not None else None)
            if isinstance(year, str):
                for metric in ("Brier", "CE"):
                    require(f"treatment {metric} < control", b[metric] < a[metric] if b[metric] is not None else None)
                require("same-day AUC > .5 and >= control", b["same_day_AUC"] > .5 and b["same_day_AUC"] >= a["same_day_AUC"] if b["same_day_AUC"] is not None else None)
                require("fixed Top10 >1R winner retention >= control", b["Top10_winner_retention"] >= a["Top10_winner_retention"] if b["Top10_winner_retention"] is not None else None)
                uncertainty[cohort] = {key: _bootstrap(selected, top10, key) for key in ("origin", "date_block")}
    status = "BLOCKED_REQUIRED_SUPPORT" if any(c["status"] == "INCOMPLETE" for c in conditions) else "MODEL_QUALITY_FAIL" if any(c["status"] == "FAIL" for c in conditions) else "MODEL_QUALITY_PASS"
    result = {"status": status, "scientific_scope": "Iterative research OOS; single Seed42; no fitting, tuning or promotion in this audit",
              "frozen_contract": str(frozen.relative_to(root)), "outcome_source": source["outcomes"],
              "outcome_source_sha256": source["outcomes_sha256"], "origin_receipt": origin_receipt,
              "protected_artifacts_unchanged": len(protection["protected_artifacts"]),
              "lawful_priors": priors, "folds": fold_evidence, "rows": rows,
              "gate_conditions": conditions, "uncertainty": uncertainty,
              "partial_2026_unknown_origin_rows": int(frame.loc[frame.date.dt.year == 2026, "origin"].isna().sum()),
              "limitations": _json(frozen)["time_distribution"]["assumptions"],
              "strategy_permission": "Completed quality FAIL may proceed only under the existing controlled-research source authorization; source/PIT/SOP incompleteness stops."}
    out = root / source["study_output"]
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / "model_scientific_result.json", result)
    table = pd.json_normalize(rows)
    table.to_csv(out / "model_by_fold_and_cohort.csv", index=False, encoding="utf-8-sig")
    lines = [f"# Competing Risks Positive — {status}", "", "既有正式 Model SOP 外的一次性唯讀分析；差值均為 treatment minus control。", "",
             "|範圍|年份|自然樣本|Brier control/new/prior|CE control/new/prior|同日 AUC control/new|Top10 大贏家保留 control/new|", "|---|---|---:|---|---|---|---|"]
    def fmt(value):
        return "NULL" if value is None else f"{value:.6f}"
    for row in rows:
        a, b, p = row["control"], row["treatment"], row["prior"]
        lines.append(f"|{row['cohort']}|{row['year']}|{row['natural']}|{' / '.join(fmt(x['Brier']) for x in (a,b,p))}|{' / '.join(fmt(x['CE']) for x in (a,b,p))}|{fmt(a['same_day_AUC'])} / {fmt(b['same_day_AUC'])}|{fmt(a['Top10_winner_retention'])} / {fmt(b['Top10_winner_retention'])}|")
    lines += ["", "完整逐折來源、合法先驗、Gate 每項正反結果、NULL 與 bootstrap 區間：model_scientific_result.json。", "", "2026 僅部分年度，與完整年度 Gate 分帳。尾端與獨立設限假設未被市場資料證明；同 origin 重複採 composite likelihood，不能視為獨立交易。"]
    (out / "model_read_only_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not quiet:
        print("\n".join(lines), flush=True)
    return {"status": status, "result": str(out / "model_scientific_result.json"), "markdown": str(out / "model_read_only_analysis.md")}
