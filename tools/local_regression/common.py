from __future__ import annotations

import csv
import errno
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from zoneinfo import ZoneInfo

from config.execution_policy import DEFAULT_PORTFOLIO_MAX_POSITIONS, DEFAULT_PORTFOLIO_ROTATION
from core.file_integrity import compute_file_sha256
from core.output_retention import LOCAL_REGRESSION_RETENTION_MODE, is_local_regression_bundle
from core.path_utils import (
    contains_any_path_separator as _contains_any_path_separator,
    is_windows_absolute_path as _is_windows_absolute_path,
    split_cross_platform_parts as _split_cross_platform_parts,
)
TAIPEI_TZ = ZoneInfo("Asia/Taipei")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOCAL_REGRESSION_DIR = PROJECT_ROOT / "tools" / "local_regression"
DEFAULT_MANIFEST_PATH = LOCAL_REGRESSION_DIR / "manifest.json"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "local_regression"
REDUCED_DATASET_DIR = PROJECT_ROOT / "data" / "tw_stock_data_vip_reduced"
LOCAL_REGRESSION_RUN_DIR_ENV = "V16_LOCAL_REGRESSION_RUN_DIR"
ARTIFACTS_MANIFEST_FILENAME = "artifacts_manifest.json"
MANIFEST_DEFAULTS: Dict[str, Any] = {
    "benchmark_ticker": "0050",
    "bundle_name": "to_chatgpt_bundle.zip",
    "dataset": "reduced",
    "test_cpu_threads": 1,
    "synthetic_workers": 8,
    "detail_tools_keep_last_n": 5,
    "detail_tools_max_age_days": 14,
    "local_regression_keep_last_n": 20,
    "local_regression_max_age_days": 30,
    "local_regression_retention_mode": LOCAL_REGRESSION_RETENTION_MODE,
    "ml_smoke_timeout_sec": 300,
    "ml_smoke_trials": 1,
    "performance_quick_gate_max_sec": 45,
    "performance_consistency_max_sec": 80,
    "performance_synthetic_case_max_sec": 15,
    "performance_chain_checks_max_sec": 60,
    "performance_ml_smoke_max_sec": 45,
    "performance_meta_quality_max_sec": 30,
    "performance_critical_path_max_sec": 110,
    "performance_strict_timing_gates": False,  # True only for dedicated idle-host performance benchmarking.
    "performance_optimizer_trial_avg_max_sec": 15,
    "coverage_line_min_percent": 55,
    "coverage_branch_min_percent": 50,
    "coverage_critical_line_min_percent": 30,
    "coverage_critical_branch_min_percent": 25,
    "portfolio_enable_rotation": DEFAULT_PORTFOLIO_ROTATION == "on",
    "portfolio_max_positions": DEFAULT_PORTFOLIO_MAX_POSITIONS,
    "portfolio_start_year": 2015,
    "retention_enabled": True,
    "subprocess_timeout_sec": 300,
    "summary_tools_keep_last_n": 10,
    "summary_tools_max_age_days": 30,
}
MANIFEST_INT_FIELDS = {
    "test_cpu_threads",
    "synthetic_workers",
    "detail_tools_keep_last_n",
    "detail_tools_max_age_days",
    "local_regression_keep_last_n",
    "local_regression_max_age_days",
    "ml_smoke_timeout_sec",
    "ml_smoke_trials",
    "performance_quick_gate_max_sec",
    "performance_consistency_max_sec",
    "performance_synthetic_case_max_sec",
    "performance_chain_checks_max_sec",
    "performance_ml_smoke_max_sec",
    "performance_meta_quality_max_sec",
    "performance_critical_path_max_sec",
    "performance_optimizer_trial_avg_max_sec",
    "coverage_line_min_percent",
    "coverage_branch_min_percent",
    "coverage_critical_line_min_percent",
    "coverage_critical_branch_min_percent",
    "portfolio_max_positions",
    "portfolio_start_year",
    "subprocess_timeout_sec",
    "summary_tools_keep_last_n",
    "summary_tools_max_age_days",
}
MANIFEST_BOOL_FIELDS = {
    "performance_strict_timing_gates",
    "portfolio_enable_rotation",
    "retention_enabled",
}
MANIFEST_STR_FIELDS = {
    "benchmark_ticker",
    "bundle_name",
    "dataset",
}
DATASET_INFO_KEYS = (
    "dataset_dir",
    "source",
    "csv_count",
    "reused_existing",
    "csv_total_bytes",
    "csv_members_sha256",
    "csv_content_sha256",
    "fingerprint_algorithm",
    "extracted_files",
)



class LocalRegressionError(RuntimeError):
    pass


def _normalize_bundle_name(bundle_name: Any) -> str:
    raw_value = os.fspath(bundle_name).strip()
    if raw_value == "":
        raise LocalRegressionError("manifest 欄位 bundle_name 不可空白")
    if _contains_any_path_separator(raw_value):
        raise LocalRegressionError("manifest 欄位 bundle_name 只能是單一 zip 檔名，不可包含路徑分隔")

    bundle_path = Path(raw_value)
    if bundle_path.is_absolute():
        raise LocalRegressionError("manifest 欄位 bundle_name 不可為絕對路徑")

    parts = bundle_path.parts
    if len(parts) != 1 or parts[0] in {"", ".", ".."}:
        raise LocalRegressionError("manifest 欄位 bundle_name 只能是單一 zip 檔名")

    normalized = parts[0]
    if not normalized.lower().endswith(".zip"):
        raise LocalRegressionError("manifest 欄位 bundle_name 需要 .zip 副檔名")
    return normalized



def _resolve_local_regression_run_dir_from_env(raw_value: str) -> Path:
    normalized = os.fspath(raw_value).strip()
    if normalized == "":
        raise LocalRegressionError(f"{LOCAL_REGRESSION_RUN_DIR_ENV} 不可空白")

    normalized_value, normalized_parts = _split_cross_platform_parts(normalized)
    path_obj = Path(normalized)
    if path_obj.is_absolute():
        resolved = path_obj.resolve()
    elif _is_windows_absolute_path(normalized):
        raise LocalRegressionError(f"{LOCAL_REGRESSION_RUN_DIR_ENV} 必須落在 {(OUTPUT_ROOT / '_staging').resolve()}")
    else:
        if any(part in {"", ".", ".."} for part in normalized_parts):
            raise LocalRegressionError(f"{LOCAL_REGRESSION_RUN_DIR_ENV} 不可包含 . 或 ..")
        resolved = (PROJECT_ROOT / normalized_value).resolve()

    allowed_root = (OUTPUT_ROOT / "_staging").resolve()
    try:
        resolved.relative_to(allowed_root)
    except ValueError as exc:
        raise LocalRegressionError(f"{LOCAL_REGRESSION_RUN_DIR_ENV} 必須落在 {allowed_root}") from exc

    ensure_dir(resolved)
    return resolved

def taipei_now() -> datetime:
    return datetime.now(TAIPEI_TZ)


def timestamp_text() -> str:
    return taipei_now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


_ATOMIC_REPLACE_MAX_ATTEMPTS = 6
_ATOMIC_REPLACE_RETRY_DELAY_SEC = 0.05
_RETRYABLE_ATOMIC_REPLACE_WINERRORS = {5, 32}
_RETRYABLE_ATOMIC_REPLACE_ERRNOS = {errno.EACCES, errno.EBUSY, errno.EPERM}


def _is_retryable_atomic_replace_error(exc: BaseException) -> bool:
    if isinstance(exc, PermissionError):
        return True
    if not isinstance(exc, OSError):
        return False
    if getattr(exc, "winerror", None) in _RETRYABLE_ATOMIC_REPLACE_WINERRORS:
        return True
    return getattr(exc, "errno", None) in _RETRYABLE_ATOMIC_REPLACE_ERRNOS


def _atomic_replace_file(temp_path: Path, path: Path) -> None:
    last_exc: Optional[BaseException] = None
    for attempt in range(1, _ATOMIC_REPLACE_MAX_ATTEMPTS + 1):
        try:
            os.replace(temp_path, path)
            return
        except Exception as exc:
            last_exc = exc
            if not _is_retryable_atomic_replace_error(exc) or attempt >= _ATOMIC_REPLACE_MAX_ATTEMPTS:
                raise
            time.sleep(_ATOMIC_REPLACE_RETRY_DELAY_SEC * attempt)
    if last_exc is not None:
        raise last_exc


def _atomic_replace_text(path: Path, text: str, *, encoding: str, newline: Optional[str] = None) -> Path:
    ensure_dir(path.parent)
    temp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temp_path.open("w", encoding=encoding, newline=newline) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _atomic_replace_file(temp_path, path)
    except Exception as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            add_note = getattr(exc, "add_note", None)
            cleanup_detail = f"atomic temp cleanup failed: {type(cleanup_exc).__name__}: {cleanup_exc}"
            if callable(add_note):
                add_note(cleanup_detail)
        raise
    return path


def write_json(path: Path, payload: Dict[str, Any]) -> Path:
    json_text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    return _atomic_replace_text(path, json_text, encoding="utf-8")


def write_text(path: Path, text: str) -> Path:
    return _atomic_replace_text(path, text, encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, Any]], fieldnames: List[str]) -> Path:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return _atomic_replace_text(path, buffer.getvalue(), encoding="utf-8-sig", newline="")


def load_manifest(path: Optional[Path] = None) -> Dict[str, Any]:
    manifest_path = DEFAULT_MANIFEST_PATH if path is None else Path(path)
    payload = read_json(manifest_path)
    if not isinstance(payload, dict):
        raise LocalRegressionError(f"manifest 根層必須是 object/dict，收到: {type(payload).__name__}")

    unknown_keys = sorted(set(payload) - set(MANIFEST_DEFAULTS))
    if unknown_keys:
        raise LocalRegressionError(f"manifest 含未知欄位: {unknown_keys}")

    merged: Dict[str, Any] = {**MANIFEST_DEFAULTS, **payload}
    for field_name in sorted(MANIFEST_INT_FIELDS):
        raw_value = merged[field_name]
        if isinstance(raw_value, bool) or not isinstance(raw_value, int):
            raise LocalRegressionError(f"manifest 欄位 {field_name} 需要 int，收到: {raw_value!r}")
        if raw_value < 0:
            raise LocalRegressionError(f"manifest 欄位 {field_name} 需要 >= 0，收到: {raw_value!r}")

    for field_name in sorted(MANIFEST_BOOL_FIELDS):
        raw_value = merged[field_name]
        if not isinstance(raw_value, bool):
            raise LocalRegressionError(f"manifest 欄位 {field_name} 需要 bool，收到: {raw_value!r}")

    if merged["test_cpu_threads"] < 1:
        raise LocalRegressionError("manifest 欄位 test_cpu_threads 需要 >= 1")
    if merged["synthetic_workers"] < 1:
        raise LocalRegressionError("manifest 欄位 synthetic_workers 需要 >= 1")

    for field_name in sorted(MANIFEST_STR_FIELDS):
        raw_value = str(merged[field_name]).strip()
        if raw_value == "":
            raise LocalRegressionError(f"manifest 欄位 {field_name} 不可空白")
        merged[field_name] = raw_value

    merged["bundle_name"] = _normalize_bundle_name(merged["bundle_name"])
    if (not isinstance(merged["local_regression_retention_mode"], str)
            or merged["local_regression_retention_mode"] not in {"both", "either", "count", "age"}):
        raise LocalRegressionError("local_regression_retention_mode 必須是 both/either/count/age")
    dataset = merged["dataset"].lower()
    if dataset != "reduced":
        raise LocalRegressionError(f"local regression 只支援 reduced，收到: {dataset}")
    merged["dataset"] = dataset
    merged["manifest_path"] = str(manifest_path)
    return merged


def test_cpu_thread_environment(manifest: Dict[str, Any]) -> Dict[str, str]:
    """Bound nested CPU pools in isolated test children, never Research/Trading."""
    count = str(manifest["test_cpu_threads"])
    return {name: count for name in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    )}


@contextmanager
def synthetic_cpu_thread_budget():
    """Also cover direct/reused-process synthetic runs and restore on failure."""
    import torch

    count = int(load_manifest()["test_cpu_threads"])
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(count)
        yield
    finally:
        torch.set_num_threads(previous)


def build_python_env(extra_env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("V16_DATASET_PROFILE", "reduced")
    env.setdefault("V16_VALIDATE_DATASET", "reduced")
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    return env


def run_command(
    args: List[str],
    *,
    input_text: Optional[str] = None,
    timeout: int = 300,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
) -> Dict[str, Any]:
    started = time.time()
    cmd_text = " ".join(args)
    try:
        proc = subprocess.run(
            args,
            input=input_text,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            cwd=str(PROJECT_ROOT if cwd is None else cwd),
            env=build_python_env(env),
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.time() - started
        stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout.decode("utf-8", errors="replace") if exc.stdout else "")
        stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr.decode("utf-8", errors="replace") if exc.stderr else "")
        stderr = (stderr + ("\n" if stderr else "") + f"TimeoutExpired: command exceeded {timeout} seconds").strip()
        return {
            "args": args,
            "cmd": cmd_text,
            "returncode": 124,
            "stdout": stdout,
            "stderr": stderr,
            "duration_sec": round(elapsed, 3),
            "timed_out": True,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "timeout_sec": timeout,
        }
    except OSError as exc:
        elapsed = time.time() - started
        return {
            "args": args,
            "cmd": cmd_text,
            "returncode": 127,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "duration_sec": round(elapsed, 3),
            "timed_out": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "timeout_sec": timeout,
        }

    elapsed = time.time() - started
    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    return {
        "args": args,
        "cmd": cmd_text,
        "returncode": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
        "duration_sec": round(elapsed, 3),
        "timed_out": False,
        "error_type": "",
        "error_message": "",
        "timeout_sec": timeout,
    }


def summarize_result(name: str, ok: bool, *, detail: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = {"name": name, "status": "PASS" if ok else "FAIL", "detail": detail}
    if extra:
        payload.update(extra)
    return payload


def summarize_timing_budget_result(
    name: str,
    within_budget: bool,
    *,
    manifest: Dict[str, Any],
    detail: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Preserve measured wall-time while separating advisory latency from formal failures.

    A duration threshold is a repeatable benchmark only on a controlled host.
    On a shared workstation, a completed, correct test exceeding that threshold
    is a visible WARN.  Explicit strict mode restores the original hard gate.
    A real process timeout / failed assertion is still a FAIL in the caller.
    """
    payload = summarize_result(name, within_budget, detail=detail, extra=extra)
    if not within_budget and not bool(manifest.get("performance_strict_timing_gates", False)):
        payload["status"] = "WARN"
        payload["timing_gate_mode"] = "advisory"
    else:
        payload["timing_gate_mode"] = "strict" if bool(manifest.get("performance_strict_timing_gates", False)) else "advisory"
    return payload


def summarize_blocked_result(
    name: str,
    *,
    blocked_by: str,
    detail: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Describe a downstream check that cannot be judged after an upstream failure.

    ``BLOCKED`` is intentionally distinct from ``FAIL``: the upstream check remains
    the formal root cause, while this result records why a dependent assertion was
    not meaningful.  Callers must still treat BLOCKED as non-PASS for overall gate
    completion.
    """

    payload = {
        "name": name,
        "status": "BLOCKED",
        "detail": detail,
        "blocked_by": str(blocked_by),
    }
    if extra:
        payload.update(extra)
    return payload


def partition_result_statuses(results: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Partition formal results without turning dependent BLOCKED checks into root FAILs."""

    failures = [item["name"] for item in results if item.get("status") == "FAIL"]
    blocked = [item["name"] for item in results if item.get("status") == "BLOCKED"]
    warnings = [
        item["name"] for item in results
        if item.get("status") == "WARN" and str(item.get("name", "")).startswith("performance_")
    ]
    # Only declared performance telemetry can be advisory; an unrelated WARN
    # (or any other unknown status) must still fail closed.
    non_pass = [
        item["name"] for item in results
        if item.get("status") != "PASS" and not (
            item.get("status") == "WARN" and str(item.get("name", "")).startswith("performance_")
        )
    ]
    return {
        "failures": failures,
        "blocked": blocked,
        "warnings": warnings,
        "non_pass": non_pass,
    }


def resolve_run_dir(script_name: str) -> Path:
    env_run_dir = os.environ.get(LOCAL_REGRESSION_RUN_DIR_ENV, "").strip()
    if env_run_dir:
        return _resolve_local_regression_run_dir_from_env(env_run_dir)
    run_dir = OUTPUT_ROOT / "_staging" / f"{timestamp_text()}_{script_name}_{uuid.uuid4().hex[:8]}"
    ensure_dir(run_dir)
    return run_dir


def create_staging_run_dir(prefix: str = "test_suite") -> Path:
    run_dir = OUTPUT_ROOT / "_staging" / f"{timestamp_text()}_{prefix}_{uuid.uuid4().hex[:8]}"
    ensure_dir(run_dir)
    return run_dir


def read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return read_json(path)


def build_bundle_zip(run_dir: Path, bundle_name: str, *, include_paths: Optional[List[Path]] = None) -> Path:
    normalized_bundle_name = _normalize_bundle_name(bundle_name)
    bundle_path = run_dir / normalized_bundle_name
    if bundle_path.exists():
        bundle_path.unlink()

    if include_paths is None:
        include_iter = [path for path in sorted(run_dir.rglob("*")) if path.is_file() and path != bundle_path]
    else:
        include_iter = []
        seen = set()
        for raw_path in include_paths:
            path = raw_path.resolve()
            if not path.exists() or not path.is_file() or path == bundle_path.resolve():
                continue
            rel = path.relative_to(run_dir.resolve())
            if rel in seen:
                continue
            seen.add(rel)
            include_iter.append(path)

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in include_iter:
            zf.write(file_path, file_path.relative_to(run_dir))
    return bundle_path


def select_bundle_paths(run_dir: Path, *, overall_ok: bool) -> List[Path]:
    if overall_ok:
        preferred = [
            run_dir / "master_summary.json",
            run_dir / "preflight_summary.json",
            run_dir / "preflight_summary.txt",
            run_dir / "dataset_prepare_summary.json",
            run_dir / "dataset_prepare_summary.txt",
            run_dir / "quick_gate_summary.json",
            run_dir / "validate_consistency_summary.json",
            run_dir / "chain_summary.json",
            run_dir / "chain_summary.csv",
            run_dir / "ml_smoke_summary.json",
            run_dir / "console_tail.txt",
            run_dir / "artifacts_manifest.json",
        ]
        return [path for path in preferred if path.exists()]
    return [path for path in sorted(run_dir.rglob("*")) if path.is_file() and path.name != "to_chatgpt_bundle.zip"]


def cleanup_staging_dir(run_dir: Path) -> None:
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)


def gather_recent_console_tail(run_dir: Path, limit_lines: int = 80) -> str:
    chunks: List[str] = []
    for log_path in sorted(run_dir.glob("*.log")):
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError as exc:
            chunks.append(f"===== {log_path.name} =====\n[read_error] {type(exc).__name__}: {exc}")
            continue
        chunks.append(f"===== {log_path.name} =====\n" + "\n".join(lines[-limit_lines:]))
    return "\n\n".join(chunks).strip()


def resolve_git_commit() -> str:
    try:
        result = run_command(["git", "rev-parse", "--short", "HEAD"], timeout=30)
        if result["returncode"] == 0:
            return result["stdout"].strip()
        err_text = result["stderr"].strip() or result["stdout"].strip() or f"returncode={result['returncode']}"
        print(
            f"⚠️ git rev-parse 失敗，git_commit 將標記為 unknown: {err_text}",
            file=sys.stderr,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(
            f"⚠️ git rev-parse 失敗，git_commit 將標記為 unknown: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
    return "unknown"



def build_artifacts_manifest(run_dir: Path) -> Dict[str, Any]:
    artifacts = []
    manifest_path = run_dir / ARTIFACTS_MANIFEST_FILENAME
    for path in sorted(run_dir.rglob("*")):
        if path.is_dir() or path == manifest_path:
            continue
        artifacts.append({
            "relative_path": str(path.relative_to(run_dir)).replace("\\", "/"),
            "size_bytes": path.stat().st_size,
            "sha256": compute_file_sha256(path),
        })
    return {"artifact_count": len(artifacts), "artifacts": artifacts}


def _current_dataset_csv_members() -> List[str]:
    if not REDUCED_DATASET_DIR.is_dir():
        return []
    return sorted(
        str(path.relative_to(REDUCED_DATASET_DIR)).replace("\\", "/")
        for path in REDUCED_DATASET_DIR.rglob("*.csv")
    )


def _build_dataset_fingerprint(dataset_dir: Path, members: List[str]) -> Dict[str, Any]:
    members_digest = hashlib.sha256()
    content_digest = hashlib.sha256()
    total_size_bytes = 0

    for rel_path in members:
        file_path = dataset_dir / rel_path
        stat = file_path.stat()
        file_sha256 = compute_file_sha256(file_path)
        total_size_bytes += int(stat.st_size)

        members_digest.update(rel_path.encode("utf-8"))
        members_digest.update(b"\0")
        members_digest.update(str(int(stat.st_size)).encode("ascii"))
        members_digest.update(b"\0")

        content_digest.update(rel_path.encode("utf-8"))
        content_digest.update(b"\0")
        content_digest.update(file_sha256.encode("ascii"))
        content_digest.update(b"\0")

    return {
        "csv_total_bytes": total_size_bytes,
        "csv_members_sha256": members_digest.hexdigest(),
        "csv_content_sha256": content_digest.hexdigest(),
        "fingerprint_algorithm": "sha256",
    }


def _validate_reduced_dataset_contract(actual_members: List[str]) -> None:
    if not actual_members:
        raise FileNotFoundError(
            f"找不到 reduced dataset；請確認 {REDUCED_DATASET_DIR} 存在，且內含至少一個 CSV 檔案。"
        )

    unique_members = sorted(set(actual_members))
    if len(unique_members) != len(actual_members):
        raise LocalRegressionError("reduced dataset CSV 成員不可重複")


def ensure_reduced_dataset() -> Dict[str, Any]:
    actual_members = _current_dataset_csv_members()
    _validate_reduced_dataset_contract(actual_members)

    return {
        "dataset_dir": str(REDUCED_DATASET_DIR),
        "source": "repo_data_dir",
        "csv_count": len(actual_members),
        "reused_existing": True,
        **_build_dataset_fingerprint(REDUCED_DATASET_DIR, actual_members),
    }


def archive_bundle_history(bundle_path: Path, *, prefix: str = "to_chatgpt_bundle", publish_work_lifecycle: bool = True) -> Path:
    archive_dir = ensure_dir(OUTPUT_ROOT)
    archive_name = f"{prefix}_{timestamp_text()}_{uuid.uuid4().hex[:8]}.zip"
    archive_path = archive_dir / archive_name
    shutil.move(str(bundle_path), str(archive_path))
    if publish_work_lifecycle:
        register_diagnostic_archive_lifecycle(bundle_path.parent, archive_path)
    return archive_path


def register_diagnostic_archive_lifecycle(workspace: Path, archive_path: Path) -> Path:
    """Authorize work-file cleanup only after the caller's publication succeeds."""
    # AI: A completed diagnostic archive can replace its private work files.
    # The process pin prevents cleaner from removing files still read while
    # the producer assembles its return value. Scientific outputs are excluded.
    if workspace.is_relative_to(OUTPUT_ROOT / "_staging") and is_local_regression_bundle(archive_path):
        from core.artifact_lifecycle import MANIFEST_NAME, publish_lifecycle, relative_path
        from core.compare_csv_storage import clean_path, plain
        try:
            archive_digest = compute_file_sha256(archive_path)
            # Consume the producer's existing inventory; never label arbitrary
            # extra files as disposable merely because they are in staging.
            with zipfile.ZipFile(archive_path) as archive:
                archived_inventory = archive.read(ARTIFACTS_MANIFEST_FILENAME)
            inventory = workspace / ARTIFACTS_MANIFEST_FILENAME
            if (not clean_path(inventory) or not plain(inventory.lstat())
                    or inventory.read_bytes() != archived_inventory):
                raise ValueError("診斷工件清單與已發布封包不同")
            payload = json.loads(archived_inventory)
            if not isinstance(payload, dict):
                raise ValueError("診斷工件清單必須是 object")
            rows = payload["artifacts"]
            if not isinstance(rows, list) or payload.get("artifact_count") != len(rows):
                raise ValueError("診斷工件清單不完整")
            roles = {inventory.relative_to(PROJECT_ROOT): "work"}
            expected = {inventory.relative_to(PROJECT_ROOT): hashlib.sha256(archived_inventory).hexdigest()}
            expected[archive_path.relative_to(PROJECT_ROOT)] = archive_digest
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("診斷逐檔紀錄必須是 object")
                path = workspace / relative_path(row["relative_path"])
                if path == workspace / MANIFEST_NAME:
                    continue  # A previous engineering receipt is not a work file.
                relative = path.relative_to(PROJECT_ROOT)
                if relative in roles:
                    raise ValueError("診斷工件清單有重複路徑")
                roles[relative] = "work"
                expected[relative] = row["sha256"]
            if roles:
                publish_lifecycle(
                    PROJECT_ROOT, workspace=workspace.relative_to(PROJECT_ROOT),
                    producer="local_regression", state="COMPLETED", roles=roles,
                    publication=(archive_path.relative_to(PROJECT_ROOT),),
                    active_pid=os.getpid(), expected_sha256=expected,
                )
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            reason = str(exc).replace(str(PROJECT_ROOT), ".")
            print(f"診斷封包已發布；工作檔清理依據未完成：{type(exc).__name__}: {reason}", file=sys.stderr)
    return archive_path


def publish_root_bundle_copy(bundle_path: Path, *, prefix: str = "to_chatgpt_bundle") -> Path:
    root_dir = PROJECT_ROOT
    latest_name = bundle_path.name if bundle_path.name.startswith(prefix) else f"{prefix}_{timestamp_text()}_{uuid.uuid4().hex[:8]}.zip"
    latest_path = root_dir / latest_name
    for old_path in sorted(root_dir.glob(f"{prefix}*.zip")):
        if old_path.resolve() == bundle_path.resolve():
            continue
        try:
            old_path.unlink()
        except FileNotFoundError:
            continue
    shutil.copy2(bundle_path, latest_path)
    return latest_path
