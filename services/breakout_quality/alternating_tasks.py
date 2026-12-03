"""Paired, separate optimizer updates on a shared encoder; no mixed-unit loss sum."""
from __future__ import annotations

import hashlib
import math
import numpy as np

from filters.breakout_quality.joint_supervision import legal_auxiliary_pool, auxiliary_pool_evidence
from filters.breakout_quality.torch_runtime import autocast_context


class AlternatingTaskState:
    def __init__(self, group_table, primary_ids, *, cutoff, composition, seed, stage):
        self.table = group_table
        self.primary_rows = len(primary_ids)
        if not self.primary_rows:
            raise ValueError("joint FIT has zero primary supervision")
        self.pool = legal_auxiliary_pool(group_table, cutoff=cutoff)
        self.source = auxiliary_pool_evidence(group_table, self.pool, cutoff=cutoff)
        self.permutation = np.random.default_rng(int(seed)).permutation(self.pool)
        self.composition = composition
        self.stage = str(stage)

    def begin_epoch(self, epoch):
        self.offset = (int(epoch) - 1) * self.primary_rows
        self.sample_digest = hashlib.sha256()
        self.sampled = []
        self.record = {
            "phase": self.stage, "epoch": int(epoch), "auxiliary_source": dict(self.source),
            "primary_rows": 0, "auxiliary_rows": 0,
            "primary_steps": 0, "auxiliary_steps": 0,
            "primary_loss_sum": 0.0, "auxiliary_loss_sum": 0.0,
            "gradient_norms_after_clip": {task: {part: [] for part in ("trunk", "primary_head", "auxiliary_head")}
                                          for task in ("primary", "auxiliary")},
        }

    def observe(self, torch, model, task, count, loss):
        norms = self.record["gradient_norms_after_clip"][task]
        squares = {part: [] for part in norms}
        for name, parameter in model.named_parameters():
            part = "primary_head" if name.startswith("classifier.") else "auxiliary_head" if name.startswith("output_heads.") else "trunk"
            if parameter.grad is None:
                continue
            if (task == "primary" and part == "auxiliary_head") or (task == "auxiliary" and part == "primary_head"):
                raise RuntimeError("inactive task head received a gradient")
            squares[part].append(parameter.grad.detach().float().square().sum())
        present = [part for part in squares if squares[part]]
        totals = torch.stack([torch.stack(squares[part]).sum() for part in present]).cpu().numpy()
        if not np.isfinite(totals).all():
            raise FloatingPointError("joint task gradient is nonfinite")
        values = dict(zip(present, totals))
        for part in squares:
            norms[part].append(math.sqrt(float(values.get(part, 0.0))))
        self.record[task + "_rows"] += int(count)
        self.record[task + "_steps"] += 1
        self.record[task + "_loss_sum"] += float(loss) * int(count)

    def after_primary(self, torch, model, optimizer, feature_bank, group_context, ids, loss, *, plan, grad_scaler, gradient_clip_norm):
        self.observe(torch, model, "primary", len(ids), loss)
        positions = np.arange(self.offset, self.offset + len(ids), dtype=np.int64) % len(self.permutation)
        auxiliary_ids = self.permutation[positions]
        self.offset += len(ids)
        self.sample_digest.update(auxiliary_ids.astype("<i8", copy=False).tobytes())
        self.sampled.append(auxiliary_ids)
        target = self.table.iloc[auxiliary_ids]["joint_auxiliary_raw_target"].to_numpy(dtype=np.float32)
        if not len(target) or not np.isfinite(target).all():
            raise ValueError("auxiliary batch has zero or nonfinite supervision")
        xb = torch.from_numpy(np.array(feature_bank[auxiliary_ids], dtype=np.float32, copy=True)).to(plan.device)
        cb = torch.from_numpy(np.array(group_context[auxiliary_ids], dtype=np.float32, copy=True)).to(plan.device)
        yb = torch.from_numpy(target.copy()).to(plan.device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(torch, plan):
            output = model.forward_output_head(xb, cb, self.composition.auxiliary_head).float()
            if output.shape != (len(ids), 1):
                raise ValueError("auxiliary head width differs from composition")
            auxiliary_loss = torch.nn.functional.smooth_l1_loss(output[:, 0], yb, beta=1.0, reduction="mean")
        if not bool(torch.isfinite(auxiliary_loss).item()):
            raise FloatingPointError("auxiliary task loss is nonfinite")
        if grad_scaler is None:
            auxiliary_loss.backward()
        else:
            grad_scaler.scale(auxiliary_loss).backward()
            grad_scaler.unscale_(optimizer)
        if gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm, error_if_nonfinite=True)
        self.observe(torch, model, "auxiliary", len(ids), float(auxiliary_loss.detach().cpu()))
        if grad_scaler is None:
            optimizer.step()
        else:
            before = float(grad_scaler.get_scale())
            grad_scaler.step(optimizer)
            grad_scaler.update()
            if float(grad_scaler.get_scale()) < before:
                raise FloatingPointError("auxiliary optimizer update was skipped by scaler")

    def finish_epoch(self):
        row = self.record
        if row["primary_rows"] != self.primary_rows or row["auxiliary_rows"] != self.primary_rows:
            raise RuntimeError("joint task sample denominator differs from primary schedule")
        if row["primary_steps"] != row["auxiliary_steps"] or not row["primary_steps"]:
            raise RuntimeError("joint task optimizer update counts differ")
        row["optimizer_steps"] = row["primary_steps"] + row["auxiliary_steps"]
        row["auxiliary_sampled_ids_sha256"] = self.sample_digest.hexdigest()
        row["auxiliary_unique_rows"] = int(len(np.unique(np.concatenate(self.sampled))))
        for task in ("primary", "auxiliary"):
            row[task + "_mean_loss"] = row.pop(task + "_loss_sum") / row[task + "_rows"]
            for part, values in row["gradient_norms_after_clip"][task].items():
                row["gradient_norms_after_clip"][task][part] = {
                    "mean": float(np.mean(values)), "max": float(np.max(values)),
                    "nonzero_steps": int(np.count_nonzero(values)), "steps": len(values),
                }
            if row["gradient_norms_after_clip"][task]["trunk"]["nonzero_steps"] == 0:
                raise RuntimeError("an entire task epoch supplied no shared-trunk gradient")
        return row


def prepare_alternating_stage(model, group_table, primary_ids, *, recipe, cutoff, seed, stage):
    if recipe.joint_training is not None:
        model._alternating_task_state = AlternatingTaskState(
            group_table, primary_ids, cutoff=cutoff, composition=recipe.joint_training,
            seed=seed, stage=stage,
        )
