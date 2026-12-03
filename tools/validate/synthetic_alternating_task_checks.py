"""Generic invariants for independent task maturity and paired shared-trunk updates."""
from types import SimpleNamespace
import copy
import numpy as np
import pandas as pd


def append_alternating_task_checks(check, check_true):
    import torch
    from core.alternating_task_contract import AlternatingTaskComposition
    from core.breakout_quality_runtime import TRAINING_OBJECTIVE_DAILY_NETPNL_POSITIVE_BINARY
    from filters.breakout_quality.joint_supervision import legal_auxiliary_pool, model_information_cutoff
    from filters.breakout_quality.torch_runtime import resolve_torch_execution_plan
    from services.breakout_quality.alternating_tasks import AlternatingTaskState
    from services.breakout_quality.train_continuous_ranker import _train_epoch

    table = pd.DataFrame({
        "ticker": ["a", "b", "a", "b", "c", "c", "a"],
        "date": pd.to_datetime(["2019-01-01"] * 2 + ["2019-01-02"] * 4 + ["2021-01-01"]),
        "joint_auxiliary_raw_target": [.1, -.3, .2, .8, 1.2, np.nan, 99.],
        "joint_auxiliary_maturity": pd.to_datetime(["2019-03-01"] * 5 + ["2021-01-01"] * 2),
    })
    pool = legal_auxiliary_pool(table, cutoff="2020-01-01")
    check("paired_tasks_independent_auxiliary_maturity_pool", set(pool), set(range(5)))
    poisoned = table.copy()
    poisoned.loc[6, "joint_auxiliary_raw_target"] = -98765.
    check_true("paired_tasks_oos_target_mutation_cannot_change_pool", np.array_equal(pool, legal_auxiliary_pool(poisoned, cutoff="2020-01-01")))
    try:
        legal_auxiliary_pool(table, cutoff="2018-01-01")
        zero_rejected = False
    except ValueError:
        zero_rejected = True
    check_true("paired_tasks_zero_auxiliary_supervision_fails_closed", zero_rejected)

    class ToySharedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.trunk = torch.nn.Linear(3, 4)
            self.classifier = torch.nn.Linear(4, 2)
            self.output_heads = torch.nn.ModuleDict({"auxiliary": torch.nn.Linear(4, 1)})
        def encode(self, x):
            return torch.tanh(self.trunk(x.mean(dim=1)))
        def forward(self, x, context):
            return self.classifier(self.encode(x))
        def forward_output_head(self, x, context, head):
            return self.output_heads[head](self.encode(x))

    plan = resolve_torch_execution_plan(torch, requested_device="cpu", mixed_precision=False,
                                        mixed_precision_dtype="auto", deterministic_algorithms=True, allow_tf32=False)
    torch.manual_seed(42)
    model = ToySharedModel()
    initial = copy.deepcopy(model.state_dict())
    features = np.random.default_rng(42).normal(size=(7, 6, 3)).astype(np.float32)
    context = np.empty((7, 0), np.float32)
    labels = np.array([0, 1, 1, 0, np.nan, np.nan, np.nan], np.float32)
    composition = AlternatingTaskComposition("daily_terminal_mae_gated_t40_v1")
    check("joint_cutoff_includes_newer_auxiliary_maturity",
          model_information_cutoff(table, primary_cutoff="2019-02-01", exclusive_cutoff="2020-01-01", composition=composition),
          pd.Timestamp("2019-03-01"))
    check("single_task_cutoff_keeps_original_teacher_semantics",
          model_information_cutoff(table, primary_cutoff="2019-02-01", exclusive_cutoff="2020-01-01", composition=None),
          pd.Timestamp("2019-02-01"))
    records = []
    for source in (table, poisoned):
        model.load_state_dict(initial)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        state = AlternatingTaskState(source, np.arange(4), cutoff="2020-01-01", composition=composition, seed=42, stage="synthetic")
        state.begin_epoch(1)
        calls = []
        step = optimizer.step
        def observed_step(*args, **kwargs):
            calls.append(1)
            return step(*args, **kwargs)
        optimizer.step = observed_step
        _train_epoch(torch, model, optimizer, features, context, np.arange(4), labels, table.date,
                     training_objective=TRAINING_OBJECTIVE_DAILY_NETPNL_POSITIVE_BINARY,
                     batch_size=2, seed=43, gradient_clip_norm=1., plan=plan, grad_scaler=None,
                     alternating_task_state=state)
        row = state.finish_epoch()
        check("paired_tasks_actual_optimizer_steps_match_accounting", len(calls), row["optimizer_steps"])
        check("paired_tasks_primary_and_auxiliary_rows_equal", row["primary_rows"], row["auxiliary_rows"])
        check("paired_tasks_inactive_primary_head_has_no_auxiliary_gradient", row["gradient_norms_after_clip"]["auxiliary"]["primary_head"]["nonzero_steps"], 0)
        check_true("paired_tasks_both_tasks_update_shared_trunk", all(row["gradient_norms_after_clip"][t]["trunk"]["nonzero_steps"] > 0 for t in ("primary", "auxiliary")))
        check_true("paired_tasks_both_heads_receive_own_supervision", row["gradient_norms_after_clip"]["primary"]["primary_head"]["nonzero_steps"] > 0 and row["gradient_norms_after_clip"]["auxiliary"]["auxiliary_head"]["nonzero_steps"] > 0)
        records.append((row, copy.deepcopy(model.state_dict())))
    check_true("paired_tasks_oos_mutation_preserves_losses_gradients_and_parameters", records[0][0] == records[1][0] and all(torch.equal(records[0][1][k], records[1][1][k]) for k in records[0][1]))
