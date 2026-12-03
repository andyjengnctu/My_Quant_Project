"""Declarative, fixed paired-update composition for heterogeneous supervision."""
from dataclasses import dataclass


@dataclass(frozen=True)
class AlternatingTaskComposition:
    auxiliary_target_id: str
    auxiliary_head: str = "auxiliary"

    def __post_init__(self):
        if not self.auxiliary_target_id or self.auxiliary_head != "auxiliary":
            raise ValueError("paired tasks require a target and the declared auxiliary head")

    def as_dict(self):
        return {
            "schedule": "primary_then_auxiliary_equal_batch_paired_updates_v1",
            "auxiliary_target_id": self.auxiliary_target_id,
            "auxiliary_head": self.auxiliary_head,
            "auxiliary_head_width": 1,
            "auxiliary_loss": "smooth_l1_raw_r_beta_1_mean",
            "auxiliary_sampling": "seeded_legal_pool_permutation_cyclic_across_epochs",
            "primary_sampling": "unchanged_primary_policy_batches",
            "optimizer": "one_shared_adam_separate_task_updates_no_loss_sum",
            "epoch_selection": "unchanged_primary_validation_only",
            "zero_supervision": "fail_closed_no_fallback",
        }
