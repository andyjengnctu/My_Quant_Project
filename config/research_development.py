"""Historical plan bindings; no current model, strategy or execution authorization."""

RESEARCH_DEVELOPMENT_BINDINGS = {
    "MR-0021": {
        "directory": "outputs/research/breakout_quality/experiments/mr0021_update_scope_pre2021_20261205",
        "plan_sha256": "a44743d5820c4f5267bb2e659ae4f0f491aa8414fa28234ce350eb7562f9f3a6",
        "result_sha256": "b6777c03958fbd71be7423824d0625c88c6e1b0e298eea90d833baa911dd0274",
        "capability": "initialized_categorical_training",
        "arms": {
            "A_from_scratch": {"selection_initialization": "random", "final_initialization": "random", "trainable_modules": None},
            "B_full_warm": {"selection_initialization": "base", "final_initialization": "previous_final_or_base", "trainable_modules": None},
            "C_frozen_head": {"selection_initialization": "base", "final_initialization": "previous_final_or_base", "trainable_modules": ["classifier"]},
        },
    },
    "MR-0022": {
        "directory": "outputs/research/breakout_quality/experiments/mr0022_lightgbm_pre2021_20261205",
        "plan_sha256": "b3bcde569df91eae8133f01d0c9441721a52bb4dcab452687566c2c96f36dc28",
        "result_sha256": "c5409fd646a7047da0d9004823663349267a67882efdccce87911ae362187a9f",
        "capability": "binary_tree_training",
        "controls": "MR-0021",
    },
}
