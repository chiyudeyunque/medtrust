import numpy as np
import pandas as pd

from medtrust.fairness import subgroup_table


def test_subgroup_gap_detects_signal_loss():
    rng = np.random.default_rng(21)
    n = 400
    group = np.array(["A"] * 200 + ["B"] * 200)
    y = rng.integers(0, 2, n)
    p = np.where(group == "A", 0.15 + 0.7 * y, 0.5 + rng.normal(0, 0.02, n))
    p = np.clip(p, 0.001, 0.999)
    groups = pd.DataFrame({"site": group})
    result = subgroup_table(
        y,
        p,
        groups,
        min_group_size=50,
        min_events=20,
        n_boot=50,
        seed=3,
    )
    assert len(result["rows"]) == 2
    assert result["max_auroc_gap"] > 0.2
    assert all(row["reliable"] for row in result["rows"])


def test_small_groups_are_flagged_and_excluded_from_gap():
    y = [0, 1] * 10 + [0, 0, 1]
    p = [0.1, 0.9] * 10 + [0.2, 0.3, 0.4]
    groups = pd.DataFrame({"sex": ["A"] * 20 + ["B"] * 3})
    result = subgroup_table(y, p, groups, min_group_size=10, min_events=5)
    assert len(result["rows"]) == 2
    assert result["rows"][1]["reliable"] is False
    assert np.isnan(result["max_auroc_gap"])
