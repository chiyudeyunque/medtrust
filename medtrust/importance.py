"""Model-agnostic feature importance based on AUROC permutation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_importance_auc(
    model,
    X: pd.DataFrame,
    y: Sequence[float],
    n_repeats: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Mean decrease in AUROC after permuting each feature.

    The function uses scikit-learn's implementation, which respects the full
    preprocessing pipeline.  A positive value means that permuting the feature
    hurts discrimination.
    """
    result = permutation_importance(
        model,
        X,
        np.asarray(y).astype(int),
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=seed,
        n_jobs=1,
    )
    frame = pd.DataFrame(
        {
            "feature": list(X.columns),
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return frame.sort_values("importance_mean", ascending=False).reset_index(drop=True)
