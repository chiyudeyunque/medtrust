"""End-to-end audit pipeline.

The pipeline deliberately separates three roles that are often conflated:

* training data  -> fit the model;
* calibration data -> fit the post-hoc calibrator;
* test data -> estimate performance.

For cross-validation, the calibration set is carved out of each training fold,
so no test observation is ever used to fit either the model or the calibrator.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ._version import __version__
from .calibration import TemperatureScaler
from .config import AuditConfig
from .fairness import group_counts, subgroup_table
from .importance import permutation_importance_auc
from .metrics import (
    calibration_bins,
    decision_curve,
    metric_value,
    summary_metrics,
)
from .robustness import perturb_dataframe

MODEL_NAMES = {
    "logistic": "Logistic regression",
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "hist_gradient_boosting": "Histogram gradient boosting",
}


def _fmt(value: float, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def prepare_data(config: AuditConfig) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, dict]:
    """Load a CSV, derive optional columns and validate the schema."""
    path = Path(config.data["path"]).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)

    for name, rule in (config.data.get("derive") or {}).items():
        if not isinstance(rule, dict) or "from" not in rule or "bins" not in rule:
            raise ValueError(f"Invalid derive rule for {name!r}")
        source = rule["from"]
        if source not in df.columns:
            raise ValueError(f"Derive source column not found: {source}")
        df[name] = pd.cut(
            df[source],
            bins=rule["bins"],
            labels=rule.get("labels"),
            right=bool(rule.get("right", False)),
            include_lowest=bool(rule.get("include_lowest", True)),
        )

    target = config.data["target"]
    if target not in df.columns:
        raise ValueError(f"Target column not found: {target}")
    features = [str(c) for c in config.data["features"]]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Feature columns not found: {missing}")

    raw_target = df[target]
    if raw_target.isna().any():
        raise ValueError("Target column contains missing values")
    positive = config.data.get("positive_label")
    if positive is not None:
        y = (raw_target == positive).astype(int)
    else:
        unique = set(pd.unique(raw_target))
        if not unique.issubset({0, 1}):
            raise ValueError(
                "Target must be binary 0/1, or set data.positive_label to the "
                "positive class value"
            )
        y = raw_target.astype(int)

    if y.nunique() < 2:
        raise ValueError("Target contains a single class")

    X = df[features].copy()
    sensitive = [str(c) for c in (config.data.get("sensitive") or [])]
    missing_sensitive = [c for c in sensitive if c not in df.columns]
    if missing_sensitive:
        raise ValueError(f"Sensitive columns not found: {missing_sensitive}")
    groups = df[sensitive].copy() if sensitive else pd.DataFrame(index=df.index)

    numeric_cfg = config.data.get("numeric")
    categorical_cfg = config.data.get("categorical")
    if numeric_cfg is None and categorical_cfg is None:
        numeric = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
        categorical = [c for c in features if c not in numeric]
    elif numeric_cfg is None:
        categorical = [str(c) for c in categorical_cfg]
        numeric = [c for c in features if c not in categorical]
    elif categorical_cfg is None:
        numeric = [str(c) for c in numeric_cfg]
        categorical = [c for c in features if c not in numeric]
    else:
        numeric = [str(c) for c in numeric_cfg]
        categorical = [str(c) for c in categorical_cfg]

    if set(numeric) & set(categorical):
        raise ValueError("A feature cannot be both numeric and categorical")
    unknown = (set(numeric) | set(categorical)) - set(features)
    if unknown:
        raise ValueError(f"Type lists contain columns not in features: {sorted(unknown)}")
    uncovered = set(features) - (set(numeric) | set(categorical))
    if uncovered:
        raise ValueError(f"Features without a declared type: {sorted(uncovered)}")

    meta = {
        "numeric": numeric,
        "categorical": categorical,
        "sensitive": sensitive,
        "positive_label": positive,
    }
    return df, X, y, groups, meta


def build_model(
    name: str,
    numeric: list[str],
    categorical: list[str],
    params: dict | None = None,
    seed: int = 42,
) -> Pipeline:
    """Build a preprocessing + classifier pipeline."""
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical,
            )
        )
    if not transformers:
        raise ValueError("At least one numeric or categorical feature is required")

    preprocess = ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    p = dict(params or {})
    p.setdefault("random_state", seed)
    if name in {"logistic", "logistic_regression"}:
        p.setdefault("max_iter", 3000)
        p.setdefault("solver", "lbfgs")
        clf = LogisticRegression(**p)
    elif name == "random_forest":
        p.setdefault("n_estimators", 500)
        p.setdefault("max_depth", 4)
        p.setdefault("min_samples_leaf", 8)
        p.setdefault("max_features", "sqrt")
        p.setdefault("n_jobs", 1)
        clf = RandomForestClassifier(**p)
    elif name == "gradient_boosting":
        p.setdefault("n_estimators", 250)
        p.setdefault("learning_rate", 0.05)
        p.setdefault("max_depth", 2)
        p.setdefault("subsample", 0.9)
        clf = GradientBoostingClassifier(**p)
    elif name == "hist_gradient_boosting":
        p.setdefault("max_iter", 250)
        p.setdefault("learning_rate", 0.05)
        p.setdefault("max_leaf_nodes", 15)
        p.setdefault("l2_regularization", 1.0)
        clf = HistGradientBoostingClassifier(**p)
    else:
        raise ValueError(f"Unknown model: {name}")

    return Pipeline([("preprocess", preprocess), ("classifier", clf)])


def _build_scenarios(stress: dict) -> list[dict]:
    scenarios: list[dict] = []
    zh = {
        "missing": "缺失",
        "gaussian": "高斯噪声",
        "uniform": "均匀噪声",
        "scale": "尺度漂移",
    }
    for kind in ("missing", "gaussian", "uniform", "scale"):
        for severity in stress.get(kind, []) or []:
            severity = float(severity)
            if severity <= 0:
                continue
            pct = int(round(severity * 100)) if severity <= 1 else int(round(severity))
            scenarios.append(
                {
                    "id": f"{kind}_{severity:g}",
                    "kind": kind,
                    "severity": severity,
                    "label": f"{zh[kind]} {pct}%",
                }
            )
    return scenarios


def _trust_dimension(
    key: str,
    label: str,
    metric_label: str,
    value: float,
    grade: str,
    message: str,
) -> dict:
    status = {"A": "良好", "B": "可接受", "C": "需关注", "D": "不可接受", "NA": "证据不足"}[grade]
    return {
        "key": key,
        "label": label,
        "metric_label": metric_label,
        "metric_value": float(value) if value is not None else float("nan"),
        "grade": grade,
        "status": status,
        "message": message,
    }


def _grade_auroc(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value >= 0.80:
        return "A"
    if value >= 0.70:
        return "B"
    if value >= 0.60:
        return "C"
    return "D"


def _grade_ece(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value <= 0.05:
        return "A"
    if value <= 0.10:
        return "B"
    if value <= 0.15:
        return "C"
    return "D"


def _grade_gap(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value <= 0.05:
        return "A"
    if value <= 0.10:
        return "B"
    if value <= 0.15:
        return "C"
    return "D"


def _grade_drop(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value <= 0.03:
        return "A"
    if value <= 0.06:
        return "B"
    if value <= 0.10:
        return "C"
    return "D"


def _utility_count(dca: list[dict]) -> int:
    count = 0
    for target in (0.2, 0.3, 0.4):
        if not dca:
            continue
        row = min(dca, key=lambda r: abs(r["threshold"] - target))
        if row["model"] > max(row["treat_all"], 0.0):
            count += 1
    return count


def build_trustcard(
    overall_raw: dict,
    overall_cal: dict,
    subgroups: dict,
    stress: list[dict],
    dca: list[dict],
) -> dict:
    auroc_v = metric_value(overall_cal["auroc"])
    ece_raw = metric_value(overall_raw["ece"])
    ece_cal = metric_value(overall_cal["ece"])
    gap_auroc = subgroups.get("max_auroc_gap", float("nan"))
    gap_sensitivity = subgroups.get("max_sensitivity_gap", float("nan"))
    gap_values = [g for g in (gap_auroc, gap_sensitivity) if np.isfinite(g)]
    gap = max(gap_values) if gap_values else float("nan")

    drops = [max(0.0, -float(r["delta_auroc"])) for r in stress if np.isfinite(r.get("delta_auroc", float("nan")))]
    max_drop = max(drops) if drops else float("nan")
    utility = _utility_count(dca)

    dims = [
        _trust_dimension(
            "discrimination",
            "判别能力",
            "AUROC",
            auroc_v,
            _grade_auroc(auroc_v),
            f"AUROC 为 {_fmt(auroc_v)}。该指标只反映排序能力，不能单独支持临床部署。",
        ),
        _trust_dimension(
            "calibration",
            "概率校准",
            "ECE",
            ece_cal,
            _grade_ece(ece_cal),
            f"ECE 由 {_fmt(ece_raw)} 降至 {_fmt(ece_cal)}。校准改善并不等同于外部有效性。",
        ),
        _trust_dimension(
            "equity",
            "子群公平",
            "最大子群差距",
            gap,
            _grade_gap(gap),
            f"最大 AUROC 差 {_fmt(gap_auroc)}，最大灵敏度差 {_fmt(gap_sensitivity)}；"
            "阈值层面的差距可能远大于排序指标，且小样本组的估计仍不稳定。",
        ),
        _trust_dimension(
            "robustness",
            "鲁棒性",
            "最大 AUROC 下降",
            max_drop,
            _grade_drop(max_drop),
            f"压力测试中的最大 AUROC 下降为 {_fmt(max_drop)}。",
        ),
        _trust_dimension(
            "utility",
            "临床效用",
            "净获益优于默认策略的阈值数",
            float(utility),
            "A" if utility == 3 else "B" if utility == 2 else "C" if utility == 1 else "D",
            f"在 0.2、0.3、0.4 三个阈值中，有 {utility}/3 个阈值同时优于全部干预和不干预。",
        ),
    ]

    grades = [d["grade"] for d in dims]
    if "D" in grades:
        overall = "暂不建议部署"
    elif "NA" in grades:
        overall = "证据不足，暂不建议部署"
    elif "C" in grades:
        overall = "有条件探索，需针对薄弱维度改进"
    else:
        overall = "具备初步研究价值，仍需外部验证"

    return {
        "dimensions": dims,
        "overall": overall,
        "caveat": (
            "TrustCard 的分级阈值是研究团队设定的、可配置的部署门槛，不是监管标准，"
            "也不能替代外部验证、临床效用试验与伦理审查。"
        ),
    }


def build_recommendations(
    overall_raw: dict,
    overall_cal: dict,
    subgroups: dict,
    stress: list[dict],
    trustcard: dict,
) -> list[str]:
    recs: list[str] = []
    auroc_v = metric_value(overall_cal["auroc"])
    ece_raw = metric_value(overall_raw["ece"])
    ece_cal = metric_value(overall_cal["ece"])
    gap_auroc = subgroups.get("max_auroc_gap", float("nan"))
    gap_sensitivity = subgroups.get("max_sensitivity_gap", float("nan"))
    gaps = [g for g in (gap_auroc, gap_sensitivity) if np.isfinite(g)]
    gap = max(gaps) if gaps else float("nan")
    drops = [max(0.0, -float(r["delta_auroc"])) for r in stress if np.isfinite(r.get("delta_auroc", float("nan")))]
    max_drop = max(drops) if drops else float("nan")

    if auroc_v < 0.70:
        recs.append(
            "整体判别力有限，不应单独用于临床决策；应补充变量、扩大样本或明确其辅助定位。"
        )
    if ece_cal > 0.05:
        recs.append(
            "校准误差仍偏高，建议扩大独立校准集，并比较温度缩放、等渗回归与群体特异性校准。"
        )
    if np.isfinite(ece_raw) and np.isfinite(ece_cal) and ece_raw - ece_cal > 0.02:
        recs.append(
            "温度缩放带来了实质性的校准改善，但校准参数来自内部数据，需在外部数据上复核其稳定性。"
        )
    if np.isfinite(gap) and gap > 0.05:
        recs.append(
            f"子群间存在不可忽略的差距（AUROC 差 {_fmt(gap_auroc)}，灵敏度差 {_fmt(gap_sensitivity)}）；"
            "建议检查少数群体样本量、标签质量与变量测量偏差，并报告群体特异性阈值或重加权结果。"
        )
    if np.isfinite(gap_sensitivity) and gap_sensitivity > 0.10:
        recs.append(
            "固定阈值下的子群灵敏度差距超过 10 个百分点；仅优化 AUROC 不足以解决该问题，应重新评估阈值、转诊路径与标签定义。"
        )
    if np.isfinite(max_drop) and max_drop > 0.05:
        recs.append(
            "压力测试显示性能对缺失或测量扰动敏感，建议补充缺失机制分析、稳健训练与适用边界说明。"
        )
    if trustcard["dimensions"][4]["grade"] in {"C", "D"}:
        recs.append(
            "决策曲线未在主要阈值范围内稳定优于默认策略，应重新评估干预路径、获益阈值与目标人群。"
        )
    recs.append(
        "在用于任何真实临床流程前，完成外部时间/地理验证，并按 TRIPOD+AI 与 DECIDE-AI 报告数据、模型、校准与亚组结果。"
    )
    return recs


def _data_profile(
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.DataFrame,
    config: AuditConfig,
    meta: dict,
) -> dict:
    features = []
    for col in X.columns:
        features.append(
            {
                "name": str(col),
                "dtype": str(X[col].dtype),
                "missing": int(X[col].isna().sum()),
                "unique": int(X[col].nunique(dropna=True)),
            }
        )
    return {
        "target": config.data["target"],
        "positive_label": meta.get("positive_label"),
        "n": int(len(df)),
        "events": int(y.sum()),
        "prevalence": float(y.mean()),
        "features": features,
        "numeric": meta["numeric"],
        "categorical": meta["categorical"],
        "sensitive": meta["sensitive"],
        "excluded": list(config.data.get("exclude") or []),
        "notes": config.data.get("notes", ""),
        "missing_total": int(X.isna().sum().sum()),
        "groups": group_counts(groups) if len(groups.columns) else {},
    }


def _flatten_overall(overall: dict, split: str) -> list[dict]:
    rows = []
    for key, entry in overall.items():
        if isinstance(entry, dict) and "value" in entry:
            rows.append(
                {
                    "split": split,
                    "metric": key,
                    "value": metric_value(entry),
                    "ci_low": entry.get("ci_low", float("nan")),
                    "ci_high": entry.get("ci_high", float("nan")),
                }
            )
    return rows


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def run_audit(
    config: AuditConfig | dict,
    output_dir: str | Path | None = None,
    write_report: bool = True,
    verbose: bool = True,
) -> dict:
    """Run the full audit and return a JSON-serialisable result dictionary."""
    if isinstance(config, dict):
        config = AuditConfig.from_dict(config)
    config.validate()

    df, X, y, groups, meta = prepare_data(config)
    n = len(y)
    eval_cfg = config.evaluation
    n_splits = int(eval_cfg.get("n_splits", 5))
    cal_fraction = float(eval_cfg.get("calibration_fraction", 0.2))
    threshold = float(eval_cfg.get("threshold", 0.5))
    bootstrap = int(eval_cfg.get("bootstrap", 1000))
    importance_repeats = int(eval_cfg.get("importance_repeats", 10))
    seed = int(config.seed)

    if n < n_splits * 3:
        raise ValueError("Too few observations for the requested number of folds")

    scenarios = _build_scenarios(config.stress)
    stress_preds_raw = {s["id"]: np.full(n, np.nan) for s in scenarios}
    stress_preds_cal = {s["id"]: np.full(n, np.nan) for s in scenarios}
    oof_raw = np.full(n, np.nan)
    oof_cal = np.full(n, np.nan)
    fold_rows: list[dict] = []
    importance_frames: list[pd.DataFrame] = []

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        train_idx, cal_idx = train_test_split(
            train_idx,
            test_size=cal_fraction,
            stratify=y.iloc[train_idx],
            random_state=seed + fold,
        )
        model = build_model(
            config.model["name"],
            meta["numeric"],
            meta["categorical"],
            params=config.model.get("params"),
            seed=seed + fold,
        )
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        p_cal = model.predict_proba(X.iloc[cal_idx])[:, 1]
        scaler = TemperatureScaler().fit(y.iloc[cal_idx], p_cal)

        p_raw = model.predict_proba(X.iloc[test_idx])[:, 1]
        p_cal_test = scaler.transform(p_raw)
        oof_raw[test_idx] = p_raw
        oof_cal[test_idx] = p_cal_test

        ref_std = X.iloc[train_idx][meta["numeric"]].std(ddof=0)
        for s_idx, scenario in enumerate(scenarios):
            rng = np.random.default_rng(seed + 1000 * (fold + 1) + 17 * s_idx)
            X_stress = perturb_dataframe(
                X.iloc[test_idx],
                meta["numeric"],
                kind=scenario["kind"],
                severity=scenario["severity"],
                rng=rng,
                reference_std=ref_std,
            )
            p_stress = model.predict_proba(X_stress)[:, 1]
            stress_preds_raw[scenario["id"]][test_idx] = p_stress
            stress_preds_cal[scenario["id"]][test_idx] = scaler.transform(p_stress)

        imp = permutation_importance_auc(
            model,
            X.iloc[test_idx],
            y.iloc[test_idx],
            n_repeats=importance_repeats,
            seed=seed + fold,
        )
        imp["fold"] = fold
        importance_frames.append(imp)

        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(len(train_idx)),
                "n_calibration": int(len(cal_idx)),
                "n_test": int(len(test_idx)),
                "temperature": float(scaler.temperature_),
                "auroc_raw": float(
                    summary_metrics(y.iloc[test_idx], p_raw, threshold, n_boot=0)["auroc"]["value"]
                ),
                "auroc_calibrated": float(
                    summary_metrics(y.iloc[test_idx], p_cal_test, threshold, n_boot=0)["auroc"]["value"]
                ),
            }
        )
        if verbose:
            print(
                f"[MedTrust] fold {fold + 1}/{n_splits}: "
                f"T={scaler.temperature_:.2f}, AUROC={fold_rows[-1]['auroc_calibrated']:.3f}",
                flush=True,
            )

    if np.isnan(oof_raw).any() or np.isnan(oof_cal).any():
        raise RuntimeError("Some observations were not scored; check the cross-validation setup")

    overall_raw = summary_metrics(y, oof_raw, threshold=threshold, n_boot=bootstrap, seed=seed)
    overall_cal = summary_metrics(y, oof_cal, threshold=threshold, n_boot=bootstrap, seed=seed)
    # AUROC/AUPRC are rank-invariant within a fold.  Pooling fold-specific
    # temperature transforms can nevertheless change the cross-fold ranking,
    # so the discrimination entries are reported from raw probabilities.
    overall_cal["auroc"] = overall_raw["auroc"]
    overall_cal["auprc"] = overall_raw["auprc"]
    overall_cal["rank_metrics_source"] = "raw"
    cal_curve_raw = calibration_bins(y, oof_raw, bins=10, strategy="quantile")
    cal_curve_cal = calibration_bins(y, oof_cal, bins=10, strategy="quantile")
    dca = decision_curve(y, oof_cal)

    subgroup_cfg = config.data.get("group_labels") or {}
    subgroups = subgroup_table(
        y,
        oof_cal,
        groups,
        threshold=threshold,
        labels=subgroup_cfg,
        min_group_size=int(eval_cfg.get("min_group_size", 20)),
        min_events=int(eval_cfg.get("min_events", 5)),
        n_boot=min(bootstrap, 500),
        seed=seed,
        p_calibration=oof_cal,
    )

    baseline_auroc = metric_value(overall_raw["auroc"])
    baseline_ece = metric_value(overall_cal["ece"])
    stress_results: list[dict] = []
    for scenario in scenarios:
        p_raw = stress_preds_raw[scenario["id"]]
        p_cal = stress_preds_cal[scenario["id"]]
        metrics_raw = summary_metrics(y, p_raw, threshold=threshold, n_boot=0, seed=seed)
        metrics_cal = summary_metrics(y, p_cal, threshold=threshold, n_boot=0, seed=seed)
        stress_results.append(
            {
                **scenario,
                "n": int(n),
                "auroc": metric_value(metrics_raw["auroc"]),
                "auprc": metric_value(metrics_raw["auprc"]),
                "brier": metric_value(metrics_cal["brier"]),
                "ece": metric_value(metrics_cal["ece"]),
                "delta_auroc": metric_value(metrics_raw["auroc"]) - baseline_auroc,
                "delta_ece": metric_value(metrics_cal["ece"]) - baseline_ece,
            }
        )

    importance = pd.concat(importance_frames, ignore_index=True)
    importance = (
        importance.groupby("feature", as_index=False)
        .agg(
            importance_mean=("importance_mean", "mean"),
            importance_std=("importance_mean", "std"),
            n_folds=("importance_mean", "size"),
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    importance["importance_std"] = importance["importance_std"].fillna(0.0)

    data_profile = _data_profile(df, X, y, groups, config, meta)
    trustcard = build_trustcard(overall_raw, overall_cal, subgroups, stress_results, dca)
    recommendations = build_recommendations(overall_raw, overall_cal, subgroups, stress_results, trustcard)

    group_payload = {
        str(col): [None if pd.isna(value) else str(value) for value in groups[col].tolist()]
        for col in groups.columns
    }
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    results = {
        "tool": {"name": "MedTrust", "version": __version__},
        "generated_at": generated_at,
        "config": config.to_dict(),
        "model": {
            "name": config.model["name"],
            "display_name": MODEL_NAMES.get(config.model["name"], config.model["name"]),
            "params": config.model.get("params", {}),
        },
        "data": data_profile,
        "overall": {"raw": overall_raw, "calibrated": overall_cal},
        "calibration_curves": {"raw": cal_curve_raw, "calibrated": cal_curve_cal},
        "decision_curve": dca,
        "subgroups": subgroups,
        "stress": stress_results,
        "importance": importance.to_dict(orient="records"),
        "fold_info": fold_rows,
        "trustcard": trustcard,
        "recommendations": recommendations,
        "predictions": {"raw": oof_raw.tolist(), "calibrated": oof_cal.tolist()},
        "target": y.tolist(),
        "groups": group_payload,
    }

    out_dir = Path(output_dir or config.report.get("output_dir", "reports/audit"))
    if write_report:
        write_outputs(results, out_dir, include_plots=bool(config.report.get("include_plots", True)))
        results["output_dir"] = str(out_dir.resolve())
    return results


def write_outputs(results: dict, out_dir: str | Path, include_plots: bool = True) -> dict:
    """Write JSON/CSV artefacts, figures and the self-contained HTML report."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    from . import plots, report

    y = np.asarray(results["target"], dtype=int)
    preds = {
        "Raw": np.asarray(results["predictions"]["raw"], dtype=float),
        "Temperature-scaled": np.asarray(results["predictions"]["calibrated"], dtype=float),
    }
    model_name = results["model"]["display_name"]
    fig_paths: dict[str, Path] = {}

    if include_plots:
        fig_paths["roc_pr"] = plots.plot_roc_pr(
            y, {model_name: preds["Raw"]}, fig_dir / "roc_pr.png"
        )
        fig_paths["calibration"] = plots.plot_calibration(
            y, preds, fig_dir / "calibration.png"
        )
        fig_paths["subgroups"] = plots.plot_subgroups(
            results["subgroups"]["rows"], fig_dir / "subgroups.png"
        )
        fig_paths["robustness"] = plots.plot_robustness(
            results["stress"],
            fig_dir / "robustness.png",
            baseline_auroc=metric_value(results["overall"]["raw"]["auroc"]),
            baseline_ece=metric_value(results["overall"]["calibrated"]["ece"]),
        )
        fig_paths["importance"] = plots.plot_importance(
            results["importance"], fig_dir / "importance.png"
        )
        fig_paths["dca"] = plots.plot_dca(y, results["decision_curve"], fig_dir / "dca.png")

    json_path = out_dir / "results.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(_jsonable(results), fh, ensure_ascii=False, indent=2, allow_nan=False)

    pd.DataFrame(
        _flatten_overall(results["overall"]["raw"], "raw")
        + _flatten_overall(results["overall"]["calibrated"], "calibrated")
    ).to_csv(out_dir / "overall.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(results["subgroups"]["rows"]).to_csv(
        out_dir / "subgroups.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(results["stress"]).to_csv(
        out_dir / "stress.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(results["importance"]).to_csv(
        out_dir / "importance.csv", index=False, encoding="utf-8-sig"
    )

    html_path = out_dir / "report.html"
    html = report.render_report(results, fig_paths)
    html_path.write_text(html, encoding="utf-8")
    return {"json": json_path, "html": html_path, "figures": fig_paths}
