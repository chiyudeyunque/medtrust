"""Matplotlib figures used by the HTML report and the paper."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .metrics import calibration_bins, expected_calibration_error

NAVY = "#1f3a5f"
TEAL = "#2a9d8f"
AMBER = "#e9c46a"
CORAL = "#e76f51"
GRAY = "#6c757d"
LIGHT = "#eef2f7"


def _style() -> None:
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk_candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "WenQuanYi Zen Hei",
    ]
    chosen = next((name for name in cjk_candidates if name in available), None)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ([chosen] if chosen else []) + ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "savefig.bbox": "tight",
        }
    )


def _empty(ax, message: str = "No data") -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center", color=GRAY, transform=ax.transAxes)
    ax.set_axis_off()


def plot_roc_pr(
    y: Sequence[float],
    predictions: Mapping[str, Sequence[float]],
    path: str | Path,
    title: str | None = None,
) -> Path:
    _style()
    y = np.asarray(y).astype(int)
    path = Path(path)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    colors = [NAVY, TEAL, CORAL, AMBER]

    for idx, (name, p) in enumerate(predictions.items()):
        p = np.asarray(p, dtype=float)
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        color = colors[idx % len(colors)]
        axes[0].plot(fpr, tpr, color=color, lw=1.8, label=f"{name} (AUROC={roc_auc_score(y, p):.3f})")
        axes[1].step(rec, prec, where="post", color=color, lw=1.8, label=f"{name} (AP={average_precision_score(y, p):.3f})")

    axes[0].plot([0, 1], [0, 1], ls="--", color=GRAY, lw=0.9, label="Chance")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("(a) ROC curve")
    axes[0].set_xlim(-0.02, 1.02)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(loc="lower right", fontsize=7)

    prev = float(np.mean(y))
    axes[1].axhline(prev, ls="--", color=GRAY, lw=0.9, label=f"Prevalence ({prev:.2f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("(b) Precision-recall curve")
    axes[1].set_xlim(-0.02, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="upper right", fontsize=7)

    if title:
        fig.suptitle(title, fontsize=11, color=NAVY)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_calibration(
    y: Sequence[float],
    predictions: Mapping[str, Sequence[float]],
    path: str | Path,
) -> Path:
    _style()
    y = np.asarray(y).astype(int)
    path = Path(path)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))

    colors = {"Raw": CORAL, "Temperature-scaled": TEAL}
    for name, p in predictions.items():
        p = np.asarray(p, dtype=float)
        bins = calibration_bins(y, p, bins=10, strategy="quantile")
        xs = [b["mean_predicted"] for b in bins]
        ys = [b["observed"] for b in bins]
        lo = [b["ci_low"] for b in bins]
        hi = [b["ci_high"] for b in bins]
        color = colors.get(name, NAVY)
        axes[0].plot(xs, ys, marker="o", ms=3.5, lw=1.6, color=color, label=name)
        axes[0].errorbar(
            xs,
            ys,
            yerr=[np.maximum(0, np.array(ys) - np.array(lo)), np.maximum(0, np.array(hi) - np.array(ys))],
            fmt="none",
            ecolor=color,
            elinewidth=0.8,
            capsize=2,
            alpha=0.7,
        )
    axes[0].plot([0, 1], [0, 1], ls="--", color=GRAY, lw=0.9)
    axes[0].set_xlabel("Mean predicted risk")
    axes[0].set_ylabel("Observed event rate")
    axes[0].set_title("(a) Reliability diagram")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="upper left", fontsize=7)

    names = list(predictions.keys())
    eces = [expected_calibration_error(y, predictions[n]) for n in names]
    bars = axes[1].bar(
        range(len(names)),
        eces,
        color=[colors.get(n, NAVY) for n in names],
        width=0.55,
    )
    for bar, value in zip(bars, eces):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.004,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_xticks(range(len(names)))
    axes[1].set_xticklabels(names)
    axes[1].set_ylabel("ECE (10 quantile bins)")
    axes[1].set_title("(b) Expected calibration error")
    axes[1].set_ylim(0, max(0.12, max(eces) * 1.3 if eces else 0.12))

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_subgroups(rows: Sequence[dict], path: str | Path) -> Path:
    _style()
    path = Path(path)
    rows = [r for r in rows if np.isfinite(r.get("auroc", float("nan")))]
    if not rows:
        fig, ax = plt.subplots(figsize=(6.2, 2.4))
        _empty(ax, "No subgroup estimates")
        fig.savefig(path)
        plt.close(fig)
        return path

    attributes = []
    for r in rows:
        if r["attribute"] not in attributes:
            attributes.append(r["attribute"])
    palette = [NAVY, TEAL, CORAL, AMBER, GRAY]
    color_map = {a: palette[i % len(palette)] for i, a in enumerate(attributes)}

    fig_height = max(2.6, 0.42 * len(rows) + 1.1)
    fig, ax = plt.subplots(figsize=(6.8, fig_height))
    ys = np.arange(len(rows))[::-1]
    for y_pos, r in zip(ys, rows):
        color = color_map[r["attribute"]]
        x = r["auroc"]
        lo = r.get("auroc_low", np.nan)
        hi = r.get("auroc_high", np.nan)
        if np.isfinite(lo) and np.isfinite(hi):
            ax.errorbar(
                x,
                y_pos,
                xerr=[[max(0, x - lo)], [max(0, hi - x)]],
                fmt="o",
                color=color,
                ms=5,
                capsize=3,
                elinewidth=1.0,
                alpha=1.0 if r.get("reliable", True) else 0.45,
            )
        else:
            ax.plot(x, y_pos, "o", color=color, ms=5, alpha=0.45)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"{r['attribute']}: {r['group']} (n={r['n']})" for r in rows],
        fontsize=8,
    )
    ax.axvline(0.5, ls="--", color=GRAY, lw=0.8)
    ax.set_xlim(0.35, 1.0)
    ax.set_xlabel("AUROC (95% bootstrap CI)")
    ax.set_title("Subgroup discrimination")
    handles = [
        plt.Line2D([0], [0], marker="o", color=color_map[a], lw=0, ms=5, label=a)
        for a in attributes
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_robustness(
    stress: Sequence[dict],
    path: str | Path,
    baseline_auroc: float | None = None,
    baseline_ece: float | None = None,
) -> Path:
    _style()
    path = Path(path)
    rows = [r for r in stress if np.isfinite(r.get("severity", float("nan")))]
    if not rows:
        fig, ax = plt.subplots(figsize=(6.2, 2.4))
        _empty(ax, "No stress-test results")
        fig.savefig(path)
        plt.close(fig)
        return path

    kinds = []
    for r in rows:
        if r["kind"] not in kinds:
            kinds.append(r["kind"])
    palette = {"missing": CORAL, "gaussian": NAVY, "uniform": TEAL, "scale": AMBER}
    labels = {"missing": "Missingness", "gaussian": "Gaussian noise", "uniform": "Uniform noise", "scale": "Scale shift"}

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for kind in kinds:
        subset = sorted([r for r in rows if r["kind"] == kind], key=lambda r: r["severity"])
        xs = [100 * r["severity"] for r in subset]
        color = palette.get(kind, GRAY)
        axes[0].plot(xs, [r["auroc"] for r in subset], marker="o", ms=3.5, lw=1.5, color=color, label=labels.get(kind, kind))
        axes[1].plot(xs, [r["ece"] for r in subset], marker="o", ms=3.5, lw=1.5, color=color, label=labels.get(kind, kind))
    if baseline_auroc is not None and np.isfinite(baseline_auroc):
        axes[0].axhline(baseline_auroc, ls="--", color=GRAY, lw=0.8, label="Clean baseline")
    if baseline_ece is not None and np.isfinite(baseline_ece):
        axes[1].axhline(baseline_ece, ls="--", color=GRAY, lw=0.8, label="Clean baseline")
    axes[0].set_xlabel("Perturbation severity (%)")
    axes[0].set_ylabel("AUROC")
    axes[0].set_title("(a) Discrimination under stress")
    axes[0].legend(fontsize=7)
    axes[1].set_xlabel("Perturbation severity (%)")
    axes[1].set_ylabel("ECE")
    axes[1].set_title("(b) Calibration under stress")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_importance(importance: Sequence[dict], path: str | Path, top: int = 8) -> Path:
    _style()
    path = Path(path)
    rows = [r for r in importance if np.isfinite(r.get("importance_mean", float("nan")))]
    rows = rows[:top]
    if not rows:
        fig, ax = plt.subplots(figsize=(6.2, 2.4))
        _empty(ax, "No importance estimates")
        fig.savefig(path)
        plt.close(fig)
        return path

    rows = list(reversed(rows))
    fig, ax = plt.subplots(figsize=(6.8, max(2.6, 0.35 * len(rows) + 1.0)))
    ys = np.arange(len(rows))
    values = [r["importance_mean"] for r in rows]
    errors = [r.get("importance_std", 0) or 0 for r in rows]
    ax.barh(ys, values, xerr=errors, color=TEAL, alpha=0.9, height=0.6, capsize=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["feature"] for r in rows], fontsize=8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_xlabel("Mean decrease in AUROC after permutation")
    ax.set_title("Permutation importance")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_dca(y: Sequence[float], dca: Sequence[dict], path: str | Path) -> Path:
    _style()
    path = Path(path)
    if not dca:
        fig, ax = plt.subplots(figsize=(6.2, 2.4))
        _empty(ax, "No decision curve")
        fig.savefig(path)
        plt.close(fig)
        return path
    thresholds = [r["threshold"] for r in dca]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(thresholds, [r["model"] for r in dca], color=TEAL, lw=1.8, label="Model")
    ax.plot(thresholds, [r["treat_all"] for r in dca], color=CORAL, lw=1.2, ls="--", label="Treat all")
    ax.axhline(0, color=GRAY, lw=0.8, ls=":", label="Treat none")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve analysis")
    ax.set_xlim(0, max(thresholds))
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def _box(ax, x, y, w, h, text, facecolor, edgecolor, fontsize=8, bold=False):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=0.9,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=NAVY,
        fontweight="bold" if bold else "normal",
        linespacing=1.3,
    )


def plot_architecture(path: str | Path) -> Path:
    """Draw the five-layer MedTrust architecture."""
    _style()
    path = Path(path)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.set_axis_off()

    # Column headers
    ax.text(1.55, 5.15, "DATA & MODEL", ha="center", va="center", fontsize=8, color=GRAY, fontweight="bold")
    ax.text(5.0, 5.15, "AUDIT ENGINE", ha="center", va="center", fontsize=8, color=GRAY, fontweight="bold")
    ax.text(8.45, 5.15, "REPORT", ha="center", va="center", fontsize=8, color=GRAY, fontweight="bold")

    # Left column
    _box(ax, 0.25, 3.95, 2.6, 0.72, "CSV + Data Card\nschema · missingness", "#e8f1f8", NAVY, 7.4)
    _box(ax, 0.25, 2.85, 2.6, 0.72, "Preprocessing\nimpute · encode · scale", "#e8f1f8", NAVY, 7.4)
    _box(ax, 0.25, 1.75, 2.6, 0.72, "Any probabilistic model\npredict_proba(X)", "#e8f1f8", NAVY, 7.4)
    _box(ax, 0.25, 0.85, 2.6, 0.55, "Train / calibration / test\nno test leakage", "#f7f9fc", GRAY, 7.0)

    # Arrows left to middle
    for y in (4.31, 3.21, 2.11):
        ax.add_patch(FancyArrowPatch((2.9, y), (3.35, y), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=GRAY))

    # Middle audit engine
    engine = [
        ("Discrimination\nAUROC · AUPRC · threshold metrics", NAVY),
        ("Calibration\nBrier · ECE · slope · temperature scaling", TEAL),
        ("Equity\nsubgroup AUROC / ECE gaps", CORAL),
        ("Robustness\nmissingness · noise · shift", AMBER),
        ("Clinical utility\ndecision curve analysis", "#6a8caf"),
    ]
    y0 = 4.22
    for i, (label, color) in enumerate(engine):
        yy = y0 - i * 0.78
        _box(ax, 3.35, yy, 3.3, 0.58, label, "#ffffff", color, 7.2)
    _box(ax, 3.35, 0.62, 3.3, 0.45, "Bootstrap CI · seeds · config", LIGHT, GRAY, 6.9)

    # Arrow middle to report
    for y in (4.51, 3.73, 2.95, 2.17, 1.39):
        ax.add_patch(FancyArrowPatch((6.7, y), (7.1, y), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=GRAY))

    # Right column
    _box(ax, 7.1, 3.85, 2.65, 0.95, "Clinical Trust Card\nfive dimensions\nno single score", "#e6f4f1", TEAL, 7.4, bold=True)
    _box(ax, 7.1, 2.65, 2.65, 0.75, "Self-contained report\nHTML · JSON · CSV · figures", "#e6f4f1", TEAL, 7.2)
    _box(ax, 7.1, 1.55, 2.65, 0.75, "Actionable next steps\ncalibration · equity · robustness", "#e6f4f1", TEAL, 6.8)
    _box(ax, 7.1, 0.65, 2.65, 0.55, "Paper-ready tables\nand figures", "#f7f9fc", GRAY, 7.0)

    # Bottom bar
    _box(ax, 0.25, 0.08, 9.5, 0.38, "CLI  ·  Python API  ·  YAML configuration  ·  reproducible by design", "#f2f5f9", GRAY, 7.4, bold=True)

    fig.savefig(path)
    plt.close(fig)
    return path
