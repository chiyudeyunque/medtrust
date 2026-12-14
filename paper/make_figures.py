"""Build the figures used in the course paper from the saved experiment JSON."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from medtrust import plots  # noqa: E402
from medtrust.metrics import calibration_bins, wilson_interval  # noqa: E402

RESULTS = ROOT / "paper" / "results"
FIG = ROOT / "paper" / "figures"
MODELS = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
}
COLORS = {
    "logistic_regression": "#1f3a5f",
    "random_forest": "#2a9d8f",
    "gradient_boosting": "#e76f51",
}


def load() -> dict:
    return {
        key: json.loads((RESULTS / f"{key}.json").read_text(encoding="utf-8"))
        for key in MODELS
    }


def fig_architecture() -> None:
    plots.plot_architecture(FIG / "fig_architecture.png")


def fig_roc_pr(data: dict) -> None:
    y = np.asarray(data["logistic_regression"]["target"], dtype=int)
    preds = {
        MODELS[key]: np.asarray(data[key]["predictions"]["raw"], dtype=float)
        for key in MODELS
    }
    plots.plot_roc_pr(y, preds, FIG / "fig_roc_pr.png")


def fig_calibration(data: dict) -> None:
    plots._style()
    y = np.asarray(data["logistic_regression"]["target"], dtype=int)
    lr = data["logistic_regression"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6))

    for label, key, color in (
        ("Raw", "raw", "#e76f51"),
        ("Temperature-scaled", "calibrated", "#2a9d8f"),
    ):
        p = np.asarray(lr["predictions"][key], dtype=float)
        bins = calibration_bins(y, p, bins=10, strategy="quantile")
        xs = [b["mean_predicted"] for b in bins]
        ys = [b["observed"] for b in bins]
        lo = np.array([b["ci_low"] for b in bins])
        hi = np.array([b["ci_high"] for b in bins])
        axes[0].plot(xs, ys, marker="o", ms=3.5, lw=1.5, color=color, label=label)
        axes[0].errorbar(
            xs,
            ys,
            yerr=[np.maximum(0, np.array(ys) - lo), np.maximum(0, hi - np.array(ys))],
            fmt="none",
            ecolor=color,
            elinewidth=0.8,
            capsize=2,
            alpha=0.65,
        )
    axes[0].plot([0, 1], [0, 1], ls="--", color="#6c757d", lw=0.9)
    axes[0].set_xlabel("Mean predicted risk")
    axes[0].set_ylabel("Observed event rate")
    axes[0].set_title("(a) Reliability, logistic regression")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].legend(loc="upper left", fontsize=7.5)

    labels = ["Logistic", "Random forest", "Gradient boosting"]
    keys = list(MODELS)
    raw = [lr["overall"]["raw"]["ece"]["value"] for lr in [data[k] for k in keys]]
    cal = [data[k]["overall"]["calibrated"]["ece"]["value"] for k in keys]
    x = np.arange(len(keys))
    width = 0.34
    b1 = axes[1].bar(x - width / 2, raw, width, color="#e76f51", label="Raw")
    b2 = axes[1].bar(x + width / 2, cal, width, color="#2a9d8f", label="Temperature-scaled")
    for bars in (b1, b2):
        for bar in bars:
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("ECE (10 quantile bins)")
    axes[1].set_title("(b) Calibration error before / after scaling")
    axes[1].set_ylim(0, 0.14)
    axes[1].legend(loc="upper left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG / "fig_calibration.png")
    plt.close(fig)


def _pretty_group(attribute: str, group: str) -> tuple[str, str]:
    attr = {"sex": "Sex", "age_group": "Age"}.get(attribute, attribute)
    label = {
        "男性": "Male",
        "女性": "Female",
        "≥60岁": "≥60",
        "＜60岁": "<60",
    }.get(group, group)
    return attr, label


def fig_subgroups(data: dict) -> None:
    plots._style()
    lr = data["logistic_regression"]
    rows = lr["subgroups"]["rows"]
    y_positions = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.7), sharey=True)

    overall_auroc = lr["overall"]["raw"]["auroc"]["value"]
    overall_sens = lr["overall"]["calibrated"]["sensitivity"]["value"]
    color_map = {"Sex": "#1f3a5f", "Age": "#2a9d8f"}
    labels = []

    for y_pos, row in zip(y_positions, rows):
        attr, group = _pretty_group(row["attribute"], row["group"])
        labels.append(f"{attr}: {group} (n={row['n']})")
        color = color_map.get(attr, "#6c757d")

        x = row["auroc"]
        lo = row["auroc_low"]
        hi = row["auroc_high"]
        axes[0].errorbar(
            x,
            y_pos,
            xerr=[[max(0, x - lo)], [max(0, hi - x)]],
            fmt="o",
            color=color,
            ms=5,
            capsize=3,
            elinewidth=1.0,
        )
        axes[0].text(x, y_pos + 0.20, f"{x:.3f}", ha="center", va="bottom", fontsize=7.5)

        sens = row["sensitivity"]
        k = int(round(sens * row["events"]))
        slo, shi = wilson_interval(k, row["events"])
        axes[1].errorbar(
            sens,
            y_pos,
            xerr=[[max(0, sens - slo)], [max(0, shi - sens)]],
            fmt="o",
            color=color,
            ms=5,
            capsize=3,
            elinewidth=1.0,
        )
        axes[1].text(sens, y_pos + 0.20, f"{sens:.3f}", ha="center", va="bottom", fontsize=7.5)

    axes[0].axvline(overall_auroc, ls="--", color="#6c757d", lw=0.8)
    axes[0].set_xlim(0.50, 0.95)
    axes[0].set_xlabel("AUROC (95% bootstrap CI)")
    axes[0].set_title("(a) Discrimination by subgroup")
    axes[0].set_ylim(-0.55, 3.60)

    axes[1].axvline(overall_sens, ls="--", color="#6c757d", lw=0.8)
    axes[1].set_xlim(0.15, 0.75)
    axes[1].set_xlabel("Sensitivity at threshold 0.50 (95% Wilson CI)")
    axes[1].set_title("(b) Sensitivity by subgroup")

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(labels, fontsize=8)
    handles = [
        plt.Line2D([0], [0], marker="o", color=color_map[a], lw=0, ms=5, label=a)
        for a in ("Sex", "Age")
    ]
    handles.append(plt.Line2D([0], [0], ls="--", color="#6c757d", label="Overall"))
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig_subgroups.png")
    plt.close(fig)


def fig_robustness(data: dict) -> None:
    lr = data["logistic_regression"]
    plots.plot_robustness(
        lr["stress"],
        FIG / "fig_robustness.png",
        baseline_auroc=lr["overall"]["raw"]["auroc"]["value"],
        baseline_ece=lr["overall"]["calibrated"]["ece"]["value"],
    )


def fig_importance(data: dict) -> None:
    plots.plot_importance(data["logistic_regression"]["importance"], FIG / "fig_importance.png", top=8)


def fig_dca(data: dict) -> None:
    plots._style()
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for key, name in MODELS.items():
        curve = data[key]["decision_curve"]
        ax.plot(
            [r["threshold"] for r in curve],
            [r["model"] for r in curve],
            lw=1.7,
            color=COLORS[key],
            label=name,
        )
    curve = data["logistic_regression"]["decision_curve"]
    ax.plot(
        [r["threshold"] for r in curve],
        [r["treat_all"] for r in curve],
        ls="--",
        lw=1.1,
        color="#6c757d",
        label="Treat all",
    )
    ax.axhline(0, ls=":", lw=0.9, color="#6c757d", label="Treat none")
    ax.set_xlim(0.05, 0.60)
    ax.set_ylim(-0.12, 0.36)
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Net benefit")
    ax.set_title("Decision curve analysis")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_dca.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    data = load()
    fig_architecture()
    fig_roc_pr(data)
    fig_calibration(data)
    fig_subgroups(data)
    fig_robustness(data)
    fig_importance(data)
    fig_dca(data)
    print(f"Figures written to {FIG}")


if __name__ == "__main__":
    main()
