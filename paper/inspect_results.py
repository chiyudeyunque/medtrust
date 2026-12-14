"""Print the key numbers used in the paper (development helper)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
r = json.loads((ROOT / "paper" / "results" / "logistic_regression.json").read_text(encoding="utf-8"))

for split in ("raw", "calibrated"):
    print("===", split)
    for k in (
        "auroc",
        "auprc",
        "brier",
        "brier_skill",
        "ece",
        "mce",
        "calibration_slope",
        "calibration_intercept",
        "sensitivity",
        "specificity",
        "ppv",
        "npv",
        "f1",
        "accuracy",
    ):
        e = r["overall"][split][k]
        if isinstance(e, dict):
            print(k, round(e["value"], 4), round(e.get("ci_low", float("nan")), 4), round(e.get("ci_high", float("nan")), 4))
        else:
            print(k, e)

print("=== folds")
for f in r["fold_info"]:
    print(f)

print("=== subgroups")
for x in r["subgroups"]["rows"]:
    print(
        x["attribute"], x["group"], x["n"], x["events"], round(x["auroc"], 4),
        round(x["auroc_low"], 4), round(x["auroc_high"], 4),
        round(x["sensitivity"], 4), round(x["ece"], 4), x["reliable"],
    )
print("gaps", {k: r["subgroups"][k] for k in ("max_auroc_gap", "max_sensitivity_gap", "max_ece_gap", "max_brier_gap")})

print("=== stress")
for x in r["stress"]:
    print(x)

print("=== importance")
for x in r["importance"]:
    print(x["feature"], round(x["importance_mean"], 4), round(x["importance_std"], 4))

print("=== dca at 0.2/0.3/0.4")
for t in (0.2, 0.3, 0.4):
    row = min(r["decision_curve"], key=lambda z: abs(z["threshold"] - t))
    print(row)

print("=== trust")
print(json.dumps(r["trustcard"], indent=2, ensure_ascii=False))
print("=== recs")
for x in r["recommendations"]:
    print("-", x)
