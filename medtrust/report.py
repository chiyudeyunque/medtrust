"""Self-contained HTML report generation."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from .metrics import metric_value

ATTR_LABELS = {
    "sex": "性别",
    "gender": "性别",
    "age_group": "年龄组",
    "race": "种族",
    "ethnicity": "族裔",
    "insurance": "保险",
    "site": "中心",
    "hospital": "医院",
}


def _h(value) -> str:
    return html.escape(str(value), quote=True)


def _fmt_entry(entry, digits: int = 3, ci: bool = True) -> str:
    if not isinstance(entry, dict):
        value = float(entry)
        return "—" if not np.isfinite(value) else f"{value:.{digits}f}"
    value = entry.get("value", float("nan"))
    if value is None or not np.isfinite(float(value)):
        return "—"
    text = f"{float(value):.{digits}f}"
    lo = entry.get("ci_low", float("nan"))
    hi = entry.get("ci_high", float("nan"))
    if ci and np.isfinite(lo) and np.isfinite(hi):
        text += f" <span class='small'>({float(lo):.{digits}f}–{float(hi):.{digits}f})</span>"
    return text


def _fmt_delta(value: float, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:+.{digits}f}"


def _num(value: float, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _img(path: Path | None, alt: str) -> str:
    if not path or not Path(path).exists():
        return '<div class="small" style="padding:28px 10px;text-align:center">图未生成</div>'
    b64 = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" alt="{_h(alt)}">'


def _trust_cards(results: dict) -> str:
    cards = []
    for dim in results["trustcard"]["dimensions"]:
        grade = str(dim["grade"])
        value = dim["metric_value"]
        if dim["key"] == "utility":
            metric = f"{int(round(value))}/3" if np.isfinite(value) else "—"
        else:
            metric = "—" if not np.isfinite(value) else f"{value:.3f}"
        cards.append(
            f"""
            <div class="trust-card grade-{_h(grade)}">
              <div class="trust-head"><span>{_h(dim['label'])}</span><span class="badge">{_h(grade)}</span></div>
              <div class="trust-metric">{_h(dim['metric_label'])}<b>{_h(metric)}</b></div>
              <p>{_h(dim['message'])}</p>
              <div class="status">{_h(dim['status'])}</div>
            </div>
            """
        )
    return "\n".join(cards)


def _metrics_rows(results: dict) -> str:
    raw = results["overall"]["raw"]
    cal = results["overall"]["calibrated"]
    specs = [
        ("AUROC", "auroc", "↑", True),
        ("AUPRC", "auprc", "↑", True),
        ("Brier score", "brier", "↓", True),
        ("ECE（10 分位箱）", "ece", "↓", True),
        ("校准斜率", "calibration_slope", "→ 1", False),
        ("校准截距", "calibration_intercept", "→ 0", False),
        ("灵敏度", "sensitivity", "↑", False),
        ("特异度", "specificity", "↑", False),
        ("阳性预测值", "ppv", "↑", False),
        ("阴性预测值", "npv", "↑", False),
    ]
    rows = []
    for label, key, direction, ci in specs:
        rows.append(
            f"<tr><td>{_h(label)}</td><td>{_fmt_entry(raw.get(key), ci=ci)}</td>"
            f"<td>{_fmt_entry(cal.get(key), ci=ci)}</td><td>{_h(direction)}</td></tr>"
        )
    return "\n".join(rows)


def _subgroup_rows(results: dict) -> str:
    rows = []
    for r in results["subgroups"]["rows"]:
        attr = ATTR_LABELS.get(r["attribute"], r["attribute"])
        flag = "" if r.get("reliable") else " *"
        auroc = f"{r['auroc']:.3f}"
        if np.isfinite(r.get("auroc_low", float("nan"))) and np.isfinite(r.get("auroc_high", float("nan"))):
            auroc += f" ({r['auroc_low']:.3f}–{r['auroc_high']:.3f})"
        cls = "" if r.get("reliable") else ' class="small"'
        rows.append(
            f"<tr{cls}><td>{_h(attr)} / {_h(r['group'])}{flag}</td><td>{r['n']}</td><td>{r['events']}</td>"
            f"<td>{auroc}</td><td>{_num(r['sensitivity'])}</td><td>{_num(r['ece'])}</td></tr>"
        )
    return "\n".join(rows) if rows else '<tr><td colspan="6">未配置敏感属性</td></tr>'


def _stress_rows(results: dict) -> str:
    rows = []
    for r in results["stress"]:
        rows.append(
            f"<tr><td>{_h(r['label'])}</td><td>{r['auroc']:.3f}</td><td>{_fmt_delta(r['delta_auroc'])}</td>"
            f"<td>{r['ece']:.3f}</td><td>{_fmt_delta(r['delta_ece'])}</td></tr>"
        )
    return "\n".join(rows) if rows else '<tr><td colspan="5">未配置压力测试</td></tr>'


def _kv_rows(items: list[tuple[str, str]]) -> str:
    return "\n".join(f"<tr><th>{_h(k)}</th><td>{v}</td></tr>" for k, v in items)


def _data_rows(results: dict) -> str:
    data = results["data"]
    cfg = results["config"]
    groups = data.get("groups", {})
    group_text = "；".join(
        f"{ATTR_LABELS.get(k, k)} " + "、".join(f"{kk}={vv}" for kk, vv in v.items())
        for k, v in groups.items()
    ) or "未配置"
    items = [
        ("数据集", _h(Path(str(cfg["data"]["path"])).name)),
        ("目标变量", _h(data["target"])),
        ("样本量", f"{data['n']}"),
        ("事件数", f"{data['events']}（{data['prevalence']*100:.1f}%）"),
        ("缺失单元格", f"{data['missing_total']}"),
        ("排除变量", _h("、".join(data.get("excluded") or []) or "无")),
        ("敏感属性", _h("、".join(data.get("sensitive") or []) or "无")),
        ("子群分布", _h(group_text)),
        ("特征数", f"{len(data['features'])}（连续 {len(data['numeric'])} / 分类 {len(data['categorical'])}）"),
    ]
    return _kv_rows(items)


def _protocol_rows(results: dict) -> str:
    cfg = results["config"]
    ev = cfg["evaluation"]
    model = results["model"]
    params = json.dumps(model.get("params") or {}, ensure_ascii=False)
    if len(params) > 90:
        params = params[:87] + "..."
    kind_labels = {"missing": "缺失", "gaussian": "高斯噪声", "uniform": "均匀噪声", "scale": "尺度漂移"}
    kinds = []
    for row in results["stress"]:
        if row["kind"] not in kinds:
            kinds.append(row["kind"])
    stress_text = (
        f"{len(results['stress'])} 个场景（" + " / ".join(kind_labels.get(k, k) for k in kinds) + "）"
        if kinds
        else "未配置"
    )
    items = [
        ("模型", f"{_h(model['display_name'])} <span class='small'>{_h(params)}</span>"),
        ("验证", f"{ev['n_splits']} 折分层交叉验证，测试折外预测"),
        ("校准", f"训练折内再切 {ev['calibration_fraction']*100:.0f}% 作为校准集；温度缩放"),
        ("决策阈值", f"{ev['threshold']:.2f}"),
        ("Bootstrap", f"{ev['bootstrap']} 次分层重采样"),
        ("随机种子", f"{cfg['seed']}"),
        ("压力测试", stress_text),
        ("软件版本", f"MedTrust {results['tool']['version']}"),
    ]
    return _kv_rows(items)


def _recommendations(results: dict) -> str:
    return "\n".join(f"<li>{_h(r)}</li>" for r in results["recommendations"])


def render_report(results: dict, fig_paths: Mapping[str, Path] | None = None) -> str:
    template_path = Path(__file__).parent / "templates" / "report.html"
    template = template_path.read_text(encoding="utf-8")
    fig_paths = fig_paths or {}

    verdict = results["trustcard"]["overall"]
    if "暂不" in verdict or "不可" in verdict:
        verdict_class = "bad"
    elif "有条件" in verdict or "证据不足" in verdict:
        verdict_class = "warn"
    else:
        verdict_class = "good"

    meta = (
        f"{results['model']['display_name']} · {results['data']['target']} · "
        f"n={results['data']['n']} · events={results['data']['events']} · "
        f"生成于 {results['generated_at']}"
    )
    subtitle = "五维可信性审计 · 交叉验证 · 校准 / 公平 / 鲁棒 / 临床效用"

    replacements = {
        "TITLE": _h(results["config"]["report"].get("title") or "MedTrust 临床可信度档案"),
        "SUBTITLE": _h(subtitle),
        "META": _h(meta),
        "VERDICT": _h(verdict),
        "VERDICT_CLASS": verdict_class,
        "TRUST_CARDS": _trust_cards(results),
        "METRICS_ROWS": _metrics_rows(results),
        "SUBGROUP_ROWS": _subgroup_rows(results),
        "STRESS_ROWS": _stress_rows(results),
        "RECOMMENDATIONS": _recommendations(results),
        "DATA_ROWS": _data_rows(results),
        "PROTOCOL_ROWS": _protocol_rows(results),
        "CAVEAT": _h(results["trustcard"].get("caveat", "")),
        "FIG_ROC": _img(fig_paths.get("roc_pr"), "ROC and PR curves"),
        "FIG_DCA": _img(fig_paths.get("dca"), "Decision curve analysis"),
        "FIG_CALIBRATION": _img(fig_paths.get("calibration"), "Calibration curves"),
        "FIG_SUBGROUPS": _img(fig_paths.get("subgroups"), "Subgroup AUROC"),
        "FIG_ROBUSTNESS": _img(fig_paths.get("robustness"), "Robustness curves"),
        "FIG_IMPORTANCE": _img(fig_paths.get("importance"), "Permutation importance"),
        "FOOTER": (
            f"MedTrust v{_h(results['tool']['version'])} · MIT License · "
            "本报告由自动化审计流程生成，仅用于研究方法与质量改进。"
        ),
    }
    for key, value in replacements.items():
        template = template.replace("{{" + key + "}}", value)
    return template
