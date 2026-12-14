<div align="center">
  <img src="docs/assets/logo.svg" width="420" alt="MedTrust">
  <p><b>面向临床预测模型的多维可信性审计工具</b></p>
  <p>A lightweight, model-agnostic toolkit for trustworthy clinical AI</p>
  <p><a href="https://github.com/chiyudeyunque/medtrust">github.com/chiyudeyunque/medtrust</a></p>
  <p>
    <img src="https://img.shields.io/badge/python-3.10%2B-1f3a5f" alt="Python 3.10+">
    <img src="https://img.shields.io/badge/license-MIT-2a9d8f" alt="MIT License">
    <img src="https://img.shields.io/badge/version-0.1.0-e9c46a" alt="v0.1.0">
    <img src="https://img.shields.io/badge/tests-13%20passed-2a9d8f" alt="13 tests passed">
  </p>
</div>

![MedTrust report preview](docs/assets/report-preview.png)

> **一句话：** 输入一个训练好的概率模型和一份带敏感属性的临床数据，MedTrust 用一条命令生成一份可复核的“临床可信度档案”，同时回答五个问题：**排得准吗？概率可信吗？对每个人都一样吗？数据扰动下还稳吗？真的比默认策略更有用吗？**

---

## 为什么需要 MedTrust

医学人工智能正在从“模型能不能跑”走向“模型能不能用”。然而，论文和竞赛中最常见的报告仍然只有 AUROC：

- **AUROC 高，概率却可能严重失真。** 临床决策需要的是“30% 风险”这句话本身可信，而不只是排序正确。
- **整体性能好，少数群体却可能被系统性漏诊。** 按性别、年龄、种族、医院分层后，模型可能表现出明显的性能差。
- **内部验证好，换一个缺失率或测量条件就崩。** 真实临床数据从不“干净”。
- **统计性能好，净获益却不如“全部转诊”。** 没有决策曲线，很难判断模型是否值得进入流程。

现有工具往往只覆盖一个维度：Fairlearn / AIF360 关注公平，netcal 关注校准，Captum 关注解释，Evidently / Deepchecks 关注生产监控。研究者需要拼接多套 API、自己写报告，而且很难保证训练、校准、测试三者不泄漏。

**MedTrust 的定位不是另一个模型库，而是一层“审计基础设施”**：模型无关、配置驱动、一条命令、报告可复核。

---

## 五维审计

| 维度 | 核心指标 | 临床问题 |
|---|---|---|
| **判别能力** | AUROC、AUPRC、灵敏度、特异度、PPV、NPV | 模型能否把高风险和低风险患者分开？ |
| **概率校准** | Brier、ECE、MCE、校准斜率/截距、可靠性图、温度缩放 | “30% 风险”是否真的接近 30%？ |
| **子群公平** | 性别/年龄等子群的 AUROC、灵敏度、ECE 组间差 | 性能是否系统性地偏向某些群体？ |
| **鲁棒性** | 随机缺失、高斯噪声、尺度漂移下的性能变化 | 数据不完美时是否仍然可用？ |
| **临床效用** | 决策曲线分析、净获益 vs 全部干预/不干预 | 模型是否真的改善决策？ |

MedTrust 刻意**不输出单一综合分**。五个维度分别分级，保留原始指标、置信区间和样本量；任何“总分”都可能掩盖最关键的失败维度。

### Clinical Trust Card

审计结果被组织成一张可读的 Trust Card：

- **A / B / C / D** 四级，对应“良好 / 可接受 / 需关注 / 不可接受”；
- 每个维度给出指标、阈值、解释与改进建议；
- 分级阈值是**可配置的研究门槛**，不是监管标准；
- 总体结论只使用“具备初步研究价值 / 有条件探索 / 暂不建议部署”这类保守表述，绝不替代外部验证与临床试验。

---

## 快速开始

### 1. 安装

```bash
git clone https://github.com/chiyudeyunque/medtrust.git
cd medtrust
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"
```

要求 Python 3.10+。核心依赖：NumPy、pandas、scikit-learn、SciPy、Matplotlib、PyYAML。

### 2. 一条命令跑通示例

```bash
medtrust demo
```

输出：

```text
MedTrust audit complete: Logistic regression
  AUROC        0.776 (95% CI 0.715-0.831)
  ECE          0.057 -> 0.056 (temperature scaling)
  TrustCard    暂不建议部署
  Report       .../reports/heart_failure/report.html
```

打开 `reports/heart_failure/report.html`，即可看到自包含的交互式审计仪表盘：左侧导航切换五个维度，概览页可拖动决策阈值（0.05–0.95），实时重算灵敏度、特异度、PPV、NPV、净获益、混淆矩阵和 ROC 工作点；支持原始/温度校准概率切换、子群筛选、子群表排序、TrustCard 详情抽屉、URL 状态分享、复制摘要和打印。全部使用原生 HTML/CSS/JS，不依赖任何 CDN 或外部图片。

### 3. 审计自己的模型

复制并修改配置：

```yaml
data:
  path: data/your_cohort.csv
  target: outcome
  features: [age, sex, bmi, egfr, ...]
  numeric: [age, bmi, egfr]
  categorical: [sex]
  sensitive: [sex, age_group]
  derive:
    age_group:
      from: age
      bins: [0, 60, 120]
      labels: ["<60", ">=60"]

model:
  name: logistic_regression   # logistic_regression | random_forest | gradient_boosting

evaluation:
  n_splits: 5
  calibration_fraction: 0.2
  threshold: 0.5
  bootstrap: 2000

stress:
  missing: [0.1, 0.2, 0.3]
  gaussian: [0.1, 0.2]
```

然后运行：

```bash
medtrust audit --config configs/your_cohort.yaml --output reports/your_cohort
```

也可以把 MedTrust 当作 Python 库使用：

```python
from medtrust import AuditConfig, run_audit

cfg = AuditConfig.from_yaml("configs/heart_failure.yaml")
results = run_audit(cfg, output_dir="reports/my_audit")
print(results["trustcard"]["overall"])
```

---

## 输出物

```text
reports/heart_failure/
├── report.html          # 自包含的交互式临床可信度档案
├── results.json         # 全部指标、预测、配置、折信息
├── overall.csv          # 原始 vs 校准后的整体指标
├── subgroups.csv        # 子群指标与组间差
├── stress.csv           # 压力测试结果
├── importance.csv       # 置换重要性
└── figures/
    ├── roc_pr.png
    ├── calibration.png
    ├── subgroups.png
    ├── robustness.png
    ├── importance.png
    └── dca.png
```

`results.json` 保留了每个样本的 OOF 预测、每折温度参数和随机种子，便于复核与二次分析。

---

## 设计原则

1. **防泄漏优先。** 训练折内再切出校准集；测试折既不参与模型拟合，也不参与温度缩放。
2. **报告不确定性。** 关键指标附分层 Bootstrap 95% 置信区间；子群样本不足时明确标记“证据不足”，而不是给一个看似精确的数字。
3. **不制造虚假确定性。** 不输出单一综合分；TrustCard 的分级规则公开、可配置、可质疑。
4. **模型无关。** 任何实现 `predict_proba` 的二分类器都可以接入；预处理由 sklearn Pipeline 负责。
5. **可复现。** 固定随机种子、确定性交叉验证、完整记录配置与折信息；CI 中运行测试。
6. **临床可读。** 每个指标都对应一个临床问题，报告面向临床合作者而不是只面向算法工程师。

---

## 示例数据与主要结果

示例使用 UCI **Heart Failure Clinical Records** 数据集：299 例心力衰竭患者，96 例死亡事件（32.1%），11 个基线特征。随访时间 `time` 被有意排除，避免基线预测中的信息泄漏。

协议：5 折分层交叉验证；每折训练集内再切 20% 作为校准集；测试折计算全部指标；2000 次分层 Bootstrap；阈值 0.5；随机种子 42。

| 模型 | AUROC | ECE（原始） | ECE（温度校准） | 最大子群 AUROC 差 | 最大子群灵敏度差 | 最大 AUROC 下降 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic regression | 0.776 | 0.057 | 0.056 | 0.060 | 0.216 | 0.047 |
| Random forest | 0.800 | 0.098 | 0.068 | 0.024 | 0.174 | 0.055 |
| Gradient boosting | 0.723 | 0.114 | 0.072 | 0.018 | 0.154 | 0.020 |

三个值得注意的现象：

- **校准误差与校准斜率不一致。** 逻辑回归的 ECE 仅 0.057，但校准斜率 0.818、截距 −0.101，说明“平均看起来准”并不等于“整个风险谱上都准”。
- **温度缩放不是万能的。** 它把随机森林的 ECE 从 0.098 降到 0.068，但对已经接近校准的逻辑回归几乎没有改善，反而使 Brier 从 0.171 升到 0.177、校准斜率从 0.818 降到 0.767。审计工具应该报告这种差异，而不是假设“校准后一定更好”。
- **阈值层面的公平性问题会被 AUROC 掩盖。** 三个模型的最大子群 AUROC 差只有 0.018–0.060（看似 B 级），但在 0.5 阈值下，年龄组灵敏度差达到 0.154–0.216。逻辑回归的 ≥60 岁组灵敏度为 53.8%，<60 岁组仅 32.3%；只看 AUROC 会把公平维度判为 B，纳入阈值指标后则为 D。这也是 MedTrust 坚持“多指标、不合并为单一分数”的原因。

完整实验可用以下命令复现：

```bash
python paper/run_experiment.py
```

---

## 项目结构

```text
medtrust/
├── medtrust/
│   ├── metrics.py          # AUROC/AUPRC/Brier/ECE/校准斜率/净获益/Bootstrap
│   ├── calibration.py      # 温度缩放
│   ├── fairness.py         # 子群审计与组间差
│   ├── robustness.py       # 缺失/噪声/尺度漂移
│   ├── importance.py       # 置换重要性
│   ├── pipeline.py         # 防泄漏交叉验证与审计编排
│   ├── report.py           # 交互式 HTML 报告与数据注入
│   ├── plots.py            # 报告与论文图
│   ├── cli.py              # medtrust audit / demo
│   ├── configs/            # 示例配置
│   ├── datasets/           # 示例数据（CC BY 4.0）
│   └── templates/          # 报告模板
├── tests/                  # 13 个单元/集成测试
├── paper/                  # 论文复现实验脚本与结果
├── docs/                   # 设计说明、指标口径、快速开始
├── examples/               # 可直接运行的示例配置
├── pyproject.toml
├── LICENSE                 # MIT
└── DATA_LICENSE.md         # 数据来源与许可
```

---

## 这个工具不做什么

- **不做临床部署。** 它只做研究与质量改进阶段的审计；任何真实临床使用都需要外部验证、监管审批、伦理审查与前瞻性评估。
- **不替代因果推断。** 置换重要性反映模型依赖，不是因果效应。
- **不覆盖所有数据模态。** 当前面向二分类、表格型临床数据；影像、文本、时序和生存数据是路线图的一部分。
- **不保证“审计通过 = 安全”。** TrustCard 的阈值是研究门槛，不是监管标准。

---

## 路线图

- [ ] Platt scaling / isotonic regression 与校准方法比较
- [ ] 生存分析（C-index、时间依赖 AUC、校准）
- [ ] 影像 / 文本嵌入接口与多模态审计
- [ ] LLM 临床问答的可信性评估（事实性、校准、安全）
- [ ] SHAP 可选后端与解释稳定性检验
- [ ] 多数据集外部验证与 meta-audit
- [ ] 中文/英文双语报告

---

## 引用

如果 MedTrust 对你的研究有帮助，欢迎引用：

```bibtex
@software{wu2026medtrust,
  author  = {Wu, Jiahong},
  title   = {MedTrust: A Multi-dimensional Trustworthiness Audit Toolkit for Clinical Prediction Models},
  year    = {2026},
  version = {0.1.0},
  license = {MIT},
  url     = {https://github.com/chiyudeyunque/medtrust}
}
```

数据集请同时引用：

> Chicco D, Jurman G. Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone. *BMC Medical Informatics and Decision Making*. 2020;20:16. <https://doi.org/10.1186/s12911-020-1023-5>

---

## 许可

- 代码：MIT License，见 [LICENSE](LICENSE)。
- 示例数据：CC BY 4.0，来源与引用见 [DATA_LICENSE.md](DATA_LICENSE.md)。

---

<div align="center">
  <sub>Built for research, not for deployment. 审计模型，而不是神化模型。</sub>
</div>
