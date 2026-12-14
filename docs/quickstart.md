# 快速开始

## 安装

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

要求 Python 3.10+。

## 运行内置示例

```bash
medtrust demo
```

输出目录为 `reports/heart_failure/`，其中 `report.html` 是自包含报告，`results.json` 保存全部指标、预测、配置和折信息。

## 审计自己的数据

1. 准备一个 CSV，包含二分类目标、模型特征和可选的敏感属性列。
2. 复制 `medtrust/configs/heart_failure.yaml`，修改：
   - `data.path`：CSV 路径；
   - `data.target`：目标列名（0/1，或设置 `positive_label`）；
   - `data.features`：进入模型的特征；
   - `data.numeric` / `data.categorical`：特征类型；
   - `data.sensitive`：用于子群审计的属性；
   - `model.name`：`logistic_regression`、`random_forest`、`gradient_boosting` 或 `hist_gradient_boosting`；
   - `evaluation`：折数、校准比例、Bootstrap 次数、阈值；
   - `stress`：压力测试强度。
3. 运行：

```bash
medtrust audit --config configs/your_cohort.yaml --output reports/your_cohort
```

## 作为 Python 库

```python
from medtrust import AuditConfig, run_audit

cfg = AuditConfig.from_yaml("medtrust/configs/heart_failure.yaml")
results = run_audit(cfg, output_dir="reports/my_audit")
print(results["trustcard"]["overall"])
print(results["overall"]["calibrated"]["auroc"])
```

## 输出

- `report.html`：自包含的 Clinical Trust Card 报告；
- `results.json`：完整结果、预测、配置、折信息；
- `overall.csv`、`subgroups.csv`、`stress.csv`、`importance.csv`；
- `figures/`：ROC/PR、校准、子群、鲁棒性、重要性、DCA 图。

## 复现论文实验

```bash
python paper/run_experiment.py
python paper/make_figures.py
pytest -q
```
