# 第 8 讲 · 线性模型、LDA 与逻辑回归

本目录包含九项作答、课程输入、分析程序、已运行 Notebook 和生成的结果。

| 文件 | 用途 |
| --- | --- |
| [作业 PDF](report/worksheet.pdf) · [Word](report/worksheet.docx) | 含正文作答、6 张图、14 张表及课后题 |
| [Worksheet.ipynb](Worksheet.ipynb) | 查看已运行的输出，也可在 Jupyter 或 VS Code 中重新运行 |
| [run_analysis.py](run_analysis.py) | 复现数据划分、模型比较、阈值选择、bootstrap、测试与图表 |
| [课程工作单](course/student-worksheet.md) · [实验设计](course/experiment-design.md) | 题目及课程协议 |
| [data/heart.csv](data/heart.csv) | 课程学生版原始 CSV。数据审计以实际文件为准，13 项输入含 557 个缺失单元格 |
| [results/](results/) | 明细、预测、冻结协议，以及 PNG 和 SVG 图 |

## 从新环境运行

使用 **64 位 Python 3.13**。在本目录执行以下命令。

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_analysis.py
.\.venv\Scripts\python.exe verify_results.py
```

### macOS / Linux

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_analysis.py
.venv/bin/python verify_results.py
```

分析程序按脚本位置定位数据和输出目录。依赖安装完成后，运行分析无需联网。若更习惯 Notebook，在 VS Code 或 Jupyter 打开根目录的 `Worksheet.ipynb`，选择上述虚拟环境的 Python 内核，然后运行全部单元格。运行会重建 `results/` 中的分析结果。

## 结果核对

本提交与最终 Word/PDF 使用同一方案。原先另一个课堂 Notebook 使用了更粗的阈值网格，选择 0.20。本提交在开发集以 0.05–0.95、步长 0.01 扫描阈值，冻结为 **0.16**。开发集和测试集分别为 216 条和 54 条，测试 AUC 约 **0.8431**，混淆矩阵为 **[[13, 17], [0, 24]]**，行是真实类别，列是预测类别。

开发集预处理在训练折内拟合。测试只用于评价报告中的固定方案。程序先写出 `results/frozen_protocol.json`，再计算固定方案的测试结果。随机种子与模型配置均在代码中显式指定。

## 课程数据

CSV 原样取自课程包 `8. Linear-models/data/heart.csv`，课程原始说明见 [course-data-notes.md](data/course-data-notes.md)。该说明中的无缺失描述与实际 CSV 不符。缺失审计及训练折内填补均由本提交复现。数据和结果用于课程方法比较。
