# 引文网络跨时间分类与图域适应

在 [ogbn-arxiv](https://ogb.stanford.edu/docs/nodeprop/#ogbn-arxiv) 上比较两种策略：直接部署历史论文分类器，或在训练时利用新一批论文的无标签特征和引文结构做域适应。这里按时间独立构图，删除跨期引文，**不是 OGB 官方排行榜划分**。

原始数据来自 Open Graph Benchmark（Hu et al., 2020），许可为 [ODC-BY](https://opendatacommons.org/licenses/by/1-0/)。169,343 篇论文、1,166,243 条有向引用、128 维特征、40 个学科。仓库提供实验输出，不重新分发原始压缩包。复跑时从 [Stanford 官方地址](https://snap.stanford.edu/ogb/data/nodeproppred/arxiv.zip) 下载，原始 SHA-256 见 [checks.json](initial/experiment/audit/checks.json)。

## 主要结果

A：截至 2015 年；B：2016–2017 年；C：2018–2020 年。下表为长预算实验 E4 的 40 类 Macro-F1（%，种子 42、43、44 的均值）。模型仅按源域验证集选取，划分种子为 2026。

| 模型 | A → B | A → C | B → C |
|---|---:|---:|---:|
| MLP | 26.03 | 23.85 | 25.43 |
| GCN | 36.74 | 34.12 | 33.06 |
| GraphSAGE | 36.25 | 33.54 | 35.50 |
| GraphSAGE + MMD | 35.83 | 33.08 | 35.68 |
| GraphSAGE + DANN | 35.77 | 33.13 | 35.25 |

三个任务中，GCN 和 GraphSAGE 均优于纯文本 MLP。全局对齐没有稳定增益：A → C 上，MMD 相对 GraphSAGE 的配对均值为 −0.46 个百分点，而 B → C 为 +0.18 个百分点。三次重复只作描述性比较。E4–E8 是查看首轮结果后的补充分析，不是独立外部验证。

[长预算汇总](supplement/evaluation/score_summary.csv) · [逐次分数](supplement/evaluation/scores.csv) · [配对增益](supplement/evaluation/paired_summary.csv) · [节点度分组](supplement/evaluation/degrees_summary.csv) · [类别长尾](supplement/evaluation/frequency_summary.csv)

![A 到 C 任务中不同目标节点度数的分类准确率](supplement/figures/E7_AC_degree_accuracy.png)

## 代码与实验数据

| 阶段 | 内容 | 入口 |
|---|---|---|
| 首轮 V1 | 54 次正式训练，63 份目标预测；含权重敏感性、邻居采样，另存 2 次复跑 | [代码](initial/src) · [方案](docs/initial-plan.md) · [运行清单](initial/experiment/runs.csv) · [结果](initial/results.md) · [切图审计](initial/experiment/audit) |
| E4 / E5 | 42 次全图训练，51 份预测；训练上限从 150 提至 800，早停耐心从 20 提至 50 | [训练](supplement/e4.py) · [收敛记录](supplement/evaluation/convergence.csv) · [轨迹](supplement/evaluation/traces.csv) |
| E6 | 18 次训练，18 份预测；A2GNN 稀疏适配版与去除 MMD 的同结构消融 | [训练](supplement/e6.py) · [消融结果](supplement/evaluation/e6_summary.csv) |
| E7 / E8 | 按目标节点度和学科样本量分组，无新增训练 | [分析](supplement/analyze.py) · [方法](docs/supplement-plan.md) · [补充结果](supplement/results.md) · [图表](supplement/figures) |

每次训练的目录包含状态、训练轨迹和目标节点预测。预测 CSV 的 node_id 是 OGB 原始节点编号，pred_class 是预测类别。部分历史模型可评估多个目标域，因此预测文件数大于训练次数。补充实验另含 60 个最佳检查点；首轮不含权重。

## 不训练，直接核验

在仓库根目录执行，仅使用 Python 标准库，不加载模型权重：

~~~bash
python verify.py
~~~

脚本按 SHA-256 检查 132 份正式预测、复跑预测、补充实验权重和评估表，并从逐种子成绩复算 A → C 的 MMD 配对均值（约 −0.4593 个百分点）。

## 从头复跑

使用 Linux、Bash、curl、flock、nvidia-smi 和可用的 NVIDIA GPU。原实验使用 Python 3.10.20、PyTorch 2.8.0 + CUDA 12.8、RTX 3090 24 GiB。建议在新环境执行：

~~~bash
git clone https://github.com/FisherNotFool/ogbn-arxiv-temporal-gda.git
cd ogbn-arxiv-temporal-gda
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python verify.py
bash reproduce.sh
~~~

默认使用第 0 块 GPU；可通过 GDA_GPU_UUID 指定 GPU。脚本会创建独立的 work.XXXXXXXX 目录，依次完成下载、图审计、试跑、首轮训练评分和补充实验，不覆盖提交的结果。原始协议文件里的 plan_only 是方案冻结时的标记，实际完成情况见 [首轮清单](initial/experiment/complete.json) 和 [补充清单](supplement/complete.json)。GPU 稀疏运算不是逐位确定的，复跑分数可能略有不同，参见 [复跑记录](initial/experiment/evaluation/replay_checks.json)。

## 发布说明

- 为便于移植，首轮两个启动脚本使用通用 Python 路径和设备选择方式，原始 freeze.json 的脚本哈希仅用于历史记录；新训练会重新生成清单。
- E4 状态文件的服务器绝对路径已替换为相对路径，对应的状态哈希已同步更新。原始封存清单见 [provenance](supplement/provenance)，预测、分数和权重未修改。原始系统环境转储、服务器日志和个人信息未发布。
- OpenAI Codex 辅助实验设计、代码编写、训练执行、数据核验和仓库整理。
