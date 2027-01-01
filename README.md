# causRCA 工业根因定位与子系统故障分类

交接版保留生成最终表格的五种基线、Q98 双支路检测与两跳 Hawkes、Multi-PISD 方案 A。旧方案只在文末记录选型依据。这里复现的是 causRCA 上的重建版本，不能据此复核原四工况和仿真实验。

## 从空目录复现

准备 Git、tar 和 [uv](https://docs.astral.sh/uv/)。首次运行需要联网。验证环境为 Apple Silicon、Python 3.11，依赖见 [requirements.lock](requirements.lock)。

```bash
git clone --recurse-submodules https://github.com/MLERA96/xiaowang-code.git
cd xiaowang-code
bash run.sh
```

[run.sh](run.sh) 会创建 .venv，检查 data-source 子模块版本，将其中的 data 导出到 upstream/data，然后运行下列流程。普通 git clone 后也可直接运行脚本补拉子模块。GitHub 的 ZIP 缺少子模块和 Git 记录，请用 Git 克隆。

| 顺序 | 入口 | 生成内容 |
|---|---|---|
| 1 | [baselines.py](baselines.py) | 调用 [作者模型](upstream/src/causrca/rca_models/unsupervised_rca_models.py) 和 [评估器](upstream/eval/rca/rca_eval.py)，写入 results/unsupervised_results.csv |
| 2 | [train.py](proposed/train.py) | 按子系统保存 proposed/sub 下的 W.npy、dcgru.pt、训练记录和逐次残差 |
| 3 | [fixed_q98.py](proposed/fixed_q98.py) | 在 proposed/fixed_q98 下生成 predictions.json、fits.csv、details.csv、table.csv 与对比表.md |
| 4 | [pisd.py](proposed/pisd.py) | 在同目录的 pisd 下生成 curves.npz、models.json、cases.csv、table.csv 和分类结果.md |
| 5 | [checks.py](proposed/checks.py) 与 [accept.py](accept.py) | 验证两跳约束、原型与测试集隔离、五条基线、100 个完整排名、300 个判断及其分数 |

最后两条 PASS 表示验收通过。可在项目根目录用 `.venv/bin/python -B accept.py` 单独复核已生成的结果。跨平台数值差异可能影响严格验收，先对照 [逐例快照](reference/runs.csv) 定位差异。reference 中仅 [folds.csv](reference/folds.csv) 参与分类划分，其余为验收参考。

## 子系统内根因定位

已知受影响子系统，在其变量中寻找被操纵的根因。每次取前三名计算 AP@3，分母为真实根因数与 3 的较小值。先按系统平均，再对三个系统等权平均。[完整精度表](reference/table.csv)

| 方法 | 冷却 25 例 | 液压 41 例 | 测头 34 例 | 宏平均 MAP@3 ↑ |
|---|---:|---:|---:|---:|
| TimeRecency | 0.8533 | 0.4722 | 0.4706 | 0.5987 |
| Baro | 0.8800 | 0.7459 | 0.6324 | 0.7528 |
| CausalPrio-TimeRecency | **1.0000** | 0.7439 | 0.5833 | 0.7757 |
| RandomWalk | 0.1367 | 0.1382 | 0.3235 | 0.1995 |
| PageRank | **1.0000** | **0.9837** | 0.2647 | 0.7495 |
| Proposed | 0.7000 | 0.7290 | **0.9020** | **0.7770** |

Proposed 首位命中 89/100，宏平均领先最强基线约 0.00124。优势集中在测头，冷却和液压均落后于各自最佳基线。三个图基线接收专家图，Proposed 用子系统节点清单和正常数据学习边。各基线沿用作者 sub 模式。方案经过这 100 例上的探索，尚无独立测试集支持显著领先的结论。

### 从数据到排名

1. [data.py](proposed/data.py) 将 170 段现场正常数据按编号排序，前 120 段训练，中间 25 段校准，最后 25 段拟合 Hawkes。100 次硬件在环故障截到 diagnosis_at，按 1 Hz 对齐并前向填充。未见变量用本次首个观测值作基准，恒定变量保留为孤立节点。OPC UA 发布时间可能偏离真实变化时间。
2. [graph.py](proposed/graph.py) 用 DAGuerreotype 思路学习静态有向图 W。[detector.py](proposed/detector.py) 用有向扩散 GRU 根据过去 5 秒预测一步增量，慢支路计算 x(t)−x(t)W 相对截至 t−1 的 300 秒 EMA 的偏离。
3. [evaluate](proposed/fixed_q98.py) 对两支逐变量减正常中位数、除以标准差（下限 0.05），负值截零。融合分为 √(0.25 快分² + 0.75 慢分²)，按变量取正常 Q98，下限 1e-5。
4. [hawkes.py](proposed/hawkes.py) 在同一变量内合并相邻间隔不超过 2 秒的超阈点，保留每簇首点，单点也算事件。仅允许 W 上有向一跳或二跳可达的边，掩码外系数严格为零。正常事件拟合指数核，冷却、液压、测头的 β 依次为 1、0.1、1。
5. 诊断时刻往前取 60 个采样点。D 为合并前超阈秒数占比，H 为该变量作为传播源获得的后验贡献之和。按 D + 0.5H 降序，同分看连续分均值，再按变量名排序。无超阈点时由连续分均值决定排名。详见 [拟合统计](reference/fits.csv) 与 [分组命中](reference/details.csv)。

## 三个独立的子系统二分类器

每次故障均通过三个检测器，拼接为 60 秒 × 43 通道曲线，输入不依赖真实子系统。分别判断冷却、液压、测头是否为阳性，各自负例为另外两类故障。未评估健康样本、未知故障拒识或系统内部的细分诊断 ID。

[geometry.py](proposed/geometry.py) 从曲线模长提取关键点。[pisd.py](proposed/pisd.py) 的 distance 计算双向多通道片段距离，fit_binary 在训练折内为每类选择类内距离和最小的一个 Medoid。每个分类器使用到三个中心的距离，经 log1p 和训练折标准化后训练类别平衡的逻辑回归。外层三折，内层按 F1 选择 (k,w) ∈ {(4,1),(6,2)} 和 C ∈ {0.1,1,10}。各自概率达到 0.5 判阳性。

| 阳性类 | 准确率 | F1 | AUROC |
|---|---:|---:|---:|
| 冷却 | 91% | 0.8364 | 0.9269 |
| 液压 | 84% | 0.8095 | 0.9401 |
| 测头 | 95% | 0.9296 | 0.9862 |
| 宏平均 | 90% | 0.8585 | 0.9511 |

[分类明细](reference/classification.csv)。100 次中三项判断同时正确 76 次，4 次全阴性，14 次多个阳性。根因表按已知子系统评估，未将分类错误传入根因排名。

## 选型记录

以下为前期探索记录，当前脚本只重跑最终配置。

- 比较 Q90 至 Q99.95 的 16 个阈值，表现不随阈值单调改善。分系统调整直接证据定义后 Q98 和 Q99 均曾约为 0.837。最终统一使用 Q98 与超阈时长占比，避免混用不同定义。
- 固定 Q98 后，全段、120 秒、60 秒的宏平均 MAP@3 分别为 0.6301、0.6395、0.7770。60 秒只用 D 为 0.6422。加入 Hawkes 后测头从 0.4975 升到 0.9020，冷却与液压的 H 均为零。
- 单曲线方案宏 F1 为 0.7075，多通道仅看本类中心为 0.5723，多通道同时看三类中心为 0.8585，故保留最后一种。

## 数据和代码来源

[causRCA 论文](https://doi.org/10.1016/j.procir.2025.09.010) · [Zenodo 数据](https://doi.org/10.5281/zenodo.15876410) · [固定版本](https://github.com/causalgraph/causRCA/tree/d932ab7ad91abe889b67e4d87186d0fccec7fbc1) · [数据说明](DATASET.md) · [Apache 2.0](LICENSE.causRCA)。upstream 保留本实验使用的作者代码，入口限定五种无监督方法。

图学习参考 [DAGuerreotype](https://github.com/vzantedeschi/DAGuerreotype/tree/47fc2ae37920ee0b3b2e6eef12e7facca02d1365)，保留 [许可](proposed/refs/DAGuerreotype/LICENSE)。扩散预测与曲线距离分别参考 [DCRNN](https://github.com/liyaguang/DCRNN/tree/602afd9d767d3aa1c9b3eac51710d6aeee12c227) 和 [PISD](https://github.com/tmtuan1307/PISD/tree/7d6075c227e84e5d69a80ee27591d0d976e5fd32)，按本任务重新实现。
