# LingxiRec · 灵犀推荐

给定用户按时间排列的购买历史，预测下一件商品。实验使用 Amazon Reviews 2018 的 Industrial and Scientific 品类。沿用作者码表时，三个有序 token 构成一件商品的语义 ID（SID）。Qwen 逐个生成商品 token，再把候选 SID 映射回可推荐的商品。[模型架构与源码导读](docs/architecture.md) · [正式实验报告](docs/industrial-continuation.md)

![LingxiRec 架构。历史商品 SID 分别进入 Qwen 生成器与定向转移模型，两路各出 50 个 SID，经等权融合后按训练期频次映射为真实商品。](docs/figures/lingxirec.png)

## 新实验 · 用商品文本构建自己的 SID

作者公开模型和 LingxiRec 的前两轮 SFT、原 GRPO、行为融合都使用 MiniOneRec 发布的三层码表。本分支另外从商品文本向量拟合 RQ-KMeans。主实验 3 × 256 只区分出 2,781 个 SID，1,422 件商品发生碰撞，因此在训练语言模型前停止。真正增加一层量化后仍有 981 件商品同码。独立的消歧实验在三个语义 token 后附加组内编号，能唯一解出全部 3,686 件商品。[码表分布与验证消融](docs/rqkmeans/sid_construction.md)

| 实验 | 模型起点 | 选择或比较依据 |
| --- | --- | --- |
| MiniOneRec 作者复测 | 作者码表与公开检查点 | 同一测试集的 SID 和真实商品排名 |
| LingxiRec 原 SID | 通用 Qwen、独立 SFT，再做 LoRA SFT 或 GRPO | 原有验证记录、商品级测试和行为融合 |
| 文本 RQ-KMeans | 固定目录文本向量 | 量化收敛、码表利用、碰撞、可表示商品数 |
| 新 SID 多轮 SFT | 通用 Qwen，重新初始化所有商品 token | 每轮对 4,532 条验证交互做 50 路约束生成，用商品 NDCG@10 选模 |
| 新 SID GRPO | 上一行选出的最优 SFT | 对照每请求八次采样的奖励覆盖与验证商品 NDCG@10 |

新码表的消歧版 SFT 在第 4 轮达到最佳验证商品 NDCG@10（0.11234），完成第 7 轮后早停。四个生成模型用同一解码器重新评测全部 4,533 个测试请求。新 SFT 的真实商品 Top 10 命中 **649** 次（14.32%，NDCG@10 0.10068），相同父模型加 GRPO 后命中 **616** 次（13.59%，0.09870）。作者公开检查点和原 SID 最佳 SFT 分别命中 638、644 次。作者检查点的商品 NDCG@10 为 0.10094。[六种方法的正式对照](docs/rqkmeans/final_report.md) · [SFT 逐轮曲线](docs/rqkmeans/sft_convergence.md) · [GRPO 为何没有改善](docs/rqkmeans/grpo_analysis.md)

后续用同一 seed 42 的 SFT 训练了 16 束采样 GRPO。最佳 RL 验证商品 NDCG@10 为 0.114078，原生 SFT 为 0.112338。冻结后完整测试的真实商品命中@10 为 RL 662 次、SFT 649 次，商品 NDCG@10 分别为 0.103508、0.100680。验证选模采用束采样 GRPO。[完整训练、配对差值与区间](docs/rqkmeans/beam_grpo_results.md)

[本轮复现命令](docs/rqkmeans/reproduce.md) · [OneRec 与 MiniOneRec 的方法差异](docs/rqkmeans/upstream_research.md)

## 一次购买历史怎样变成商品推荐

| 步骤 | 模型做什么 |
| --- | --- |
| 准备历史 | 读取当前请求已有的最近购买记录，按先后顺序拼接商品 SID。训练、验证和测试沿用同一份商品码表 |
| 生成候选 | Qwen2.5-1.5B-Instruct 读取提示词，自回归生成下一件商品的 SID。每一步只允许扩展目录中存在的前缀，确定性束搜索保留 50 个候选 |
| 补充行为信号 | 用训练记录估计从历史 SID 转移到目标 SID 的概率，近期购买权重更高。这条路径独立给出 50 个候选 |
| 融合与解码 | 验证集选出生成、转移各 50% 的权重。按倒数名次融合后保留 50 个 SID，映射为具体商品，取前 10 个评测 |

3,686 件商品对应 3,670 个不同的 SID，其中 15 个 SID 各有多件商品。遇到同码时选训练目标中出现最多的商品，频次相同选较小的商品 ID。这个细节会改变命中结果，项目同时报告“码猜对了”和“商品找对了”。[映射与计分实现](lingxirec/evaluation/ranking.py)

## 哪个训练步骤带来了改善

从通用 Qwen 开始，第一轮全参数 SFT 学习历史到下一商品、商品码和标题双向对齐、历史到下一标题三个任务。随后从同一个 SFT 检查点分别做了两项实验。一项用 GRPO 在训练时采样合法 SID，与该行目标比较后计算奖励。另一项改用正式推理提示，给全部 28 个解码层加 LoRA，同时更新 560 个商品 token 的共享输入输出嵌入。最终方案的生成器来自第二项实验。[第一轮 SFT](docs/industrial-sft.md) · [GRPO 分支](docs/industrial-grpo.md) · [第二轮 SFT](docs/industrial-continuation.md)

| 4,533 条测试交互，逐请求一个目标 | SID 命中@10 | 真实商品命中@10 | 商品 HR@10 | 商品 NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| 训练期热门商品 | — | 257 | 5.67% | 0.04112 |
| MiniOneRec 作者公开检查点，同协议复测 | 714 | 633 | 13.96% | 0.10032 |
| 第一轮独立 SFT | 421 | 338 | 7.46% | 0.05121 |
| 第一轮 SFT → GRPO | 420 | 336 | 7.41% | 0.04983 |
| 第二轮 SFT，纯生成器 | 722 | 642 | 14.16% | 0.09921 |
| 定向转移 | 638 | 557 | 12.29% | 0.09166 |
| 第二轮生成器 + 定向转移 | **729** | **650** | **14.34%** | **0.10315** |

第二轮纯生成器比第一轮多找对 **304 件次**。加入转移后比作者检查点多命中 17 次，商品 HR@10 差值为 +0.375 个百分点，用户配对 95% 区间为 [−0.375, +1.069] 个百分点。这次单种子实验能说明相对自身 SFT 的改进，尚不足以确认相对作者模型的优势。[测试明细与配对区间](results/industrial-hybrid-test.json)

## 怎样运行

从仓库根目录运行 `python -m lingxirec --help` 可查看全部入口。只想先弄清评测时，安装轻量依赖即可用构造的碰撞码表验证商品计分，无需下载模型。

```bash
python -m pip install filelock
python -m unittest -v tests.test_scoring.IndustrialScoringTest tests.test_prepare_data
```

**复测作者检查点**需要可用的 CUDA PyTorch 和推理依赖。使用 Python 3.12，先安装适配本机 CUDA 的 PyTorch 2.7.1，再安装项目依赖。准备脚本会校验数据、码表和权重，结果写入 `runs/industrial-test/metrics.json`。[依赖版本](requirements.txt) · [作者检查点复测](docs/author-checkpoint.md)

```bash
python -m pip install -r requirements.txt
python -m lingxirec prepare
python -m lingxirec evaluate fetch
python -m lingxirec evaluate run --split test --batch-size 8 --beams 50 --verify-upstream
```

**复现本项目最佳方案**时，先准备通用 Qwen 并完成第一轮 SFT，再进行第二轮 SFT、验证选权重和测试。两轮的训练产物分别位于 `runs/industrial-sft/best`、`runs/industrial-sid-sft/best`。已备齐预测和冻结选择的 Atlas 工作区可用 `python -m lingxirec hybrid test` 重新计分。[第一轮逐步命令](docs/industrial-sft.md) · [第二轮训练、融合与复测命令](docs/industrial-continuation.md)

## 目录导览

```text
lingxirec/
├── data/         下载与核对固定数据，打包监督训练样本
├── models/       SID 适配器、GRPO 策略、商品转移和 EASE
├── training/     第一轮 SFT、第二轮 SFT、GRPO 训练入口
├── evaluation/   生成预测、验证集选权重、按真实商品计分
└── rqkmeans/     自建商品码、碰撞消融、完整验证与冻结测试
configs/          原 SID 实验及新码表训练的配置
docs/             模型架构图、实验设计与复现说明
results/          已完成实验的指标、参数和校验记录
tests/            LingxiRec 的回归测试
vendor/minionerec/ 作者的源码、说明、脚本和许可证
```

下载的数据位于 `data/Amazon/`，模型、缓存和逐请求预测位于 `runs/`。各命令共用这些目录，Git 仓库中保留可复现代码、配置和汇总结果。

| 查找内容 | 实现与配置 |
| --- | --- |
| 数据、提示词和码表 | [版本与哈希](lingxirec/data/prepare.py) · [作者任务模板](vendor/minionerec/data.py) |
| 监督训练、可训练参数与回答掩码 | [第一轮训练](lingxirec/training/sft.py) · [第二轮训练](lingxirec/training/sid_sft.py) · [模型与损失](lingxirec/models/sid_adapter.py) |
| 目录约束解码、训练期行为和融合 | [束搜索](vendor/minionerec/evaluate.py) · [行为模型](lingxirec/models/neighborhood.py) · [验证选择与正式计分](lingxirec/evaluation/hybrid.py) |
| 复核模型与结果 | [原生生成指标](results/industrial-sid-sft-test.json) · [融合权重](results/industrial-hybrid-selection.json) · [训练配置](configs/industrial_sid_sft.json) |

LingxiRec 基于 MiniOneRec 作者代码快照 `0cbd94d`，复用商品码表、数据模板、目录约束解码和 SID 计分器。项目新增单卡训练、共享商品嵌入适配、行为融合和真实商品对照评测。上游说明和许可证随仓库保留。[MiniOneRec 源码快照](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) · [上游原始 README](vendor/minionerec/README.md) · [许可证](LICENSE)
