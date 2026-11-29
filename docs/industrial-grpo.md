# Amazon Industrial 单轮 GRPO

从本项目完整验证集选出的 SFT 权重开始，用训练交互的下一商品 SID 提供奖励。一次遍历全部 36,259 条训练交互，每条从当前策略独立采样 8 个三 token SID，共 290,072 个候选。验证集有 4,532 条交互。测试集在检查点选定后才进入这一阶段的评测。[SFT 设计](industrial-sft.md) · [固定 GRPO 配置](../configs/industrial_grpo.json)

## 组内奖励与训练

使用作者的命中和位置折扣奖励。采样组内按当前策略生成整条 SID 的概率排序，概率相同的候选共享排名。组内命中的候选得 1 分，其余候选按排名领取归一化的负折扣。整个组全未命中时奖励均为 0。保留每一组，用组内奖励的均值和样本标准差计算优势。目标 SID 始终取自当前训练行，候选由模型生成。

这一点影响监督质量。按 Industrial 的 SID 历史建立单值“历史 → 目标”字典时，36,259 条训练样本中有 4,836 条与该字典最终保留的目标不同。再按发布代码的顺序添加验证历史时，这一数字变为 5,117。这里统计的是历史 SID 任务上字典覆盖产生的标签差异。训练实现逐行绑定目标，验证标签只用于计算验证损失。[作者的奖励与映射实现](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/rl.py)

每批 64 条历史，每次采样后以固定的采样概率对同一批做两次裁剪策略更新。初始 SFT 始终作为参考，在每个有效 SID 前缀的合法后继上计算当前策略到参考策略的精确 KL，系数 0.01。裁剪阈值 0.2，采样温度 1。第 3 个 SID token 确定商品码，换行和终止符在训练采样中无需决策。部署测试使用作者的完整提示和 50 束解码。

单卡用 LoRA 更新 Qwen 最后一个解码块 MLP 的输出投影，秩 16，缩放系数 32/16。这个投影位于全部注意力 KV 缓存之后，因此可以复用冻结骨干生成的中间张量，重新计算当前策略和参考策略在同一前缀上的概率。单元测试将缓存路径与合并权重后的完整原生 Qwen 前向逐前缀对照，并核对裁剪、精确 KL、全零优势以及可训练参数的梯度。训练后将 LoRA 合并入原生 Hugging Face 检查点，推理和计分沿用同一个程序。[训练实现](../lingxirec/training/grpo.py) · [采样与目标函数](../lingxirec/models/grpo.py) · [回归测试](../tests/test_industrial_grpo.py)

训练中点和终点在完整验证集上计算三枚 SID token 的平均负对数似然，概率在目录合法后继上归一化。从这两个训练检查点中选择较低者，同时保留独立的 SFT 基线。作者发布的脚本采用 8 个进程、每组 16 个束搜索候选、两个 epoch，并包含标题相关辅助任务和参考模型同步。本实验采用一个 epoch、随机采样、固定参考与单层 LoRA，检验这种单卡预算下偏好优化的增量。[作者的运行配置](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/rl.sh)

GRPO 的采样和验证在每一步对合法后继重新归一化。正式测试沿用作者的计分方式，先计算全词表对数概率，再遮盖非法后继，并将换行和终止符计入束分数。两阶段和公开检查点均采用同一测试解码器。验证 NLL 记录优化趋势，Top 10 命中由实际解码结果给出。[正式评测入口](../vendor/minionerec/evaluate.py) · [目录约束](../vendor/minionerec/LogitProcessor.py)

## 实测训练结果

单张 RTX 5090 在 407.25 秒内完成初始化、在线采样、1,134 次优化器更新、验证和模型导出。峰值已分配显存 3.54 GiB，可训练 LoRA 参数 167,936 个。290,072 次采样中有 8,596 次生成目标 SID。在 36,259 个组中，2,302 组至少命中一次，2,006 组同时包含命中和未命中，能提供组内偏好信号，占 5.53%。其余组的组内优势为零。平均每 token 的策略到 SFT 参考策略 KL 为 0.25185。[完整训练清单](../results/industrial-grpo-training.json)

| 检查点 | SFT 起点 | GRPO 第 568 步 | GRPO 第 1,134 步 |
|---|---:|---:|---:|
| 三枚 SID token 的验证 NLL | 2.5773 | 2.7903 | 2.7633 |

按训练前固定的规则，第 1,134 步在两个 GRPO 检查点中验证损失较低，因此用于正式测试。SFT 起点在这个指标上优于两个 GRPO 检查点。导出权重 SHA-256 为 `99887d8ec2e50f78aaa6010c5913769a6b4b74f3a949ea59b09ceabf85c8be54`。逐张量核对 SFT 和 GRPO 导出权重后，338 个存储张量中 337 个完全一致，差异集中在末层 `model.layers.27.mlp.down_proj.weight` 的 13,098,099 个元素。三个检查点对全部 3,670 个商品 SID 的切词及 560 个目录 token 的编号一致。

## 同一测试集的 Top 10 排序

4,533 条测试交互来自 1,987 位用户，目录包含 3,686 件真实商品。每个模型按相同的时间顺序输入用户历史，在完整码表中生成 50 个候选，再检查真实的下一商品。按 SID 计分时，相同编码视为命中。按真实商品计分时，编码映射到训练期最常见的代表商品，频次相同则选 ID 较小的商品。

| 方法 | SID 命中 | SID HR@10 | SID NDCG@10 | 真实商品命中 | 商品 HR@10 | 商品 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| 作者公开检查点 | 714 | 15.75% | 0.11720 | 633 | 13.96% | 0.10032 |
| 本次 SFT | 421 | 9.29% | 0.06848 | 338 | 7.46% | 0.05121 |
| 本次 SFT + GRPO | 420 | 9.27% | 0.06695 | 336 | 7.41% | 0.04983 |
| 一阶商品转移 | — | — | — | 566 | 12.49% | 0.09671 |
| 训练期热门 | — | — | — | 257 | 5.67% | 0.04112 |

GRPO 和 SFT 共同命中 324 条测试交互。GRPO 新增 12 条命中，失去 14 条，净少 2 条。真实商品 HR@10 差值为 −0.044 个百分点，95% 区间 [−0.266, +0.172] 个百分点。真实商品 NDCG@10 差值为 −0.001374，95% 区间 [−0.002285, −0.000507]。区间来自 2,000 次按用户的配对 Bootstrap，每次将抽中的用户连同全部测试交互一起抽取。这些区间反映固定模型在测试用户上的抽样不确定性，本实验采用单次训练。

本轮 GRPO 在 Top 50 找回 618 个真实商品，SFT 找回 592 个。这部分新增覆盖没有转化为 Top 10 的收益。以 Top 10 为交付目标，独立训练的两个检查点中优先保留 SFT。作者公开权重相对独立 SFT 多命中 293 个 SID、295 个真实商品，商品同码带来的计分差异解释不了这段差距。上游启动脚本与本次单卡运行同时存在训练轮数、采样方式和更新参数范围的差异，现有对照能判断整套配方的结果，各个因素的独立影响仍未测量。

三个模型各生成 226,650 个候选位置，逐项检查得到的非法 SID 和列表内重复 SID 均为零。原版计分器在 K = 1、3、5、10、20、50 的 HR 与 NDCG 均复核通过。[作者权重](../results/industrial-test.json) · [独立 SFT](../results/industrial-sft-test.json) · [SFT 加 GRPO](../results/industrial-grpo-test.json) · [配对区间与检查点审计](../results/industrial-training-comparison.json)

## 复现

先按公开检查点复测说明和 SFT 文档分别生成 `runs/industrial-test/`、`runs/industrial-sft/best/` 和 `runs/industrial-sft-test/`，再在仓库根目录执行以下命令。[公开权重复现入口](author-checkpoint.md) · [SFT 复现入口](industrial-sft.md)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m unittest -v tests.test_scoring tests.test_prepare_data tests.test_industrial_training tests.test_industrial_grpo tests.test_industrial_comparison
python -m lingxirec train-grpo --smoke
python -m lingxirec train-grpo --resume
python -m lingxirec evaluate run --split test --batch-size 8 --beams 50 --model runs/industrial-grpo/best --out runs/industrial-grpo-test --verify-upstream
python -m lingxirec compare --verify-checkpoints
```

冒烟测试使用固定的 256 条训练历史和 64 条验证历史，单独保存到 `runs/industrial-grpo-smoke/`。正式训练将适配器、优化器、调度器和采样随机数状态保存到 `runs/industrial-grpo/progress.pt`，可从最近保存的整批边界恢复。完整模型位于 `runs/industrial-grpo/best/`，清单记录其父 SFT 权重哈希、选定更新步数和有效奖励组数。
