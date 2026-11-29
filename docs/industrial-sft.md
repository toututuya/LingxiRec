# Amazon Industrial 全参数监督微调

本实验从通用 Qwen2.5-1.5B-Instruct 权重开始，沿用 MiniOneRec 发布的 Amazon Industrial 商品码表，在训练交互上更新 1,544,158,208 个参数。作者发布的推荐检查点作为同一测试集上的参照。两者使用相同的 560 个目录 token、3,686 件商品和测试提示。[通用模型的固定版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) · [作者检查点实验](author-checkpoint.md)

## 训练设计

| 作者的监督任务 | 输入与目标 | 训练样本 |
|---|---|---:|
| 历史 → SID | 根据历史 SID 预测下一商品的 SID | 36,259 |
| SID ↔ 标题 | 使用商品目录做标题到 SID、SID 到标题的双向对齐 | 7,316 |
| 历史 → 标题 | 根据训练交互历史预测下一商品标题 | 36,259 |

共 79,834 条样本，1,385,880 个参与损失计算的目标 token。只在回答位置计算全词表交叉熵，梯度按一次更新中所有有效目标 token 的数量归一化。回归测试逐参数核对了这种写法与标准因果语言模型的梯度。自回归推理使用作者的全目录约束解码。

训练固定随机种子 42、一轮、有效批量 128。RTX 5090 单卡以 BF16 运行，每个微批 8 条，累积 16 个微批再更新。AdamW 的峰值学习率为 0.0001，前 5% 步数预热，随后余弦衰减。每 156 步在完整的 4,532 条验证交互上计算预测下一 SID 的 token 负对数似然，取四个检查点中该值最小者。测试请求只在选择之后生成推荐。[固定配置](../configs/industrial_sft.json) · [训练入口](../lingxirec/training/sft.py)

## 实测训练结果

RTX 5090 完成 624 次优化器更新，Trainer 记录用时 2,323.23 秒。峰值已分配 GPU 显存为 12.83 GiB。最后一个解码块的注意力查询投影中，2,359,296 个权重元素有 1,838,559 个相对通用底座发生变化。验证损失最低的检查点为第 624 步，权重 SHA-256 是 `0e67b497ec3aa67fa0445264afa02795761634401771573dca7acb8ea1580cad`。[训练清单及原始验证值](../results/industrial-sft-training.json)

| 优化步数 | 0 | 156 | 312 | 468 | 624 |
|---|---:|---:|---:|---:|---:|
| 全词表目标 token 验证 NLL | 13.6245 | 2.9049 | 2.6646 | 2.4876 | 2.4700 |

在全部 4,533 个测试样本上，SFT 的 Top 10 命中 421 个目标 SID，其中 338 个映射到正确商品。真实商品 HR@10 为 7.4564%，NDCG@10 为 0.05121。作者发布权重、训练期一阶转移和热门在同一口径下分别命中 633、566 和 257 个商品。全部 226,650 个输出位置的非法 SID 和列表内重复 SID 均为零。六个截止位的 SID 指标均用作者 `calc.py` 复核。[完整 SFT 测试结果](../results/industrial-sft-test.json)

正式测试显式禁用检查点自带的生成默认值，固定确定性 50 束搜索，重复惩罚为 1.0。首次启动时监测到通用 Qwen 配置会继承 1.1 的重复惩罚，随即在产出指标前中止，并按统一设置从首个请求重新生成。回归测试逐项验证两种模型默认设置下的束序列和分数一致。

## 与作者源码的对应关系

数据入口直接调用作者的 `SidSFTDataset`、`SidItemFeatDataset`、`FusionSeqRecDataset` 和 `TokenExtender`。历史列表改用 `ast.literal_eval` 解析，拼接时沿用作者的分隔符。在全部 36,259 条训练交互和 4,532 条验证交互上，我们逐行对照了原始快照与当前实现的 `SidSFTDataset.get_history` 和 `EvalSidDataset.get_history`，两种模板返回的全部字段均一致。

作者的 `sft.sh` 启动 8 个进程，有效批量 1,024。`sft.py` 的默认上限为 10 个 epoch，带提前停止，默认学习率 0.0003。本次单卡训练使用一个完整 epoch、有效批量 128 和学习率 0.0001，并在回答位置计算与标准因果语言模型等价的全词表损失。论文及公开检查点的训练预算与本实验应分别记录。[作者 SFT 启动脚本](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/sft.sh) · [作者训练入口](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/sft.py)

## 复现

在仓库根目录使用与推理实验相同的 Python、PyTorch 和 Transformers 环境。首次运行下载原始 Qwen 权重，并校验 SHA-256。输入缓存写入 `runs/industrial-sft-inputs/`，其中的清单记录训练与验证分片、码表、物品元数据和编码模板的哈希。

```bash
python -m lingxirec prepare
python -m lingxirec prepare-sft --fetch-base
python -m unittest -v tests.test_scoring tests.test_prepare_data tests.test_industrial_training
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m lingxirec train-sft --smoke
python -m lingxirec train-sft --resume
python -m lingxirec evaluate run --split test --batch-size 8 --beams 50 --model runs/industrial-sft/best --out runs/industrial-sft-test --verify-upstream
```

`--smoke` 只验证两次优化器更新和保存加载，单独写入 `runs/industrial-sft-smoke/`。正式检查点位于 `runs/industrial-sft/best/`，其训练清单记录验证选定步数、权重哈希和 Transformer 参数的实际变化。推理输出记录检查点身份，`score` 再次计分时校验预测文件的哈希。
