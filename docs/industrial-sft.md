# Amazon Industrial 全参数监督微调

本实验从通用 Qwen2.5-1.5B-Instruct 权重开始，沿用 MiniOneRec 发布的 Amazon Industrial 商品码表，在训练交互上更新 1,544,158,208 个参数。作者发布的推荐检查点作为同一测试集上的参照。两者使用相同的 560 个目录 token、3,686 件商品和测试提示。[通用模型的固定版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) · [作者检查点实验](../README.zh-CN.md)

## 训练设计

| 作者的监督任务 | 输入与目标 | 训练样本 |
|---|---|---:|
| 历史 → SID | 根据历史 SID 预测下一商品的 SID | 36,259 |
| SID ↔ 标题 | 使用商品目录做标题到 SID、SID 到标题的双向对齐 | 7,316 |
| 历史 → 标题 | 根据训练交互历史预测下一商品标题 | 36,259 |

共 79,834 条样本，1,385,880 个参与损失计算的目标 token。只在回答位置计算全词表交叉熵，梯度按一次更新中所有有效目标 token 的数量归一化。回归测试逐参数核对了这种写法与标准因果语言模型的梯度。自回归推理使用作者的全目录约束解码。

训练固定随机种子 42、一轮、有效批量 128。RTX 5090 单卡以 BF16 运行，每个微批 8 条，累积 16 个微批再更新。AdamW 的峰值学习率为 0.0001，前 5% 步数预热，随后余弦衰减。每 156 步在完整的 4,532 条验证交互上计算预测下一 SID 的 token 负对数似然，取四个检查点中该值最小者。测试请求只在选择之后生成推荐。[固定配置](../config/industrial_sft.json) · [训练入口](../train_industrial.py)

## 复现

在仓库根目录使用与推理实验相同的 Python、PyTorch 和 Transformers 环境。首次运行下载原始 Qwen 权重，并校验 SHA-256。输入缓存写入 `runs/industrial-sft-inputs/`，其中的清单记录训练与验证分片、码表、物品元数据和编码模板的哈希。

```bash
python prepare_data.py
python industrial_training_data.py --fetch-base
python -m unittest -v test_industrial tests.test_prepare_data tests.test_industrial_training
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python train_industrial.py --smoke
python train_industrial.py --resume
python industrial.py run --split test --batch-size 8 --beams 50 --model runs/industrial-sft/best --out runs/industrial-sft-test --verify-upstream
```

`--smoke` 只验证两次优化器更新和保存加载，单独写入 `runs/industrial-sft-smoke/`。正式检查点位于 `runs/industrial-sft/best/`，其训练清单记录验证选定步数、权重哈希和 Transformer 参数的实际变化。推理输出记录检查点身份，`score` 再次计分时校验预测文件的哈希。
