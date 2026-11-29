# Industrial 生成式推荐的第二轮监督训练

实验检验两个问题。第一，将训练提示与正式推理对齐，让所有解码层和商品 token 在直接的下一商品任务上继续学习，能否提高纯生成排序。第二，只用训练期行为估计商品间的关联，能否补回生成器遗漏的目标。比较对象包括本项目此前独立训练的 SFT，以及作者公开推荐检查点。新模型从前者继续训练，所有商品码均来自作者发布的 Industrial 码表。

## 训练与选择规则

- 原 SFT 使用作者的三类监督任务，只训练一轮。作者论文报告 SFT 的批量为 128、学习率为 0.0003，发布的启动脚本设置批量 1,024，训练入口默认上限为 10 个 epoch 并带提前停止。这些是两份不同的配置说明。[论文 §4](https://arxiv.org/html/2510.24431v1#S4) · [发布脚本](https://github.com/AkaliKong/MiniOneRec/blob/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1/sft.sh)
- 新训练对全部 36,259 条训练交互调用作者的 `EvalSidDataset(test=False)`，与生成时使用同一句提示。直接预测三个 SID token，换行和 EOS 的交叉熵权重为 0.25。原 SFT 的 560 行商品向量两两余弦相似度中位数为 0.9084，作者权重为 0.6140。这个诊断只描述权重，不衡量预测质量。
- 保留原模型的输入和输出共享词嵌入，单独更新 560 行 SID 向量。对 28 个解码块的注意力和 MLP 投影使用 rank-16 LoRA。可训练参数及 AdamW 状态使用 FP32，骨干前向使用 BF16。LoRA 峰值学习率为 0.0003，商品行峰值学习率为 0.001。固定一个种子、四个 epoch，每轮计算完整 4,532 条验证交互的三枚 SID token 全词表 NLL，取最低者导出原生 Qwen 检查点。[监督训练配置](../config/industrial_sid_sft.json)
- 关联数据只来自训练分片。定向转移统计训练历史中的 SID 到该行下一 SID 的计数，按距末项的距离衰减，以训练期热门和总体重复率平滑。共购模型在训练用户与商品 SID 的二值矩阵上拟合 EASE，岭系数 50。推理时两个分支均只接收当前行的 SID 历史。分支分别从全目录给出 50 个候选，生成器使用与前次相同的原生 50 束解码。[EASE 原文](https://arxiv.org/abs/1905.03375)
- 用加权倒数排名融合三个列表，每路最多 50 个候选，最终交付 50 个。三个权重以 0.25 为步长且和为 1，共 15 种固定组合。以验证集真实商品 NDCG@10 选权重，同分依次比较真实商品 HR@10、生成器权重、转移权重。分别保留纯生成、最佳纯行为组合以及至少包含一个行为分支的最佳生成融合，再记录全局验证选择。固定这些配置后才打开本轮的测试预测。[融合配置](../config/industrial_hybrid.json)
- 每个请求只返回一个 SID 对应的一件真实商品，沿用之前的训练期频次规则处理同码，保留全部 4,533 个测试请求。SID 指标由作者原版计分器复核，真实商品和 SID 的差值使用 2,000 次按用户配对的 Bootstrap。官方测试集在上一轮已经测过，本轮只据验证集挑选参数。

## 正式训练与检查点

11 月 28 日的作业最后记录到第 225 步，首轮检查点尚未写入。以下结果来自 11 月 29 日在 RTX 4090 上从同一独立 SFT 权重完整重跑的一次实验，种子为 42。训练与逐轮验证用时 27.6 分钟，完成 1,136 次更新，GPU 张量峰值为 12.43 GiB。19,324,928 个参数参与优化，选中检查点的商品嵌入有 859,497 个标量发生变化。[训练清单、配置与权重 SHA-256](../results/industrial-sid-sft-training.json)

| 轮次 | 更新步 | 训练 SID NLL | 验证 SID NLL |
|---:|---:|---:|---:|
| 0 | 0 | — | 4.15159 |
| 1 | 284 | 3.31251 | 3.15084 |
| 2 | 568 | 2.48419 | 2.80308 |
| 3 | 852 | 2.14099 | **2.60998** |
| 4 | 1,136 | 1.82471 | 2.69125 |

第四轮训练 NLL 继续下降，验证 NLL 回升。按预定规则导出第 852 步的原生 Qwen 检查点至 `runs/industrial-sid-sft/best`。对目录中 560 个商品 token 的共享嵌入逐行归一化，156,520 对不同向量的余弦相似度中位数在原 SFT、新 SFT、作者权重上分别为 0.9084、0.2085、0.6140。这个诊断显示商品向量的相似程度发生了变化。训练提示、可训练层和商品行学习率同时改变，单项对推荐效果的贡献仍需独立消融才能判定。[嵌入统计和三个权重签名](../results/industrial-sid-embedding-audit.json)

以下代码可在项目根目录复算三个中位数。

```python
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from industrial import MODEL, load_catalog

torch.set_num_threads(2)
sids = sorted(set(load_catalog().values()))
for folder in (Path("runs/industrial-sft/best"), Path("runs/industrial-sid-sft/best"), MODEL):
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    codes = tokenizer(sids, add_special_tokens=False)["input_ids"]
    ids = torch.tensor(sorted({token for code in codes for token in code}))
    with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as weights:
        rows = weights.get_tensor("model.embed_tokens.weight").index_select(0, ids).float()
    rows = torch.nn.functional.normalize(rows, dim=1)
    i, j = torch.triu_indices(len(rows), len(rows), offset=1)
    print(folder, torch.quantile((rows @ rows.T)[i, j], 0.5).item())
```

## 验证集确定的融合权重

在 4,532 条验证交互上，从预先定义的 15 组权重中按真实商品 NDCG@10 选择。全局最优组合使用 50% 生成器、50% 定向转移、0% EASE。程序先保存验证预测的文件签名、权重对应的分支顺序和最终权重，再启动测试解码。[全部 15 组验证结果](../results/industrial-hybrid-selection.json) · [原生生成器验证结果](../results/industrial-sid-sft-valid.json) · [行为模型拟合清单](../results/industrial-neighborhood-fit.json)

| 验证方法 | 权重（生成 / 定向转移 / EASE） | 真实商品命中@10 | 商品 HR@10 | 商品 NDCG@10 |
|---|---|---:|---:|---:|
| 纯生成器 | 1 / 0 / 0 | 655 | 14.45% | 0.10884 |
| 定向转移 | 0 / 1 / 0 | 661 | 14.59% | 0.10966 |
| 生成与定向转移融合 | 0.5 / 0.5 / 0 | 717 | 15.82% | 0.11739 |

## 在 CPU 上单独验证行为模型

在 4,532 条验证交互中，236 次的目标商品出现在该请求的最近购买历史里。下表使用真实商品 ID 匹配，保留所有请求。定向转移比上一轮的一阶转移多命中 30 次，22 次净增来自重复购买。整体 NDCG@10 微降，历史外商品的命中增长也较小。[验证指标、分组分母和数据签名](../results/industrial-behavior-valid.json)

| 验证方法 | 商品命中@10 | HR@10 | NDCG@10 | 历史内命中（236 条） | 历史外命中（4,296 条） |
|---|---:|---:|---:|---:|---:|
| 热门商品 | 245 | 5.41% | 0.03860 | 97 | 148 |
| 一阶转移，按上一件商品的真实 ID | 631 | 13.92% | 0.11022 | 207 | 424 |
| 定向转移，按可见历史的 SID | 661 | 14.59% | 0.10966 | 229 | 432 |
| EASE，按可见历史的 SID | 457 | 10.08% | 0.06506 | 42 | 415 |

准备好固定版本的数据后，以下两条命令可复现整张表，只需 NumPy 和 filelock。定向转移和 EASE 的全验证集指标也已在 Atlas 独立计算并核对。

```bash
python industrial_hybrid.py fit
python industrial_hybrid.py validate-behavior
```

## 复现

先按原 SFT 文档与公开权重复测文档准备数据、原 SFT 检查点和两组参照预测。Atlas 运行环境为 PyTorch 2.7.1、Transformers 4.57.1、PEFT 0.20.0 和 NumPy。输出检查点保留标准 Qwen 结构，共享输入输出嵌入，推理继续使用原来的工业品评测入口。报告另按目标真实商品是否出现在该请求可见的最多 10 件历史商品中统计命中，以便解释转移分支的作用。[已有参照预测](../README.zh-CN.md) · [原 SFT 训练](industrial-sft.md)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
python -m pip install peft==0.20.0
python -m unittest -v tests.test_sid_sft tests.test_industrial_neighborhood
python train_sid_sft.py --smoke
python train_sid_sft.py --resume
python industrial_hybrid.py fit
python industrial.py run --split valid --model runs/industrial-sid-sft/best --isolate-validation --beams 50 --batch-size 8 --verify-upstream
python industrial_hybrid.py select
python industrial.py run --split test --model runs/industrial-sid-sft/best --beams 50 --batch-size 8 --verify-upstream
python industrial_hybrid.py test
```

训练每个 epoch 保存适配器、商品行、优化器和随机数状态，可以按 epoch 边界恢复。`runs/industrial-hybrid/selection.json` 记录 15 个验证结果和最终选择。测试程序核对训练矩阵、生成器、验证预测和选择记录的身份，再对照作者及独立 SFT 的历史预测。权重、训练矩阵和逐请求列表位于 `runs/` 下。
