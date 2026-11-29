# LingxiRec · Amazon Industrial 实验报告

这个分支研究一个检验生成式推荐结果时容易遗漏的问题。模型生成的是商品的语义 ID（SID），推荐列表交付的是具体商品。两件商品共享同一个 SID 时，作者的命中指标有可能高于真正找回目标商品的比例。

LingxiRec 以作者的 `0cbd94d` 代码快照为起点，保留许可证、原始说明和训练代码。作者实现了 RQ-VAE、Qwen 监督微调、GRPO 和基于商品目录的约束生成。我们在 2026-11-28 改造单卡推理，新增训练期热门与一阶商品转移对照、商品 ID 评测、预测与源行核对，以及对应测试。本次推理使用作者发布的 Industrial 检查点，模型基座为 Qwen2.5-1.5B-Instruct。[上游源码与历史](https://github.com/AkaliKong/MiniOneRec/tree/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) · [公开权重](https://huggingface.co/kkknight/MiniOneRec/tree/365a03fc6601ed36abd69cc9a0a59025a3d31cdc/Industrial_ckpt) · [Apache-2.0 代码许可证](../LICENSE)

本页记录作者公开检查点的复测。灵犀推荐随后从通用 Qwen 完成了单卡 SFT 和一轮 GRPO。三组模型在完全相同的请求上评测，真实商品 Top 10 命中分别为作者权重 633、独立 SFT 338、独立 SFT 加 GRPO 336。[独立训练、源码差异及配对对照](industrial-grpo.md)

第二轮实验让生成器直接学习推理时的下一商品提示，并新增训练期行为模型。同一批测试请求上，新纯生成器命中 642 次，验证集选出的生成器与定向转移等权融合命中 650 次，商品 NDCG@10 分别为 0.09921 和 0.10315。融合相对作者模型多命中 17 次，两项指标的用户配对差值区间均包含零。[第二轮训练、正式对照与分组结果](industrial-continuation.md)

## 作者公开检查点的完整测试结果

在 Atlas 的单张 RTX 5090 上跑完全部 4,533 个测试样本。生成阶段 567 个批次共 18 分 37 秒。作者原版 `calc.py` 与本分支在 K = 1、3、5、10、20、50 上的 SID 口径 HR、NDCG 均在其输出精度内一致。逐项扫描 226,650 个预测位置，无效 SID 和单次推荐列表内的重复 SID 均为 0。[完整指标、分片哈希及原版计分结果](../results/industrial-test.json)

| 方法与命中单位 | Top 1 命中 | Top 10 命中 | HR@10 | NDCG@10 | HR@50 |
|---|---:|---:|---:|---:|---:|
| MiniOneRec，作者 SID | 387 | 714 | 0.1575 | 0.1172 | 0.2444 |
| MiniOneRec，真实商品 | 314 | 633 | 0.1396 | 0.1003 | 0.2259 |
| 上一商品转移，真实商品 | 315 | 566 | 0.1249 | 0.0967 | 0.1809 |
| 训练集热门，真实商品 | 132 | 257 | 0.0567 | 0.0411 | 0.1187 |

论文表 1 的 Industrial 行报告 HR@10 **0.1586**、NDCG@10 **0.1167**。同用 SID 计分，本轮公开检查点分别为 **0.1575、0.1172**。作者表格保留四位小数，本轮与其相差约 −0.0011、+0.0005。[MiniOneRec 论文表 1](https://arxiv.org/html/2510.24431v1#S5.T1)

317 个测试样本的目标落在同码商品组。Top 10 中，714 次 SID 命中有 81 次在映射到单个商品后失去，剩下 633 次真实商品命中。按统一商品口径，模型比上一商品转移多命中 67 次，HR@10 高 1.48 个百分点。Top 1 两者分别命中 314 和 315 次，这次模型优势主要出现在更长的推荐列表。以上结果对应 Amazon 的下一商品预测，QilinRec V2 在 Qilin 多点击请求上的全库 Recall 使用另一套分母。

## GitHub 项目选择

| 作者项目 | 源码与数据 | 对本次实验的意义 |
|---|---|---|
| [AkaliKong/MiniOneRec](https://github.com/AkaliKong/MiniOneRec) | Amazon Industrial、Office 的划分、商品码表和各自的检查点。提供 RQ-VAE、SFT、GRPO 及原版计分器 | 选择 Industrial。可以在一张 GPU 上复跑完整测试，并在改造前后逐项核对 50 个生成结果 |
| [Kuaishou-OneRec/OpenOneRec](https://github.com/Kuaishou-OneRec/OpenOneRec) | 快手官方项目。包含 RecIF 数据、推荐任务模板、语义 ID 构建和 1.7B / 8B 模型 | 适合研究多任务与原生视频推荐。数据和模型各有自己的使用条款 |
| [wangshy31/OneRec-Think](https://github.com/wangshy31/OneRec-Think) | 在 Amazon Beauty 等数据上将商品语义 ID 与文本对齐，再训练推荐推理过程 | 适合把“引入显式推理是否有收益”作为单独研究问题 |

## 数据与评分

使用作者随仓库发布的 Amazon Reviews 2018 Industrial and Scientific。训练、验证、测试分别为 **36,259、4,532、4,533** 个下一商品预测样本。测试集含 **1,987** 个用户，每个样本只有一个目标。作者预处理代码按用户内交互时间构造最近最多 10 个商品的历史，再按目标时间全局排序，按 8:1:1 划分。发布的 CSV 省略时间戳，本次复用原划分，并逐行核对三个分片的历史与目标商品编码。[预处理代码](../vendor/minionerec/data/amazon18_data_process.py)

目录有 **3,686 个商品、3,670 个不同 SID**。15 个 SID 对应多个商品，涉及 31 个商品。生成使用完整目录约束、50 束确定性 beam search，允许推荐历史中交互过的商品，保留测试中的重复购买。每个样本都进入 HR 与 NDCG 的分母。

| 口径 | 如何生成或评分 |
|---|---|
| MiniOneRec，作者 SID | 目标 SID 第一次出现的位置计为命中，与作者 `calc.py` 按同一预测文件核对 |
| MiniOneRec，真实商品 | 每个生成 SID 返回一个具体商品。同码时选训练目标交互次数最多的商品，平票选数值 ID 较小者。按真实目标商品计分 |
| 训练集热门 | 按训练目标交互次数排序，平票规则相同，所有请求共享同一目录排名 |
| 上一商品转移 | 只统计训练样本中“历史最后一个商品 → 目标商品”的次数。优先推荐观察到的后继，平票按训练热门和 ID 排序，其余位置用热门补齐 |

真实商品口径保留生成次序和每个推荐位置。无效或重复输出计入诊断，后面的商品维持原有名次。测试目标只用于事后计分。生成输入沿用作者提示，包含历史商品的 SID。[生成入口](../vendor/minionerec/evaluate.py) · [约束解码](../vendor/minionerec/LogitProcessor.py) · [商品级评估与对照](../lingxirec/evaluation/ranking.py)

## 从新克隆复现

实测使用 RTX 5090 单卡、Python 3.12.13、PyTorch 2.7.1+cu128 和 Transformers 4.57.1。下面的 `python3.12` 应安装相应的 CUDA 版 PyTorch。`prepare_data.py` 从固定的上游提交获取交互分片、码表、物品信息和预计算向量，并逐文件核验 SHA-256。已有同版本缓存时，可使用 `python -m lingxirec prepare --source /path/to/data/Amazon`。数据写入 `data/Amazon/`，权重和逐行预测写入 `runs/`。[数据准备脚本](../lingxirec/data/prepare.py)

```bash
git clone https://github.com/toututuya/LingxiRec.git
cd LingxiRec
python3.12 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install transformers==4.57.1 accelerate==1.10.1 pandas==2.2.2 fire==0.7.1 huggingface-hub==0.36.2
python -m unittest -v tests.test_scoring tests.test_prepare_data
python -m lingxirec prepare
python -m lingxirec evaluate fetch
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -m lingxirec evaluate run --split test --batch-size 8 --verify-upstream
```

`run` 校验固定版本权重，生成完整预测并写出指标。已有预测可单独计分，再用作者原始脚本复核 SID 口径。

```bash
python -m lingxirec evaluate score --split test --out runs/industrial-test --verify-upstream
python vendor/minionerec/calc.py --path runs/industrial-test/predictions.json --item_path data/Amazon/info/Industrial_and_Scientific_5_2016-10-2018-11.txt
```

上游版本与单卡版本在相同 RTX 5090、同一权重、batch size 4、50 束下，分别生成验证集前 16 个样本。800 个候选的顺序逐项相同，两个预测文件的 SHA-256 均为 `d9945d1c4c422f0ad4709b194fcee29349d29754c2bb69a6bf1ea77bacab706f`。正式测试固定 batch size 8、seed 42、length penalty 0、max new tokens 256。权重文件的 SHA-256 为 `57531f3d80db89634368829980fbf077938e55a2c5c3f028d943e31e0bf86b55`。
