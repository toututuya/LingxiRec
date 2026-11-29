# 复现新 SID 实验

从仓库根目录执行。正式运行采用 Python 3.12、PyTorch 2.7.1、Transformers 4.57.1，以及一张支持 BF16 的 GPU。使用前先按机器状态选择空闲 GPU。量化使用 FP64，SFT 和 GRPO 使用 BF16 骨干。已有本地资产时可设置 `HF_HUB_OFFLINE=1`。[依赖](../../requirements.txt) · [冻结训练配置](../../configs/rqkmeans.json)

```bash
python -m pip install -r requirements.txt
python -m lingxirec prepare
python -c "from lingxirec.data.packing import fetch_base; fetch_base()"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
python -m lingxirec.rqkmeans.quantize --device cuda
python -m lingxirec.rqkmeans.collisions --device cuda
python -m lingxirec.rqkmeans.compare ablation
python -m lingxirec.rqkmeans.report quantization
python -m lingxirec.rqkmeans.dataset
python -m unittest discover -s tests
```

前三层正式码表写入 `artifacts/rqkmeans/item_to_sid.json`，每层中心、全部初始化的收敛记录和重建残差保存在同一目录。两个第四 token 实验分别写入 `ablations/four_level`、`ablations/collision_suffix`。下游映射哈希由 `downstream_design.json` 固定。训练和验证读取各自原始商品 ID 重建历史和目标。

```bash
python -m lingxirec.rqkmeans.sft --seed 42 --smoke
python -m lingxirec.rqkmeans.sft --seed 42
python -m lingxirec.rqkmeans.export_audit --seed 42 --device cpu
python -m lingxirec.rqkmeans.report sft
python -m lingxirec.rqkmeans.grpo --seed 42
python -m lingxirec.rqkmeans.rollout_audit
python -m lingxirec.rqkmeans.report grpo
```

候选生成诊断固定 seed 42 的 SFT 权重，在同样的 1,024 条训练交互上交叉比较独立采样和作者式束采样，每组 8 或 16 个商品，记录每组不同商品数和奖惩有差异的请求比例。

正式测试预先指定 seed 42 的 SFT 及其 GRPO 分支。其他种子复用相同码表、样本、优化器配置和验证选模规则，用于估计训练随机性。资源允许时依次执行 `python -m lingxirec.rqkmeans.sft --seed 43`、`python -m lingxirec.rqkmeans.sft --seed 44`，然后重新运行报告命令聚合验证结果。

中断后重新执行相同命令会恢复最新的模型、优化器、调度器与随机状态。两项训练都在每 50 个批次以及验证前保存进度，并按轮保存检查点。训练、验证、导出与逐请求预测均位于 `runs/rqkmeans/`。测试前，评测命令会核验两项正式检查点及其父子关系，写入冻结选择，再打开测试交互。四个生成模型都用同一个解码器重新生成 50 路结果。另对工作区中作者与原 LingxiRec 最佳 SFT 的既有预测核验哈希、请求身份、历史计分，报告前十集合重叠率与命中差异。如果在新工作区复现，须先依照原实验步骤生成这两份预测。[作者检查点](../author-checkpoint.md) · [原 SID 最佳 SFT](../industrial-continuation.md)

```bash
python -m lingxirec.rqkmeans.compare final --seed 42
python -m lingxirec.rqkmeans.report all
```

`results/rqkmeans/` 只导出聚类统计、聚合指标及学习曲线。原始数据、逐请求结果、中心、残差、模型与优化器检查点保存在实验机器。目录中的商品标题均来自固定目录，完整交互分母为训练 36,259、验证 4,532、测试 4,533。

## 单种子束采样 GRPO

本轮以已导出的 seed 42、第 4 轮 SFT 为父模型，使用与主实验相同的商品目录、交互划分和 50 束评估。首次执行前，须完成上文的 SFT 和原正式评估，保留已经核验的 SFT 测试预测。选择一张支持 BF16 的 GPU 后执行以下命令。[固定训练方案](beam_grpo_design.md)

```bash
python -m lingxirec.rqkmeans.beam_grpo_eval baseline
python -m lingxirec.rqkmeans.beam_grpo --smoke
python -m lingxirec.rqkmeans.beam_grpo
python -m lingxirec.rqkmeans.beam_grpo_eval final
```

第三条命令从最近一次训练断点恢复 LoRA 参数、优化器、调度器及 CPU/CUDA 随机状态。每个验证点另外保留适配器和完整商品排名。第四条命令冻结验证选择、核对原 SFT 测试预测的指纹，再对新 RL 权重生成一次完整测试排名。训练资产位于 `runs/rqkmeans/beam_grpo/seed_42/`，公开的汇总数据位于 `results/rqkmeans/beam_grpo/`。
