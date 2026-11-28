# LingxiRec · 灵犀推荐

多个商品可以共享一个语义 ID（SID）。LingxiRec 研究生成式推荐命中一个 SID 时，最终交付的列表能找回多少件真实商品。

我们在 Amazon Industrial 的 4,533 个测试样本上运行作者发布的 Qwen2.5-1.5B 检查点，并用商品 ID 重新计分。模型在 Top 10 找回 633 个目标商品，一阶商品转移和训练期热门分别找回 566 和 257 个。[实验报告与复现命令](README.zh-CN.md) · [逐截止位指标](results/industrial-test.json)

| Top 10 结果 | 命中样本 | HR@10 | NDCG@10 |
|---|---:|---:|---:|
| 模型输出，按作者语义 ID 计分 | 714 | 0.1575 | 0.1172 |
| 同一模型输出，按真实商品计分 | 633 | 0.1396 | 0.1003 |
| 一阶商品转移，按真实商品计分 | 566 | 0.1249 | 0.0967 |
| 训练期热门，按真实商品计分 | 257 | 0.0567 | 0.0411 |

模型每次从全目录生成 50 个语义 ID。目录中有 15 个语义 ID 由多件商品共用。我们按训练期热度为每个 ID 选一件商品，再与该样本中用户交互的下一件商品核对。Top 10 中有 81 次猜中了语义 ID，却选中了同码的另一件商品。[评测代码](industrial.py) · [约束解码](LogitProcessor.py) · [准备固定版本数据](prepare_data.py)

本项目基于 Xiaoyu Kong 等作者的 MiniOneRec。上游提供模型、SID 构建、SFT 与 GRPO 训练代码及原版计分器。此仓库以提交 `0cbd94d` 的代码快照为起点，数据与权重按固定版本另行获取。[上游原始说明](README.upstream.md) · [上游提交和完整历史](https://github.com/AkaliKong/MiniOneRec/commit/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) · [代码许可证](LICENSE)

独立训练入口可从通用 Qwen2.5-1.5B-Instruct 开始，在 79,834 条监督样本上微调全部参数，并用同一套商品级指标对照作者权重。[训练设计与复现命令](docs/industrial-sft.md)
