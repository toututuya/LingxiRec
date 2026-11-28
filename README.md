# LingxiRec · 灵犀推荐

多个商品可以共享一个语义 ID（SID）。LingxiRec 研究生成式推荐命中一个 SID 时，最终交付的列表能找回多少件真实商品。

我们在 Amazon Industrial 的 4,533 个测试样本上运行作者发布的 Qwen2.5-1.5B 检查点，并用商品 ID 重新计分。模型在 Top 10 找回 633 个目标商品，一阶商品转移和训练期热门分别找回 566 和 257 个。[实验报告与复现命令](https://github.com/toututuya/LingxiRec/blob/codex/amazon-industrial/README.zh-CN.md) · [逐截止位指标](https://github.com/toututuya/LingxiRec/blob/codex/amazon-industrial/results/industrial-test.json)

实验代码在 `codex/amazon-industrial` 分支，包含单卡约束解码、训练期对照、数据准备和语义 ID 与商品 ID 双口径计分。[打开实验分支](https://github.com/toututuya/LingxiRec/tree/codex/amazon-industrial)

本项目基于 Xiaoyu Kong 等作者的 MiniOneRec。上游提供模型、SID 构建、SFT 与 GRPO 训练代码及原版计分器。此仓库以提交 `0cbd94d` 的代码快照为起点，数据与权重按固定版本另行获取。[上游原始说明](README.upstream.md) · [上游提交和完整历史](https://github.com/AkaliKong/MiniOneRec/commit/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) · [代码许可证](LICENSE)
