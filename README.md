# LingxiRec · 灵犀推荐

LingxiRec 在 Amazon Industrial 上复测 MiniOneRec 作者的公开检查点，并从通用 Qwen2.5-1.5B-Instruct 完成单卡全参数 SFT 和一轮 GRPO。三个检查点共用作者的数据划分、商品语义 ID（SID）码表、4,533 条测试交互和 50 束解码。

**单卡 SFT 的 Top 10 命中 338 个真实商品，一轮 GRPO 后为 336 个。** 两者均高于训练期热门，低于一阶商品转移和作者发布权重。相对 SFT，GRPO 的真实商品 HR@10 差值为 −0.044 个百分点，按用户配对的 95% 区间为 [−0.266, +0.172] 个百分点。NDCG@10 差值为 −0.00137，区间为 [−0.00229, −0.00051]。本项目保留 SFT 作为独立训练的 Top 10 检查点。[完整训练与测试对照](docs/industrial-grpo.md) · [用户配对统计](results/industrial-training-comparison.json)

| 方法 | SID 命中 | SID HR@10 | SID NDCG@10 | 真实商品命中 | 商品 HR@10 | 商品 NDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| 作者公开检查点 | 714 | 15.75% | 0.11720 | 633 | 13.96% | 0.10032 |
| 本次 SFT | 421 | 9.29% | 0.06848 | 338 | 7.46% | 0.05121 |
| 本次 SFT + GRPO | 420 | 9.27% | 0.06695 | 336 | 7.41% | 0.04983 |
| 一阶商品转移 | — | — | — | 566 | 12.49% | 0.09671 |
| 训练期热门 | — | — | — | 257 | 5.67% | 0.04112 |

3,686 件商品共享 3,670 个 SID。15 个 SID 各对应多件商品，我们在每组按训练期频次选一件具体商品。作者公开检查点 Top 10 的 714 次 SID 命中中，有 81 次映射到了同码的另一件商品。三个模型在六个截止位的 SID 指标均用作者原版 `calc.py` 复核。[公开检查点复测](README.zh-CN.md) · [评测代码](industrial.py) · [固定版本数据](prepare_data.py)

本项目基于 Xiaoyu Kong 等作者的 MiniOneRec。上游提供模型、SID 构建、SFT 与 GRPO 训练代码及原版计分器。此仓库以提交 `0cbd94d` 的代码快照为起点，数据与权重按固定版本另行获取。[上游原始说明](README.upstream.md) · [上游提交和完整历史](https://github.com/AkaliKong/MiniOneRec/commit/0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1) · [代码许可证](LICENSE)

第一轮 SFT 沿用作者的三个监督任务，使用 79,834 条样本，更新 15.44 亿个参数。GRPO 按每条训练交互的实际下一商品给奖励，在线采样 290,072 个候选，用 LoRA 更新最后一层 MLP 输出投影。两阶段均按验证集选检查点。[SFT 设计与源码差异](docs/industrial-sft.md) · [GRPO 训练和测试](docs/industrial-grpo.md)

第二轮从独立 SFT 检查点继续训练，并评估使用近期购买历史的行为模型。在同一批 4,532 条验证交互上，定向转移比一阶转移多命中 30 个真实商品，NDCG@10 从 0.11022 变为 0.10966。报告提供 CPU 复现命令、分组结果和生成器的验证选择规则。[第二轮实验报告](docs/industrial-continuation.md)
