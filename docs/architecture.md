# LingxiRec 的模型架构

生成器面对的是一个有限商品目录。它读取历史商品码，依次预测下一件商品码的三个 token。训练时判断每个 token 的概率，推理时判断整条码是否合法，评测时还要检查这条码最终指向哪件真实商品。[固定码表与数据准备](../lingxirec/data/prepare.py) · [正式推理入口](../lingxirec/evaluation/ranking.py)

## 1. 从购买记录得到语言模型的输入

以 `A → B → C` 表示按时间发生的三次购买。提示中把每件商品换成自己的三段语义码，并保留购买顺序。训练回答是下一件商品的三码、换行和 EOS。提示位置和批内补齐位置均屏蔽损失。训练、验证、测试使用 36,259、4,532、4,533 条交互，目录沿用上游发布的 Industrial 码表。[作者提示模板](../vendor/minionerec/data.py) · [训练数据校验](../lingxirec/data/packing.py)

```text
历史       商品 A 的 SID，商品 B 的 SID，商品 C 的 SID
目标序列   下一商品的第一段、第二段、第三段、换行、EOS
```

## 2. 哪些参数参与训练

```mermaid
flowchart TD
    Q["通用 Qwen2.5-1.5B-Instruct"] --> S["第一轮 SFT · 全参数训练"]
    S --> G["GRPO 对照 · 最后一层 MLP 投影"]
    S --> A["第二轮 SFT · 正式推理提示"]
    A --> M["28 层 LoRA + 560 行共享 SID 嵌入"]
    M --> E["合并为标准 Qwen 检查点"]
```

| 训练路径 | 输入、监督与选模 |
| --- | --- |
| 第一轮 SFT | 从通用 Qwen 出发，用 79,834 条样本学习「历史到下一 SID」「SID 和标题双向对齐」「历史到下一标题」。全参数更新，对回答位置计算全词表交叉熵 |
| GRPO 对照 | 从第一轮 SFT 出发，对每条训练交互采样 8 条合法 SID，根据该行真实目标计算命中与位置折扣奖励。用组内优势更新最后一层 MLP 输出投影的 LoRA，按验证损失选检查点 |
| 第二轮 SFT | 也从第一轮 SFT 出发，按服务提示专门训练下一 SID。28 个解码层中的注意力 Q/K/V/O 和 MLP gate/up/down 投影均加 rank 16、alpha 32 的 LoRA。连同 560 行 SID 嵌入，共有 19,324,928 个可训练参数 |

第二轮的 560 行 FP32 主参数在两处共享。历史 SID 进入模型时，用对应行作输入嵌入。预测下一 token 时，同一行又作为输出投影计算该 SID token 的 logit。其余词仍保留在全词表交叉熵的分母里。三个 SID token 权重各为 1，换行和 EOS 各为 0.25。四轮训练后按完整验证集的三 token 平均 NLL 选中第 3 轮、第 852 步，合并 LoRA 后用原生 Qwen 解码。[适配器与回答掩码](../lingxirec/models/sid_adapter.py) · [训练与导出](../lingxirec/training/sid_sft.py) · [逐轮记录](../results/industrial-sid-sft-training.json)

## 3. 如何只生成目录里有的商品

每次生成只允许扩展能在目录中继续匹配的前缀。举例说，如果目录里只出现过 `(a,b,c)` 和 `(a,b,d)`，束搜索走到 `(a,b)` 时，第三步能选 `c` 或 `d`。正式测试先算全词表对数概率，再屏蔽非法后继，换行与 EOS 也计入束分数。生成器保留 50 个不同的候选 SID。[约束处理器](../vendor/minionerec/LogitProcessor.py) · [确定性束搜索](../vendor/minionerec/evaluate.py)

第二路从训练交互估计历史 SID 到下一 SID 的定向转移概率。历史中同一 SID 只取最近一次，按距序列末尾的距离加权，权重为 `0.7 ** 距离`。重复购买和热门先验平滑稀疏转移。EASE 作为第三路参与了验证选择，最终权重为零。[行为模型与 RRF](../lingxirec/models/neighborhood.py) · [融合配置](../configs/industrial_hybrid.json)

生成与转移各给出前 50 个 SID。对各路返回的 SID 累加 `通道权重 / (10 + 该路名次)`，保留融合前 50。4,532 条验证交互中以真实商品 NDCG@10 从 15 种组合选出生成、转移各 50%。测试只读取该次冻结选择。[权重选择](../lingxirec/evaluation/hybrid.py) · [验证记录](../results/industrial-hybrid-selection.json)

## 4. 为什么 SID 命中数大于商品命中数

假设两个商品 17、42 共用一个 SID，而 17 的训练购买频次更高。一次请求的真实目标是 42，模型把这个 SID 排第 2。按码评测，目标在前 10。交付具体商品时系统会选择 17，因此这次请求的商品命中为 0。相同训练频次按数值商品 ID 升序决定。这个例子使用示意编号。

正式测试中，融合方案有 729 次 SID 命中、650 次真实商品命中。两者相差的 79 次在映射时落到了同码的其他商品。HR@10 是 4,533 个单目标请求中的命中比例，NDCG@10 还会按命中位置折扣。六个截止位的 SID 指标均与作者原版计分器核对。[商品计分与去重](../lingxirec/evaluation/ranking.py) · [测试结果](../results/industrial-hybrid-test.json)

## 验证代码

在仓库根目录运行 `ruff check .`、`ruff format --check .`，范围由项目配置指定，覆盖 LingxiRec 的 Industrial 训练、融合、评测及对应测试。模型测试使用微型 Qwen，在实际反传后比较适配器和合并导出模型的 logits，同时检查输入输出嵌入仍共享权重。[Ruff 范围](../ruff.toml) · [模型与回答掩码测试](../tests/test_sid_sft.py)
