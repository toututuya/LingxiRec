# OneRec 与 MiniOneRec 的商品码

OneRec 原论文把与行为分布对齐的多模态视频向量逐层量化，每层分配中心、从当前残差中减去中心，下一层再编码剩余误差。论文的均衡算法随机初始化中心，分配时限制簇容量，实验使用三层、每层 8,192 个中心。这是快手视频规模的设置。[原论文 §3.1、算法 1 与 §4](https://arxiv.org/html/2502.18965v1)

后续 OpenOneRec 的公开 tokenizer 存储逐层中心。训练端用 FAISS 欧氏 K-means，检索最近中心并更新残差。推理端用逐层最近中心编码，按层相加还原向量。公开脚本与论文的容量约束需要分别记录。[模型源码](https://github.com/Kuaishou-OneRec/OpenOneRec/blob/main/tokenizer/res_kmeans.py) · [训练入口](https://github.com/Kuaishou-OneRec/OpenOneRec/blob/main/tokenizer/train_res_kmeans.py)

| 参照实现 | 具体做法 |
| --- | --- |
| MiniOneRec FAISS RQ | 使用 ResidualQuantizer，最大 beam 为 1，显式解包各层码，另提供 Sinkhorn 均衡分配 |
| MiniOneRec 约束 K-means | 用簇容量上下界约束分配，每层拟合后从输入减去选中中心，报告残差误差 |
| MiniOneRec RQ-VAE | MLP 编码至潜空间，依次量化和减残差，将各层量化向量相加，MLP 解码器以重建与量化联合损失训练 |
| 本实验 | 直接量化 3,686 个商品的标题与描述文本向量。保留原始向量尺度，使用欧氏距离、D² 初始化和 Lloyd 均值更新。主码本预先固定为三层、每层 256 个中心 |

前三项的固定版本实现随项目归档。[FAISS RQ](../../vendor/minionerec/rq/rqkmeans_faiss.py) · [容量约束](../../vendor/minionerec/rq/rqkmeans_constrained.py) · [VAE](../../vendor/minionerec/rq/models/rqvae.py) · [残差量化器](../../vendor/minionerec/rq/models/rq.py)

作者将原始商品键转为整数，编码标题和描述，收集各进程的商品 ID 与向量对，按数值 ID 排序后堆叠输出。新工程据此建立显式行映射，再对照作者码表、解码目录和固定文件哈希。码表拟合只读取完整目录的文本向量，属于固定目录转导式实验。训练和验证保留原交互顺序。作者原生解码器和量化中心缺失时，另计算同一文本空间中固定作者分配的逐层均值重建误差，报告其实际定义。[作者嵌入导出](../../vendor/minionerec/rq/text2emb/amazon_text2emb.py) · [商品数据准备](../../lingxirec/data/prepare.py) · [原生成器](../../lingxirec/models/sid_adapter.py)
