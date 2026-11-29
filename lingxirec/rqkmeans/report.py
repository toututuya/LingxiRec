"""Publish aggregate experiment tables and validation curves from verified, completed local run files."""

import argparse
import csv
import json

import numpy as np

from lingxirec.paths import ROOT
from lingxirec.rqkmeans.quantize import ART, RESULTS
from lingxirec.rqkmeans.sft import write_history

DOCS = ROOT / "docs/rqkmeans"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def markdown(path, text):
    path.write_text(text.strip() + "\n", encoding="utf8")


def iterations():
    records = []
    for size in (64, 128, 256):
        for level in (1, 2, 3, 4):
            if level == 4 and size != 256:
                continue
            folder = ART / "ablations/four_level" if level == 4 else ART / f"codebooks/k{size}"
            data = read(folder / f"level_{level}.json")
            for init in data["initializations"]:
                for iteration in init["trace"]:
                    records.append(
                        {
                            "size": size,
                            "level": level,
                            "restart": init["restart"],
                            "selected": init["restart"] == data["winning_restart"],
                            **iteration,
                        }
                    )
    write_history(RESULTS / "kmeans_iterations.csv", records)


def loss_and_ranking(history):
    decreases = [(a, b) for a, b in zip(history, history[1:]) if b["train_loss"] < a["train_loss"]]
    discordant = [(a, b) for a, b in decreases if b["product_ndcg10"] <= a["product_ndcg10"]]
    text = (
        f"相邻两轮中训练损失下降 {len(decreases)} 次，其中验证商品 NDCG@10 持平或下降 {len(discordant)} 次。"
    )
    if discordant:
        a, b = discordant[0]
        text += f"第 {a['epoch']} 到 {b['epoch']} 轮的损失从 {a['train_loss']:.4f} 降至 {b['train_loss']:.4f}，NDCG@10 从 {a['product_ndcg10']:.5f} 变为 {b['product_ndcg10']:.5f}。"
    return text


def sft_report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = RESULTS / "sft"
    summaries = [read(path) for path in sorted(directory.glob("seed_*.json"))]
    if not summaries:
        raise ValueError("Complete a formal validation-selected SFT run before generating learning curves")
    history = [row for summary in summaries for row in summary["history"]]
    write_history(directory / "training_history.csv", history)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    columns = [
        ("train_loss", "Training response NLL"),
        ("sid_nll", "Validation SID token NLL"),
        ("product_hr10", "Validation product HR@10"),
        ("product_ndcg10", "Validation product NDCG@10"),
    ]
    for ax, (column, title) in zip(axes.flat, columns, strict=True):
        for summary in summaries:
            rows = summary["history"]
            ax.plot(
                [r["epoch"] for r in rows],
                [r[column] for r in rows],
                marker="o",
                label=f"Seed {summary['seed']}",
            )
            best = summary["selected"]
            ax.scatter(best["epoch"], best[column], s=95, marker="*", color="black", zorder=5)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(axis="y", alpha=0.25)
        ax.set_xticks(sorted({r["epoch"] for r in history}))
    axes[0, 0].legend(frameon=False)
    fig.suptitle("LingxiRec · RQ semantic IDs with explicit collision suffix")
    fig.savefig(directory / "convergence.png", dpi=160)
    plt.close(fig)
    table = [
        "| Seed | 已完成轮数 | 停止原因 | 最佳轮 | 验证 SID NLL | 商品命中@10 | 商品 HR@10 | 商品 NDCG@10 |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    peaks = [
        "| Seed | 最低 SID NLL（轮） | 最高商品 HR@10（轮） | 最高商品 NDCG@10（轮） |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for summary in summaries:
        rows = summary["history"]
        nll = min(rows, key=lambda r: r["sid_nll"])
        hr = max(rows, key=lambda r: r["product_hr10"])
        ndcg = max(rows, key=lambda r: r["product_ndcg10"])
        peaks.append(
            f"| {summary['seed']} | {nll['sid_nll']:.5f}（{nll['epoch']}） | {hr['product_hr10']:.2%}（{hr['epoch']}） | {ndcg['product_ndcg10']:.5f}（{ndcg['epoch']}） |"
        )
        b = summary["selected"]
        stop = "验证耐心耗尽" if summary["stop"] == "patience" else "达到轮数上限"
        table.append(
            f"| {summary['seed']} | {len(summary['history'])} | {stop} | {b['epoch']} | {b['sid_nll']:.5f} | {b['product_hits10']} | {b['product_hr10']:.2%} | {b['product_ndcg10']:.5f} |"
        )
    note = "已完成 " + str(len(summaries)) + " 个正式训练种子。"
    if len(summaries) > 1:
        for key, label in [
            ("sid_nll", "SID NLL"),
            ("product_hr10", "商品 HR@10"),
            ("product_ndcg10", "商品 NDCG@10"),
        ]:
            vals = [s["selected"][key] for s in summaries]
            note += f"各自选中轮的 {label} 为 {np.mean(vals):.5f} ± {np.std(vals, ddof=1):.5f}（均值 ± 样本标准差）。"
    else:
        note += "训练种子方差仍未知。"
        capacity_path = directory / "seed_availability.json"
        if capacity_path.exists():
            capacity = read(capacity_path)
            if capacity["additional_seeds"] == "deferred":
                samples = capacity["after_official_evaluation"]
                load_text = "、".join(
                    f"{gpu['device'].replace('NVIDIA GeForce ', '')} {np.median([x['gpus'][i]['utilization_pct'] for x in samples]):.0f}%"
                    for i, gpu in enumerate(samples[0]["gpus"])
                )
                note += f"本项目释放两张卡时，正式评测结束后的采样显示其他作业的 GPU 利用率中位数为 {load_text}。本轮将共享计算资源用于主种子、GRPO 和完整测试，附加种子 43、44 延后。（详见种子可用性记录）"

    text = "\n".join(table) + "\n\n" + note + "\n\n各验证指标各自达到极值的轮次如下。\n\n" + "\n".join(peaks)
    markdown(
        directory / "summary.md",
        "# 新 SID 的多轮监督训练\n\n"
        + text
        + "\n\n[逐轮数据](training_history.csv) · [学习曲线](convergence.png)",
    )
    s = next(x for x in summaries if x["seed"] == 42)
    best = s["selected"]
    last = s["history"][-1]
    doc = f"""# 监督训练怎样选择模型

SFT 使用三层 RQ 语义码加组内消歧序号。通用 Qwen2.5-1.5B-Instruct 加入 791 个新 token，重新初始化这些 token 的共享输入输出行。LoRA 作用于全部解码层的注意力和 MLP 投影，秩 16、alpha 32、dropout 0.05。骨干以 BF16 前向，适配参数、可训练商品行与 AdamW 状态以 FP32 更新。梯度检查点开启，微批次 8，每次更新最多 128 条样本。尾批保留全部样本。每个有效批次按监督的响应 token 总数归一化损失。

每轮混合 36,259 条历史到下一商品任务及 7,372 条标题双向对齐任务。提示部分不计损失，响应包括 SID 或标题，以及换行、EOS。验证 SID NLL 只计四个商品 token，单独保留前三个语义 token 的 NLL。验证集全部 4,532 个购买请求都做宽度 50 的约束生成，先在全词表计算对数概率，再筛选目录中的合法孩子，并计入换行和 EOS 的得分。导出的原生模型与训练模型共享同一套 SID 输入输出权重。

{text}

Seed 42 在第 {best["epoch"]} 轮取得最佳验证商品 NDCG@10。该轮训练损失为 {best["train_loss"]:.5f}，最后一轮为 {last["train_loss"]:.5f}，对应验证商品 NDCG@10 分别为 {best["product_ndcg10"]:.5f}、{last["product_ndcg10"]:.5f}。{loss_and_ranking(s["history"])}模型按验证商品 NDCG@10、商品 HR@10、较低 SID NLL 的顺序选择。连续三轮累计未达到 0.0001 的验证 NDCG 改善时停止，最多十二轮。每 50 次更新及验证前保存优化器、调度器和随机状态，每轮额外保留完整恢复点。曲线上的黑星标出实际选择的轮次。训练与验证耗时包含本次共享 GPU 上的资源竞争。

![逐轮训练损失及完整验证集指标](../../results/rqkmeans/sft/convergence.png)

[每轮 NLL、梯度范数、学习率、耗时与商品指标](../../results/rqkmeans/sft/training_history.csv) · [种子 42 汇总和模型哈希](../../results/rqkmeans/sft/seed_42.json)
"""
    audit_path = directory / "export_audit_seed_42.json"
    if audit_path.exists():
        audit = read(audit_path)
        doc += f"\n从八条固定验证请求比较未合并适配器和实际存盘部署模型，{audit['answer_positions']} 个响应位置的全词表 logits 平均绝对差为 {audit['logit_mean_abs']:.5f}，最大绝对差为 {audit['logit_max_abs']:.5f}，Top-1 一致率为 {audit['top1_agreement']:.2%}。部署后的输入输出 SID 行逐元素一致。此项对照使用 {audit['device']} 上的 BF16 前向。[实测文件](../../results/rqkmeans/sft/export_audit_seed_42.json)\n"
    recovery_path = directory / "recovery_seed_42.json"
    if recovery_path.exists():
        incident = read(recovery_path)
        doc += f"\nSeed 42 在第 {incident['epoch']} 轮遇到进程段错误。核验参数、优化器和随机状态后，从已落盘的全局第 {incident['global_optimizer_updates']:,} 次更新恢复，继续处理本轮第 {incident['next_update_in_epoch']} 个批次。前五轮验证记录保留，恢复时沿用原训练配置与同一张显卡。退出的底层原因未能从账户可读日志确定。[真实断点指纹](../../results/rqkmeans/sft/recovery_seed_42.json)\n"
    markdown(DOCS / "sft_convergence.md", doc)


def grpo_report():
    s = read(RESULTS / "grpo/seed_42.json")
    parent = read(RESULTS / "sft/seed_42.json")["selected"]
    rows = [
        "| 轮次 | 采样 SID | 命中采样 | 有效组 / 请求 | 平均奖励 | KL | 策略损失 | 验证 SID NLL | 商品 HR@10 | 商品 NDCG@10 |",
        "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in s["history"]:
        rows.append(
            f"| {r['epoch']} | {r['completions']:,} | {r['sample_hits']:,} | {r['active_groups']:,} / {r['prompts']:,}（{r['active_fraction']:.2%}） | {r['mean_reward']:.6f} | {r['mean_kl']:.6f} | {r['mean_policy_loss']:.6f} | {r['sid_nll']:.5f} | {r['product_hr10']:.2%} | {r['product_ndcg10']:.5f} |"
        )
    best = s["selected"]
    total = sum(r["prompts"] for r in s["history"])
    active = sum(r["active_groups"] for r in s["history"])
    breakdown = (
        "。".join(
            f"第 {r['epoch']} 轮有 {r['prompts'] - r['groups_with_hit']:,} 组八次都未命中，另有 {r['groups_with_hit'] - r['active_groups']:,} 组八次全中"
            for r in s["history"]
        )
        + "。"
    )
    first, last = s["history"][0], s["history"][-1]
    rates = f"从首轮到末轮，采样命中率由 {first['sample_hits'] / first['completions']:.2%} 变为 {last['sample_hits'] / last['completions']:.2%}，有效组占比由 {first['active_fraction']:.2%} 变为 {last['active_fraction']:.2%}。"

    text = f"""# GRPO 的奖励覆盖与验证效果

父模型为 seed 42 的第 {parent["epoch"]} 轮 SFT。冻结参考模型，每个训练请求在线按目录 trie 采样八个完整 SID。奖励只与该行目标比较。命中项得 1，组里有命中时按 rollout 策略概率排序给其余项施加折扣惩罚，整组都未命中时奖励为零。同组奖励减去均值、除以标准差，形成优势。每组样本用于两次裁剪策略更新，并计算当前策略对冻结 SFT 在合法 token 上的精确 KL。只训练最后一个解码层 MLP 下投影的 LoRA 参数。

{chr(10).join(rows)}

{total:,} 个训练请求组中有 {active:,} 个具有非零奖励差异（{active / total:.2%}）。这些组可以提供目标相关的相对偏好梯度。{breakdown}全中和全未中都会使组内奖励方差为零。{rates}验证商品 NDCG@10 从父模型的 {parent["product_ndcg10"]:.5f} 到最佳 GRPO 第 {best["epoch"]} 轮的 {best["product_ndcg10"]:.5f}，差值为 {best["product_ndcg10"] - parent["product_ndcg10"]:+.5f}。依照训练前确定的 0.0001 改善门槛，最终选择 {s["selected_stage"].upper()}。这一轮只采用表中所述奖励函数。

[偏好训练逐轮统计](../../results/rqkmeans/grpo/seed_42_history.csv) · [参考模型和导出哈希](../../results/rqkmeans/grpo/seed_42.json)
"""
    markdown(DOCS / "grpo_analysis.md", text)
    markdown(
        RESULTS / "grpo/summary.md",
        "# GRPO 验证结果\n\n"
        + "\n".join(rows)
        + "\n\n[奖励和选模分析](../../.."
        + "/docs/rqkmeans/grpo_analysis.md)",
    )


def final_report():
    with (RESULTS / "final_comparison.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    with (RESULTS / "decoder_comparison.csv").open(encoding="utf8", newline="") as f:
        replay = list(csv.DictReader(f))
    parity = (
        "。".join(
            f"{r['model']} 的历史商品命中@10 为 {r['legacy_product_hits10']}，统一解码得到 {r['common_product_hits10']}，前十候选集合平均重叠率 {float(r['mean_top10_overlap']):.2%}"
            for r in replay
        )
        + "。"
    )
    names = [
        "训练热门",
        "一阶商品转移",
        "MiniOneRec 作者检查点",
        "LingxiRec 原 SID 最佳 SFT",
        "新 SID 消歧版 SFT",
        "新 SID 消歧版 SFT + GRPO",
    ]
    table = [
        "| 模型 | SID 命中@10 | 商品命中@10 | 商品 HR@10 | 商品 NDCG@10 | 商品 MRR@10 | 目录覆盖@50 | 碰撞损失@10 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, r in zip(names, rows, strict=True):
        table.append(
            f"| {name} | {r['sid_hits10']} | {r['product_hits10']} | {float(r['product_hr10']):.2%} | {float(r['product_ndcg10']):.5f} | {float(r['product_mrr10']):.5f} | {float(r['catalog_coverage_at50']):.2%} | {r['collision_misses10']} |"
        )
    table = "\n".join(table)
    selected = read(RESULTS / "frozen_design.json")["model_selection"]
    sft = read(RESULTS / "sft/seed_42.json")
    grpo = read(RESULTS / "grpo/seed_42.json")
    d = int(rows[4]["product_hits10"]) - int(rows[3]["product_hits10"])
    text = f"""# 从商品文本到下一件购买商品

三层 256 中心的 RQ-KMeans 降低了商品向量的重建误差，也使 1,422 件商品与其他商品共享 SID。这个主实验在语言模型训练前停止。单独评估了第四层量化，又评估了以第四个 token 区分同码商品的方案。下表两项新模型均使用显式消歧版本，从通用 Qwen 开始训练。跨方案比较同时涉及商品码、可训练行和训练流程，不能仅归因于量化器。

{table}

所有模型共享原始 4,533 个测试请求，每个请求只有一个真实目标。商品热度、转移概率及同码代表均只从训练交互统计。商品原生基线直接输出商品，其 SID 指标由相同 50 个商品槽投影得到，这两行的碰撞差值来自该投影。生成模型输出 50 个不同合法 SID，每码按训练频次解出一件商品。碰撞损失为同一截断上 SID 命中而商品未命中的请求数。覆盖率统计全测试集 Top 50 去重商品数除以 3,686。[全部 cutoff、命中数、排名和覆盖率](../../results/rqkmeans/final_comparison.csv)

四个生成模型都使用同一套 BF16 SDPA 前向、完整词表归一化、trie、50 路束搜索和换行/EOS 计分。历史预测另按原请求和 SHA-256 核验。{parity}[历史与统一解码的逐模型对照](../../results/rqkmeans/decoder_comparison.csv)

## 实验回答了什么

| 问题 | 观测结果 |
| --- | --- |
| 碰撞是否降低 | 作者码表 31 件商品同码，三层主实验 1,422 件，真正第四层仍有 981 件。显式编号后商品一一对应 |
| 中心使用是否均衡 | 主实验每层 256 个中心都被使用。第三层最大簇有 957 件商品，簇大小变异系数达 5.73，作者第三层为 0.63 |
| 文本重建误差是否下降 | 同一文本空间的固定分配三层 MSE 从作者分配的 0.39922 降到 0.21893。作者原生解码 MSE 未知 |
| 商品 HR@10 是否提高 | 新消歧版 SFT 对比原 SID 最佳 SFT 为 {rows[4]["product_hits10"]} 对 {rows[3]["product_hits10"]}，差 {d:+d} 次。三层主实验在训练前触发停止条件 |
| 深度有什么作用 | 相同训练期转移模型中，256 中心从两层、三层到四层的验证商品命中@10 为 421、502、531 |
| 码本大小有什么作用 | 三层 64、128、256 中心的同一转移对照分别为 434、463、502 次商品命中。各大小没有逐个重新训练 Qwen |
| 多轮 SFT 怎样停止 | seed 42 实际完成 {len(sft["history"])} 轮，按完整验证商品 NDCG@10 选第 {sft["selected"]["epoch"]} 轮。停止原因见逐轮报告 |
| GRPO 是否有额外收益 | 最佳验证商品 NDCG@10 由 {sft["selected"]["product_ndcg10"]:.5f} 变为 {grpo["selected"]["product_ndcg10"]:.5f}，冻结选择为 {selected.upper()} |
| 损失能否替代商品指标 | {loss_and_ranking(sft["history"])}每轮使用商品排名选模 |

全目录商品文本参与无监督量化和标题对齐，属于固定目录上的转导式实验。原始交互划分用于所有方法，测试分母保持完整。本公开测试集此前参与 LingxiRec 的开发诊断，此表是固定公开测试集上的开发评估。[冻结的检查点与选择](../../results/rqkmeans/frozen_design.json)

[上游方法](upstream_research.md) · [量化与碰撞](sid_construction.md) · [监督训练曲线](sft_convergence.md) · [偏好训练](grpo_analysis.md)
"""
    markdown(DOCS / "final_report.md", text)
    markdown(
        RESULTS / "summary.md",
        "# Amazon Industrial 新 SID 实验\n\n"
        + table
        + "\n\n[完整报告](../../docs/rqkmeans/final_report.md) · [全部指标](final_comparison.csv)",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("quantization", "sft", "grpo", "all"))
    stage = p.parse_args().stage
    if stage in ("quantization", "all"):
        iterations()
    if stage in ("sft", "all"):
        sft_report()
    if stage in ("grpo", "all"):
        grpo_report()
    if stage == "all":
        final_report()
