# LingxiRec 架构插图

[首页原图](lingxirec.png)展示最终推理的两条路径。左侧三个色块表示商品 SID 的三个位置。训练分支和损失见[模型架构](../architecture.md)。本图用内置 ImageGen 生成，布局参考 RedNoob 的模型图。[RedNoob 的模型图](https://github.com/Imiloin/RedNoob/blob/main/README.assets/model.svg)

<details>
<summary>生成提示词</summary>

Architecture infographic for a Chinese GitHub README. Wide landscape, bright white canvas, crisp vector-like outlines, restrained blue, teal and amber, generous whitespace, legible arrows and large modern type. Original scientific figure titled “LingxiRec”. Use a fork and join layout. At left “历史商品 SID” branches into TWO independent horizontal lanes. Upper lane: “Qwen2.5-1.5B” with a small inset “LoRA + SID 词嵌入”, then “约束束搜索” with “Top 50 SID”. Lower lane: “定向转移” with “训练集购买记录”, then its own “Top 50 SID”. Join the two ranked lists at “加权 RRF” with “50% + 50%”. Continue horizontally to “SID 映射” then “商品 Top 10”. Use an ordered strip of three colored token tiles and a small ranked-product list as functional glyphs. Keep the two lanes aligned, separate until RRF, and arrowheads unambiguous. Typeset only the specified labels, exactly. No invented model, branding, badges, extra annotation or decorative border.

</details>

<details>
<summary>定稿时的构图调整</summary>

Edit this LingxiRec architecture infographic only to fix framing and labeling. Center the entire flow both horizontally and vertically on white with a clear outer margin on ALL FOUR sides. Add one legible centered title “LingxiRec” fully inside the top margin, leave room below it, and balance the whitespace at the bottom. Keep the complete two-lane flow, every arrow, all module names, the exact numerical weights and cutoff values. In the history box replace the illustrative text “S101”, “S203”, “S309” with three colored tiles labeled just “a”, “b”, “c”, indicating positions in an illustrative semantic ID. Preserve the sharp blue/teal/amber style and the Chinese labels. Wide landscape approximately 2.4:1. No clipping, truncated characters or stray marks near edges.

</details>
