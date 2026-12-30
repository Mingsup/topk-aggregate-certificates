# Top-k 聚合的最小证书

**单侧下界、精确值与有界误差**

Mingrui Li · 研究草稿 · 2026 年 12 月 28 日

[英文论文](paper/main.pdf) · [近似算法证明稿](paper/group_rounding.pdf) · [证书复用补充说明](paper/reuse_note.pdf) · [主文源码](paper/main.tex) · [核验记录](REVIEW.zh.md) · [English](README.md)

**相关预印本** · [每条边至多有两种高度时的 UFP-cover 2 倍近似](https://arxiv.org/abs/2612.46229v1) · [PDF](paper/ufp-cover/ufp-cover-two-heights-per-edge.pdf) · [LaTeX 源码](paper/ufp-cover/ufp-cover-two-heights-per-edge.tex) · [BibTeX](paper/ufp-cover/citation.bib)

三种权重不等距时，寻找证明总值**恰好等于真值**的最低成本方案可以在多项式时间完成。把要求放宽为**至少达到同一个真值**，寻找最低成本方案却是 NP 难的。

每次查询揭示一个精确分数，其他分数在各自区间内独立变化，同分时下标小的优先。已知实际分数后回看，要让所有可能的 Top-k 的总权重满足一个下界、精确等于真值，或落在指定区间内，最少要付出多少查询成本？

## 路径覆盖预印本

Mingrui Li · [arXiv:2612.46229v1](https://arxiv.org/abs/2612.46229v1) [cs.DS] · 2026 年 12 月 29 日 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

这篇独立预印本把[近似算法证明稿](paper/group_rounding.pdf)的引理 1 用于带权路径覆盖。对任意固定正整数 p，只要每条边上至多出现 p 种任务高度，就有确定性多项式时间 p 倍近似算法。取 p = 2 时，每条边上的两种高度可以不同，整条路径的高度种类数没有上限。

[v1 目录](paper/ufp-cover/)保存了 arXiv 公开的 PDF、TeX 源码和编译配置。在该目录下运行两次 `pdflatex ufp-cover-two-heights-per-edge.tex` 即可重新编译，插图由 TikZ 绘制。

## 主要结果

[等式证明](paper/exact.tex) · [单侧与等式证书的差异](paper/separation.tex) · [区间定理](paper/tolerance.tex) · [附录 A](paper/sweep.tex) · [附录 B](paper/width_dp.tex)

- 定理 1：判据。每个切口上，|W| 个不等式里有一个成立即可（W 是候选权重的取值集合），每次查询对各不等式的贡献是固定的。
- 定理 2–4 处理单份名单和两份名单的未加权命中数之差。前者 O(N log N)，后者多项式时间。允许不同查询成本，也可处理独立请求的合计。
- 定理 5 对固定有理权重集合 W 分类。至多两个权重或三个等距权重时单侧下界问题多项式可解。其余情形即使每次查询等成本、目标恰为真实总值且 N=2k，预算判定仍为 NP 完全。命题 1 给出非负成本的 4|W|−7 倍近似保证，适用于 |W| ≥ 3，仅有理论分析。
- 第 5 节补充了倍数比较的归约。证明 A 命中数至少达到 B 的 95% 或两倍时，即使两份名单长度均为 k、互不重叠且 B 在每种补全下至少命中一项，最小单侧证书的预算判定仍为 NP 完全。这对任何不等于 1 的固定正有理倍数 x/y 都成立。
- 引理 5 与定理 6 给出等式证书。能否入选仍会变化的物品必须全部同权。任意多个有理权重下，非负有理查询成本可在 O(N² log N) 次比较与算术运算内求最优，等成本有 O(N²) 算法。只要 B 在所有补全下都至少命中一次，证明命中比恰为 x/y 就等价于精确证明 y·命中数(A) − x·命中数(B) = 0。分母可能为零时不能直接这样解释。
- 推论 1 证明原归约族上的最优单侧证书与最优等式证书必定不相交。命题 2 给出双列表例子。任意 k ≥ 4 都有两份长度 k 的名单，胜负、精确差值、确定整集的最小查询数依次为 1、k−1、2k−4。双列表仍属多项式可解的情形。

**第 8 节新增定理 7。** 对固定有理权重集合，区间宽度固定时可多项式求解。宽度作为输入时，至多两种权重仍容易，三种及以上权重的预算判定为 NP 完全。即使权重只有 −1、0、1，按宽度 t 参数化也为 W[1] 难。整数权重有 N^{O(t+1)} 的算法，ETH 排除 f(t)N^{o(t)} 时间。t 指整个区间宽度，对称误差 e 对应 t=2e。任意有理权重作输入时，算法的参数为宽度除以最小正权重差后向下取整。三个等距权重有 2 倍近似。

在项目根目录执行 `python code/tolerance/check.py 42 8` 可重跑[定理 7 检查](results/check_tolerance.txt)。检查按时间限额执行，每次样本数可能不同。程序由小实例的查询子集生成边界描述，并检查每个描述的优化结果，也会测试扰动后的描述。它没有实现对所有可能边界描述的完整枚举。

**如何看表 2**　每组先与同一用户、评分器及计算进度下的整集识别成本配对，计算节省比例，再取中位数。六档精确差值的中位节省为 0.15%–10.00%，胜负排除平局后为 19.85%–100%。这些结果只来自一个数据集、25 名重复使用的用户和等距权重。计算量只计补全分数，100% 仍需先计算区间。事后最优不能直接推断在线节省或端到端延迟。

旧版 `exact` 对应新版 `lower`，证明单侧下界。`equality` 同时证明上下界。`sign` 在平局时留空。`sec` 按秒记录两个单侧步骤，用时保留到毫秒，平局跳过第二次调用，不含等式优化或模型推理。

导出时已加舍入余量，并把每个分数和上下界同时减去 10⁻¹³ 乘以从零开始的物品下标。1,609,200 个导出区间都包含相应分数。双精度反向抵消偏移后，150 个秩网格中有 25 个变化，重算时所有查询数均保持一致。[敏感性检查](results/check_data.txt)只覆盖这批已保存的输入。

**样本中的复用。** 4,200 组设置里有 1,031 组找不到嵌套的最优下界证书与最优等式证书。4,104 组非平局设置中，胜负证书与等式证书的对应数字为 830。不能完整复用仍有可能部分重合。这些设置复用了相同的 25 名用户。

**已有工作。** 引理 1 已见于 Henke 2025 第 4.2 节。固定信息下的恒值判定与 Amarilli 等 2019 的安全交换判据重合。单侧困难性证明的核心一步改编自 The-Anh Vu-Le 2026 年 12 月未经同行评审的手稿。定理 7 的双侧困难性从多色团独立归约。

**审查状态。** 证明尚未由独立专家审查，文献检索也未穷尽。

## 近似算法工作稿

[独立证明稿](paper/group_rounding.pdf)提出改进的近似上界。对于固定的 m ≥ 3 种权重，单侧为 2m−4 倍，联合区间为 2m−2 倍。三种非等距权重分别为 2 倍和 4 倍。三种等距权重仍沿用主稿的单侧精确算法和联合 2 倍近似。新证明尚未替换主稿命题 1。

在仓库根目录运行 `python code/check_group_rounding.py 200` 可重复[小实例检查](results/check_group_rounding.txt)。[检查程序](code/check_group_rounding.py)通过穷举最优解选择一个分支来核对取整，另测了专门构造的分数解实例。

## 代码

在 `code/` 下运行；先设 `PYTHONIOENCODING=utf-8`、`OMP_NUM_THREADS=1`。需要 Python 3 和 numpy、scipy、matplotlib；`example_data.py` 另需 torch。

| 文件 | 作用 |
|---|---|
| `certificate.py` | 单侧判据、名单算法与多请求动态规划 |
| `exact_sweep.py`、`exact.py` | 等式证书的快速扫描、三次算法及等成本向量化实现 |
| `check_exact.py --jobs 8`、`check_boundaries.py` | 穷举、证书集合、数值边界和大实例交叉核验 |
| `check_data.py 8` | 核对样本区间、成本次序及下标偏移敏感性 |
| `check_separation.py` | 原始分数枚举核对推论 1 与命题 2 |
| `check_reuse.py 8`、`reuse.py 8` | 核对限制查询范围后的最优成本，在已保存样本中检查是否存在嵌套的最优证书 |
| `refine_reuse.py 8 50`、`finish_reuse.py 4 --after-refinement` | 依次执行组合判定和整数规划，最终逐组结果在 `results/reuse_after_refinement.json` |
| `check_reuse_remaining.py 8` | 对原先留给整数规划的 49 个目标做组合搜索，含 40 个否定结论，全部一致 |
| `check_example_reuse.py` | 检查点积案例中 108 和 1,433 两个最小查询数的相邻预算 |
| `check_hard.py --fixed 10`、`check_ratios.py` | 固定例数核对困难性归约，另查四个倍数下等长名单填充前后的最坏值 |
| `hardness.py` | 困难性证明的两步构造 |
| `brute.py`、`milp.py` | 对照：按定义穷举；整数规划 |
| `check_easy.py`、`check_more.py`、`check_extra.py`、`check_hard.py` `<秒> <进程>` | 随机实例核对，结果在 `results/` |
| `check_text.py <秒> <进程>` | 按论文文字重新搭引理 2–4 的构造，逐句核对证明里的断言 |
| `mutants.py <秒>` | 故意改错一处，看核对能否发现 |
| `example.py <用户数> <进程>` | 真实数据的例子（最多 25 个用户）；只读 `local-data/` 里算好的分数和区间，不需要显卡 |
| `example_data.py <用户数>` | 重新生成这些分数和区间；要用上一个研究（教师覆盖比较）的代码、训练好的模型和显卡，都不在本文件夹里 |
| `figures.py`、`make_tables.py` | 生成论文的图和表 |
| `find_figure.py` | 搜索图 1 用的小例子 |

按[英文说明](README.md)中的命令重跑。表 1 的归约部分使用 [固定批次](results/recheck/check_hard_fixed.txt)，其余来自 `results/recheck/` 的新版日志和 `results/check_exact.txt`。表 2 从 `results/example.json` 生成。小于 25 个用户的试运行另存文件。在 `paper/` 下分别运行 `latexmk -pdf main.tex`、`latexmk -pdf reuse_note.tex` 和 `latexmk -pdf group_rounding.tex` 编译三份文档。

## 数据

`local-data/`、`results/example.json` 以及样本复用结果包含我们的模型在 [KuaiRec](https://kuairec.com)（Gao 等，CIKM 2022）的 25 个用户上算出的分数、区间和排名，或由此得到的数值，不含原始交互记录。KuaiRec 使用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 许可，这些文件按同一许可共享。
