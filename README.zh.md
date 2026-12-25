# 最小证书：小论文底稿

论文：`paper/main.pdf`（源文件 `paper/main.tex`，英文）。

**问题。** 每个候选的精确分数未知，只知道落在某个区间；查询一次得到一个精确分数。要证明“名单 A 至少含有 top-k 中的 v 个”或“A 比 B 多含 v 个”，事后看最少要查多少个分数？

**结果。**

- 定理 1：判据。每个切口上，|W| 个不等式里有一个成立即可（W 是候选权重的取值集合），每次查询对各不等式的贡献是固定的。
- 定理 2–4：一份名单 O(N log N)，两份名单多项式时间，查询成本任意；多个请求的合计也可以。
- 定理 5：W 不超过两个值或是三个等距值时多项式可解，否则 NP 完全。命题 1：难的情形有常数倍近似。

**哪些不是我们的。** 引理 1 已见于 Henke 2025（第 4.2 节）；困难性证明的核心一步改编自 The-Anh Vu-Le 2026 年 12 月的手稿，该手稿未经同行评审。

**还没做的。** 证明没有第二个人审过；查重不穷尽。

## 代码

在 `code/` 下运行；先设 `PYTHONIOENCODING=utf-8`、`OMP_NUM_THREADS=1`。需要 Python 3 和 numpy、scipy、matplotlib；`example_data.py` 另需 torch。

| 文件 | 作用 |
|---|---|
| `certificate.py` | 判据和全部算法 |
| `hardness.py` | 困难性证明的两步构造 |
| `brute.py`、`milp.py` | 对照：按定义穷举；整数规划 |
| `check_easy.py`、`check_more.py`、`check_extra.py`、`check_hard.py` `<秒> <进程>` | 随机实例核对，结果在 `results/` |
| `mutants.py <秒>` | 故意改错一处，看核对能否发现 |
| `example.py <用户数> <进程>` | 真实数据的例子（最多 25 个用户）；只读 `local-data/` 里算好的分数和区间，不需要显卡 |
| `example_data.py <用户数>` | 重新生成这些分数和区间；要用上一个研究（教师覆盖比较）的代码、训练好的模型和显卡，都不在本文件夹里 |
| `figures.py`、`make_tables.py` | 生成论文的图和表 |
| `find_figure.py` | 搜索图 1 用的小例子 |

编译：在 `paper/` 下运行 `latexmk -pdf main.tex`。

## 数据

`local-data/` 和 `results/example.json` 是我们的模型在 [KuaiRec](https://kuairec.com)（Gao 等，CIKM 2022）的 25 个用户上算出的分数、区间和排名，以及由此得到的数值，不含原始交互记录。KuaiRec 使用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 许可，这些文件按同一许可共享。
