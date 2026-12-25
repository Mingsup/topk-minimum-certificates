# Minimum Certificates for Top-k Comparisons

Draft paper, code and check results for:

> Mingrui Li. *Minimum Certificates for Top-k Comparisons: A Complexity Dichotomy.* Draft, 25 December 2026. [paper/main.pdf](paper/main.pdf)

**Question.** The scores of N items are hidden but known to lie in given intervals, and a query reveals one score. What is the cheapest set of queries that proves that a list contains at least v of the top k items, or at least v more of them than another list?

**Status.** This is a draft. It has not been peer reviewed, and no second person has checked the proofs. Lemma 1 was known before (Henke 2025), and the core of the hardness proof adapts an unreviewed manuscript by The-Anh Vu-Le. The paper states how AI tools were used.

中文说明见 [README.zh.md](README.zh.md)。

## Contents

- `paper/`: LaTeX source and PDF
- `code/`: the algorithms (`certificate.py`), the hardness construction (`hardness.py`), reference programs (`brute.py`, `milp.py`), checks on random instances (`check_*.py`, `mutants.py`), the data example (`example.py`), and the scripts for figures and tables
- `results/`: output of the checks and of the example
- `local-data/`: scores and intervals used in the example

## Build

```
cd paper
latexmk -pdf main.tex
```

## Run the checks

Python 3 with numpy, scipy and matplotlib. Set `OMP_NUM_THREADS=1`.

```
cd code
python check_easy.py 60 4     # seconds, processes
python check_more.py 60 4
python check_extra.py 60 4
python check_hard.py 60 4
python mutants.py 10          # variants with a deliberate error; each should be noticed
python example.py 1 4         # users (at most 25), processes; overwrites results/example.json
```

`example_data.py` recreates `local-data/`. It needs a GPU and the trained models of an earlier study, which are not included.

## Data

`local-data/` and `results/example.json` contain scores, score intervals and rankings that our models computed for 25 users of [KuaiRec](https://kuairec.com) (Gao et al., CIKM 2022), and values derived from them. KuaiRec is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); these files are shared under the same licence. They contain no raw interaction data.
