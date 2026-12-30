# Minimum Certificates for Top-k Aggregates

**Lower Bounds, Exact Values, and Bounded Error**

Mingrui Li · Research draft · 28 December 2026

[Paper](paper/main.pdf) · [Approximation note](paper/group_rounding.pdf) · [Certificate reuse](paper/reuse_note.pdf) · [Source](paper/main.tex) · [中文说明](README.zh.md)

**Related preprint** · [A 2-approximation for UFP-cover with at most two heights per edge](https://arxiv.org/abs/2612.46229v1) · [PDF](paper/ufp-cover/ufp-cover-two-heights-per-edge.pdf) · [LaTeX](paper/ufp-cover/ufp-cover-two-heights-per-edge.tex) · [BibTeX](paper/ufp-cover/citation.bib)

Each item has a score that determines its rank and a weight that contributes to the total. If scores are expensive to obtain, which ones must we reveal to certify a claim about the total weight of the top k?

For three unequally spaced weights, finding a cheapest proof of the **exact total** takes polynomial time. Finding a cheapest proof that the total is **at least the same value** is NP-hard.

**Model.** We know the realized scores in hindsight. Each query reveals one score. All unrevealed scores can vary independently in their intervals. Smaller indices win ties.

**Results.** For a fixed set of rational weights the lower-bound problem is in P for at most two weights or three equally spaced weights. In all other cases the decision problem is NP-complete even at unit cost and with a tight target. Equality allows arbitrarily many distinct weights and has an O(N² log N) algorithm for nonnegative rational query costs and an O(N²) algorithm for equal costs. A certificate is a hindsight benchmark. An adaptive policy can spend much more.

**Bounded error.** Theorem 7 joins the two one-sided claims into a single interval [v,v+t]. For at most two weights, every width is tractable. With integer weights the running time is N^{O(t+1)}. For rational weights replace t in the exponent by the floor of t divided by the minimum positive weight gap. With weights −1, 0, 1 the budget problem is NP-complete for input width and W[1]-hard in t. ETH rules out f(t)N^{o(t)} time for any computable f. This reduction is separate from the one-sided proof. For three equally spaced weights, taking the union of two one-sided optima gives a factor-two approximation.

**Hit comparisons.** For two lists of length k, certifying at least as many hits admits polynomial-time optimization. A fixed positive rational multiplier other than one, such as 19/20 or 2, gives an NP-complete budget problem. Section 5 includes the padding proof even for disjoint lists and a positive reference count under every completion. When B has a positive hit count for every completion, proving the exact ratio x/y is equivalent to proving the exact linear difference y·hits(A) − x·hits(B) = 0. The equivalence requires a nonzero denominator.

**Which queries can be reused?** [Section 7](paper/separation.tex) proves that on the instances used in the hardness proof every minimum lower-bound certificate is disjoint from every minimum equality certificate. Even with two lists of size k and a strict winner, certifying the win can cost one query while equality requires k−1 entirely different queries. The latter is a worst-case example in the polynomial branch.

**Status.** The manuscript has not been independently reviewed. Lemma 1 draws on Henke (2025), fixed-information certainty is related to the safe-swaps criterion of Amarilli et al. (2019), and the core of the one-sided hardness proof adapts an unreviewed manuscript by The-Anh Vu-Le. The paper describes the use of AI tools.

## Working note on approximation

The [separate proof](paper/group_rounding.pdf) gives proposed factors of 2m−4 for a lower bound and 2m−2 for a joint interval, for a fixed set of m ≥ 3 weights. For three unequally spaced weights these are 2 and 4. For equally spaced triples the paper already gives 1 and 2. The note awaits independent review and has not replaced Proposition 1.

Run `python code/check_group_rounding.py 200` to repeat the [small-instance checks](results/check_group_rounding.txt). They use an optimal certificate to choose one branch and test rounding on that branch. The [test program](code/check_group_rounding.py) also checks instances constructed to have fractional solutions.

## UFP-cover preprint

Mingrui Li · [arXiv:2612.46229v1](https://arxiv.org/abs/2612.46229v1) [cs.DS] · 29 December 2026 · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

This separate paper applies Lemma 1 of the [approximation note](paper/group_rounding.pdf) to weighted unsplittable flow cover on a path. For each fixed positive integer p, the algorithm gives a deterministic polynomial-time p-approximation if at most p distinct task heights occur on any edge. For p = 2 the pair of heights may vary from edge to edge, and the path can contain arbitrarily many heights overall.

The [v1 files](paper/ufp-cover/) include the PDF distributed by arXiv and the original TeX source with its build settings. To rebuild, run `pdflatex ufp-cover-two-heights-per-edge.tex` twice in that directory. The figure is drawn in TikZ.

## Contents

- `paper/`: LaTeX source and PDF
- `code/`: the algorithms (`certificate.py`), the hardness construction (`hardness.py`), reference programs (`brute.py`, `milp.py`), checks on random instances (`check_*.py`, `mutants.py`; `check_text.py` follows the wording of the proofs of Lemmas 2-4), the data example (`example.py`), and the scripts for figures and tables
- `results/`: output of the checks and of the example
- `local-data/`: scores and intervals used in the example

### Checks for interval certificates

See [Section 8](paper/tolerance.tex) and [Appendix B](paper/width_dp.tex) for the theorem and the bounded-width algorithm.

Run `python code/tolerance/check.py 42 8` from this directory with NumPy and SciPy. The two arguments are seconds per timed task and the number of worker processes. Counts vary by machine and run. The [saved run](results/check_tolerance.txt) supplies the interval checks in Section 9. The test harness enumerates query subsets on small instances, reconstructs their boundary descriptions and checks the per-description optimizer. It also tries perturbed descriptions. This is a verification implementation, not a production solver that enumerates all possible boundary descriptions.

### Equality solvers

Apply `certificate.to_ranks(lo, val, hi)` once to obtain `l, t, u, G`. For 1 ≤ k ≤ N use `exact_sweep.exact_sweep(l,t,u,d,k,cost)` for the fast weighted solver or `exact.exact_certificate` with identical arguments for the simpler cubic solver. Both return a cost and a tuple of zero-based query indices. Use Python integers or `fractions.Fraction` for exact costs. The vectorized `exact.exact_unit(l,t,u,d,k)` returns the unit-cost optimum and uses sorting and blocked grids. The quadratic bound in the paper uses rank histograms.

### Reading Table 2

The 25 KuaiRec users and the same recommendation lists recur across settings. The six rows use weights −1, 0 and 1. For each pair we compute 100 × (whole − cost) / whole using the same user, scorer and computation level. The last two columns are medians of these percentages. Equality saves a median 0.15%–10.00% across the six settings, while a strict win saves 19.85%–100% excluding ties. Even zero queries still incur partial scoring costs. These hindsight optima do not estimate latency or the savings of an adaptive procedure.

In `results/example.json`, `lower` certifies the tight one-sided bound (called `exact` in the earlier draft), `equality` proves both sides, and `sign` is null for ties. The two durations in `sec` time the lower and sign steps in seconds, rounded to milliseconds. A tie skips the sign call. Neither duration includes equality or model inference.

The saved floating-point intervals are the input boxes. All 1,609,200 contain their saved scores. The original export included a rounding allowance and shifted each score and both bounds by −10⁻¹³ times its zero-based item index. Adding this offset back in double precision changed 25 of 150 rank grids. Recomputing these cases changed no reported query count. This [sensitivity check](results/check_data.txt) covers the saved inputs only.

## Build

```
cd paper
latexmk -pdf main.tex
latexmk -pdf reuse_note.tex
latexmk -pdf group_rounding.tex
```

## Run the checks

Python 3 with numpy, scipy and matplotlib. Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Keep assertions enabled.

```
cd code
python check_easy.py 40 8     # seconds, processes
python check_more.py 35 8
python check_extra.py 40 8
python check_hard.py --fixed 10
python check_ratios.py
python check_text.py 15 7
python mutants.py 5
python check_exact.py --jobs 8 --per-seed 1000
python check_boundaries.py
python check_separation.py    # raw score enumeration for Section 7
python check_reuse.py 8       # optimal support and containment vs enumeration
python example.py 25 8        # overwrites results/example.json only with all 25 users
python check_data.py 8
python reuse.py 8             # reads example.json and writes results/reuse.json
python refine_reuse.py 8 50  # solve quota families, cap at 50 trials per target
python finish_reuse.py 4 --after-refinement
python check_reuse_remaining.py 8
python check_example_reuse.py
python make_tables.py
```

The check commands print to stdout. Table 1 reads the saved logs in `results/recheck/check_{easy,more,extra}.txt`, `results/recheck/check_hard_fixed.txt` and `results/check_exact.txt`. The fixed run uses seeds 27000–27119 and checks 80,000 enumeration cases and 10,000 integer programs for Lemma 2, and 20,000 tests for Lemma 3. Timed runs are separate smoke tests. To regenerate the table from fresh runs, replace the corresponding logs with UTF-8 output first. Table 2 reads `results/example.json`. Smaller example runs write `example_<n>.json`. The approximation guarantee in Proposition 1 is theoretical.

In `results/reuse.json` each task has an unrestricted optimum (`base`), a minimum restricted to one minimum equality proof (`first`), and a minimum restricted to the union of all such proofs (`union`). A `yes` indicates that a nested pair exists. A `no` rules out containment but does not imply disjointness. An `unresolved` case is inconclusive. Sign comparisons exclude ties.

The classifications are in `results/reuse_after_refinement.json`. The first combinatorial pass in `refine_reuse.py` uses neutral quotas and dominance pruning. For the remaining 49 targets, `finish_reuse.py` tests integer feasibility. The [additional combinatorial search](code/check_reuse_remaining.py) checks all 49 against the saved scores and agrees on 40 negative and 9 positive decisions. It shares the equality families and one-sided optimizer with the original search. See the [log](results/recheck/combinatorial.txt) and [supplement](paper/reuse_note.pdf).

An additional cross-check solves all 911 targets left by the screen using integer programming. The first pass leaves 19 undecided in `results/reuse_final.json` on our machine. The split pass resolves them in `results/reuse_split.json`. Run the following in order to compare the two workflows by setting. Solver time limits may change how many cases reach the split pass.

```
python finish_reuse.py 6
python finish_reuse.py 5 --split
python audit_reuse.py
```

`example_data.py` recreates `local-data/`. It needs a GPU and the trained models of an earlier study, which are not included.

## Data

`local-data/`, `results/example.json` and the sample-derived reuse results contain scores, score intervals and rankings that our models computed for 25 users of [KuaiRec](https://kuairec.com) (Gao et al., CIKM 2022), or values derived from them. KuaiRec is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). These files are shared under the same licence. They contain no raw interaction data.
