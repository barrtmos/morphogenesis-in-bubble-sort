> 🌐 **English** | [Русский](TECHNICAL_REPORT.ru.md)

# Technical & Analytical Report: Independent Verification of Bubble Sort as a Model of Morphogenesis

**Primary Sources Examined:**
1. *T. Zhang, A. Goldstein, M. Levin (2025).* "Classical Sorting Algorithms as a Model of Morphogenesis: Self-Sorting Arrays Reveal Unexpected Competencies in a Minimal Model of Basal Intelligence," *Adaptive Behavior* 33(1), 25–54 ([arXiv:2401.05375](https://arxiv.org/abs/2401.05375), [doi:10.1177/10597123241269740](https://doi.org/10.1177/10597123241269740)). Authors' code: [`Zhangtaining/cell_research`](https://github.com/Zhangtaining/cell_research).
2. *M. Levin (2025/2026).* "Ingressing Minds: Causal, Non-Physical Patterns In-Form Natural, Synthetic, and Hybrid Embodiments" ([PsyArXiv](https://doi.org/10.31234/osf.io/5g2xj_v3), *Philosophies* 2026, 11(5):161, Section 6.3 & Fig. 14).
3. *J. Dietz / Project Delphi — MorphoEval* ([`fractastical/morpholib`](https://github.com/fractastical/morpholib), fork [`barrtmos/morpholib`](https://github.com/barrtmos/morpholib), module `sorting-morphogenesis/`).

> **For a fast visual overview** (charts, interactive stand screenshots, and plain-English takeaways), see [`README.md`](README.md). This report collects the rigorous, reproducible core of the study: methodology, complete tables across `26,000` runs, a code-level audit of the authors' repository, the philosophical context alongside `morpholib`, a formal statement of the whole-array `DG` growth under partitioning, and the mechanism behind it (Section 5.4).

---

## 1. Scope & Verification Methodology

This project independently tests two central claims of Zhang, Goldstein & Levin (2025) specifically for **decentralized ("cell-view") Bubble Sort**:
1. **Error tolerance ("sorting around frozen cells"):** Does the array continue sorting around broken elements without explicit defect-handling rules, and does it outperform classical Bubble Sort?
2. **"Delayed Gratification" (`DG`):** Do sorting trajectories genuinely move temporarily against their goal for later gains, and why does adding immovable obstacles (`f = 0..3`) raise the mean `DG` index (`0.24 → 0.37` in the paper)?

### 1.1. Deterministic Two-Layer Engine

To eliminate OS thread-scheduler nondeterminism, missing seeds, and subtle metric bugs, the simulation engine is split into two bit-equivalent layers:

* **Shared Deterministic PRNG (`src/rng.py`):** 64-bit `SplitMix64` with Fisher–Yates shuffle, executed identically in pure Python and inside Numba `@njit`.
* **Readable Reference Engine (`src/bubble_ref.py`):** pure Python, supporting orthogonal switches:
  * `algo_variant`: `"cell"` (random active cell inspects left or right neighbor with probability `0.5`) vs. `"classic"` (standard left-to-right sweep);
  * `frozen_mode`: `"movable"` (passive cell: never initiates swaps, but active neighbors may swap with it) vs. `"immovable"` (solid wall: swaps with it are forbidden);
  * `rules_fidelity`: `"honest"` (unique defect indices without replacement + exact check for any valid remaining swap) vs. `"authors"` (reproducing two quirks of the authors' repository: drawing defect indices with replacement and ignoring `FREEZE` neighbors in the stopping predicate);
  * `max_steps`: hard iteration guard with explicit hit reporting (`hit_max_steps`).
* **Fast Twin (`src/bubble_fast.py`):** compiled `@njit` kernel updating all 4 metrics and the valid-move count locally in `O(1)` around each swapped pair (~`391×` speedup at `N = 100`: `1.19 ms` vs. `465.7 ms` in pure Python), plus a parallel `multiprocessing.Pool` batch runner.
* **Cross-Verification (`tests/`):** `10/10` passing `pytest` checks, including step-by-step bit-exact parity between the Python reference and Numba twin across **335 runs** spanning all modes, sizes (including `N = 100`), and forced `max_steps` cutoffs (`0` mismatches on every point of all 4 curves).

### 1.2. Tracked Metrics (`src/metrics.py`)

After every swap, four disorder metrics are evaluated simultaneously on the permutation $v = (v_1, \dots, v_N)$:

1. **Adjacent Monotonicity Error (the paper's primary ruler):**
   $$E(v) = \sum_{i=2}^{N} \mathbf{1}[v_i < v_{i-1}], \qquad \text{Neighbor Order} = \left(1 - \frac{E(v)}{N - 1}\right) \cdot 100\%.$$
2. **Global Pairwise Inversions (Bubble Sort's true Lyapunov potential):**
   $$I(v) = \#\{(i, j) : 1 \le i < j \le N \;\land\; v_i > v_j\}, \qquad \text{Global Order} = \left(1 - \frac{I(v)}{\binom{N}{2}}\right) \cdot 100\%.$$
3. **Total Spearman Footrule Distance (L1 displacement from target slots):**
   $$S(v) = \sum_{i=1}^{N} |v_i - i|.$$
4. **Fraction of Elements in Their Exact Global Slots:**
   $$P_{\text{own}}(v) = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}[v_i = i] \cdot 100\%.$$

The **Delayed Gratification (`DG`)** index is computed on $E_0, E_1, \dots, E_T$ after deduplicating consecutive identical values: for every episode consisting of a contiguous rise in error $d_{\text{dip}} > 0$ immediately followed by a contiguous drop $d_{\text{boost}} > 0$, the net gain ratio $\frac{d_{\text{boost}} - d_{\text{dip}}}{d_{\text{dip}}}$ is averaged across all episodes in the run, including unsuccessful ones with $d_{\text{boost}} < d_{\text{dip}}$ (negative contribution) (`wandering_index_fixed`). For exact code comparison, `src/metrics.py` also implements the authors' buggy end-of-loop return (`wandering_index_authors_buggy`) and their Spearman plateau counter (`plateau_count_authors_spearman`).

---

## 2. Main Experimental Batch (`17,000` Runs, `N = 100`)

Script: [`src/run_experiments.py`](src/run_experiments.py). Outputs: [`results/stage6_summary.json`](results/stage6_summary.json), [`results/stage6_summary.txt`](results/stage6_summary.txt).
Configuration: `N = 100`, `1,000` independent seeded runs for each of `17` modes (`17,000` total runs in `3.81 s`, `max_steps` guard hits: **`0`**, actual uphill steps on $I(v)$ or $S(v)$ across all `17,000` runs: **`0`**).

### 2.1. Complete Summary Table

| Mode (`N = 100`, `1,000` runs each) | $E_{\text{fin}}$ | $I_{\text{fin}}$ | $S_{\text{fin}}$ | Neighbor Order | Global Order | In Own Slot | 100% Sorted | Mean Swaps | DG Episodes | Mean `DG` | Dup. Defect Runs |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cell-view: `0` defects (healthy) | `0.00` | `0.00` | `0.00` | `100.00%` | `100.00%` | `100.00%` | `100.0%` | `2,480.1` | `119.57` | **`0.38`** | `0` |
| Cell-view: `1` glued (wall) | `1.90` | `854.20` | `1,692.35` | `98.08%` | `82.74%` | **`6.62%`** | **`0.0%`** | `1,625.9` | `82.29` | **`0.42`** | `0` |
| Cell-view: `2` glued (walls) | `3.68` | `1,284.36` | `2,259.22` | `96.28%` | `74.05%` | **`2.68%`** | **`0.0%`** | `1,195.7` | `63.16` | **`0.45`** | `0` |
| Cell-view: `3` glued (walls) | `5.34` | `1,546.75` | `2,550.82` | `94.60%` | `68.75%` | **`1.90%`** | **`0.0%`** | `933.4` | `51.42` | **`0.50`** | `0` |
| Cell-view: `1` asleep (movable) | `0.00` | `0.00` | `0.00` | `100.00%` | `100.00%` | `100.00%` | **`100.0%`** | `2,480.1` | `119.15` | **`0.37`** | `0` |
| Cell-view: `2` asleep (movable) | `0.50` | `77.91` | `155.83` | `99.49%` | `98.43%` | `82.32%` | **`49.6%`** | `2,402.2` | `115.17` | **`0.38`** | `0` |
| Cell-view: `3` asleep (movable) | `0.99` | `167.19` | `333.13` | `99.00%` | `96.62%` | `65.91%` | **`17.2%`** | `2,312.9` | `110.75` | **`0.38`** | `0` |
| Classical: `0` defects | `0.00` | `0.00` | `0.00` | `100.00%` | `100.00%` | `100.00%` | `100.0%` | `2,480.1` | `37.84` | **`0.08`** | `0` |
| Classical: `1` glued (wall) | `1.90` | `854.20` | `1,692.35` | `98.08%` | `82.74%` | **`6.62%`** | **`0.0%`** | `1,625.9` | `35.05` | **`0.13`** | `0` |
| Classical: `2` glued (walls) | `3.68` | `1,284.36` | `2,259.22` | `96.28%` | `74.05%` | **`2.68%`** | **`0.0%`** | `1,195.7` | `32.59` | **`0.17`** | `0` |
| Classical: `3` glued (walls) | `5.34` | `1,546.75` | `2,550.82` | `94.60%` | `68.75%` | **`1.90%`** | **`0.0%`** | `933.4` | `30.60` | **`0.22`** | `0` |
| Classical: `1` asleep (movable) | `0.94` | `286.19` | `572.39` | `99.05%` | `94.22%` | `53.49%` | **`5.8%`** | `2,193.9` | `36.54` | `0.09` | `0` |
| Classical: `2` asleep (movable) | `1.85` | `505.53` | `948.69` | `98.13%` | `89.79%` | `35.78%` | **`0.4%`** | `1,974.6` | `35.38` | `0.10` | `0` |
| Classical: `3` asleep (movable) | `2.70` | `689.24` | `1,238.56` | `97.27%` | `86.08%` | `26.28%` | **`0.0%`** | `1,790.9` | `34.36` | `0.11` | `0` |
| Authors' code mode: `3` glued | `5.28` | `1,527.68` | `2,528.66` | `94.67%` | `69.14%` | `1.99%` | `0.0%` | `952.4` | `52.10` | `0.49` | **`32`** |
| Authors' code mode: `1` asleep | `0.26` | `4.88` | `9.75` | `99.73%` | `99.90%` | `96.76%` | **`73.8%`** | `2,475.2` | `118.91` | `0.37` | `0` |
| Authors' code mode: `3` asleep | `1.15` | `177.94` | `353.81` | `98.84%` | `96.41%` | `63.25%` | **`12.1%`** | `2,302.2` | `110.44` | `0.38` | **`32`** |

### 2.2. Analytical Findings

1. **Exact equivalence of cell-view and classical Bubble Sort on immovable walls:**
   Across `f = 1, 2, 3` immovable walls, every final metric (`E_fin`, `I_fin`, `S_fin`, `P_own`, mean swaps) is **identical** between cell-view and classical Bubble Sort (bit-identical per seed). Because adjacent swaps (`|i - j| = 1`) cannot jump across a wall at index $d$, the left and right partitions never exchange elements; both algorithms simply sort each isolated segment internally to `0` local inversions. Final adjacent error (`1.90, 3.68, 5.34`) matches the paper (`~1.91, ~3.7, ~5.37`) and lives exclusively at wall boundaries, while exact global slot accuracy collapses to `6.62% → 2.68% → 1.90%`.
2. **Bidirectional pushing and mutual jamming on `movable` defects:**
   With `1` movable defect, cell-view Bubble Sort genuinely beats one-way classical Bubble Sort (`100.0%` vs. `5.8%` perfect sorts) because active neighbors push the passive element from both sides. However, with `2` movable defects (`50.4%` of runs) and `3` movable defects (`82.8%` of runs), two passive cells collide adjacent to each other out of order ($v_k > v_{k+1}$, both `MOVABLE`) and permanently jam: neither can initiate a swap, and outer active cells stop touching them once surrounding tails sort (see [`assets/stand_jam.png`](assets/stand_jam.png)). Even then, the neighbor ruler reports `99.49%` and `99.00%` order.
3. **Strict monotone Lyapunov descent and the projection origin of `DG`:**
   Every valid Bubble swap exchanges an inverted adjacent pair $(v_i > v_{i+1})$, yielding $\Delta I = -1$ and $\Delta S \in \{-2, 0\}$ on every step (`0` uphill steps across all `17,000` runs). Upward ticks in $E(v)$ ($\Delta E = +1$) occur purely because $E(v)$ is a coarse 1D boundary projection of $I(v)$: swapping the interior pair in `[3, 4, 1, 2] → [3, 1, 4, 2]` decreases $I$ from `4` to `3` while splitting one adjacent drop into two ($E: 1 \to 2$). Consequently, the largest number of `DG` episodes occurs at **`0` defects** (`119.57` episodes/run, `DG = 0.38`), and `DG` stays completely flat on movable defects (`0.38 → 0.37 → 0.38 → 0.38`).

---

## 3. Code Audit of the Authors' Repository (`Zhangtaining/cell_research`)

A line-by-line review of the Bubble Sort modules (`BubbleSortCell.py`, `MultiThreadCell.py`, `multithread_cell_sorting_with_frozen_steps.py`) and analysis scripts (`analysis/`) identified six concrete technical issues:

1. **No PRNG `seed` and live OS-thread timing (`time.sleep(1)`):**
   Each cell runs in a separate `threading.Thread` contending for a shared `threading.Lock`, while completion is polled every `1` second. Individual runs cannot be reproduced. Moreover, Python's GIL lets a single thread perform bursts of consecutive swaps before switching, placing the paper's baseline `DG` (`0.24`) midway between single-step random selection (`0.38`) and smooth classical sweeps (`0.08`).
2. **Defect positions sampled with replacement (`random.randint`):**
   Frozen indices are chosen via independent `random.randint` draws without checking uniqueness. At `f = 3` on `N = 100`, duplicates occur in **`3.2%`** of runs (`32/1,000` in our `authors_immov_3` and `authors_mov_3` runs), silently reducing the actual defect count.
3. **Stopping predicate ignores `FREEZE` neighbors (`should_move`):**
   To avoid infinite spinning next to immovable walls, `should_move()` checks only `ACTIVE` neighbors. In `movable` mode this causes premature halting: once active cells are locally ordered relative to each other, execution can terminate before a sleeping cell is moved into place. In `authors_mov_1`, even with `1` movable cell, perfect sorting drops from `100.0%` to **`73.8%`** (`26.2%` early halts).
4. **Silent metric substitution on Spearman distance (`delay_gratification_analysis_spearsman.py`):**
   Because Spearman distance $S(v)$ never increases in Bubble Sort (`0` dips), the Spearman analysis script replaces the dip/boost formula with a count of flat steps ($\Delta S = 0$) while retaining the *Delayed Gratification* label.
5. **Missing division by `n` on the end-of-loop return path in the `DG` function:**
   When a trajectory exits the main `DG` accumulation loop at the end of the sequence, the final return omits dividing the sum by the episode count `n` (negligible in the `N = 100` ensemble average, but produces a sum instead of a mean on trajectories ending in a boost phase).
6. **Baseline classical script omitted from the repository:**
   The `original_bubble_sort` implementation used for the paper's comparison plots is not present in the public repository.

---

## 4. Philosophical Context & Comparison with `morpholib`

In *Ingressing Minds* (2025/2026, Section 6.3 & Fig. 14), M. Levin cites the sorting experiments as flagship evidence for a **"Latent Platonic Space of Patterns"**, arguing that even minimal deterministic algorithms exhibit unprogrammed "side-quests" that are *"not predicted, explained, or produced by that medium."*

In 2026, **Project Delphi / MorphoEval** (Joel Dietz, [`fractastical/morpholib`](https://github.com/fractastical/morpholib), fork [`barrtmos/morpholib`](https://github.com/barrtmos/morpholib), module `sorting-morphogenesis/`) audited these claims across **Python 3, C++20, Node.js, and Lean 4**.

> **Important framing note:** Critics of Levin's sorting papers often argue against a strawman — as if the authors expected "magic" or a deterministic loop to violate its own code. That is not the claim. Levin's core philosophical move is an **observer-level shift of perspective**: rather than describing Bubble Sort solely bottom-up ("an `if` statement swapping two adjacent values"), he invites us to examine the macroscopic behavioral pattern (apparent setbacks followed by catch-up, continuing to sort despite defects) as a minimal model of basal competence. The purpose of this study is therefore not to prove the obvious absence of miracles, but to visualize the mechanics clearly, check the code and numbers reproducibly, and show precisely where the conclusions follow from that perspective vs. where they depend on the chosen metric ($E(v)$ vs. $I(v)$), the defect mode (`immovable` vs. `movable`), or small implementation quirks.

### 4.1. Weak Structural Platonism vs. Strong Dualist Ingress

`morpholib`'s evaluation ([`PLATONIC_SPACE_CLAIMS_EVALUATION.md`](https://github.com/barrtmos/morpholib/blob/main/sorting-morphogenesis/PLATONIC_SPACE_CLAIMS_EVALUATION.md) and its companion essay *"88.1% on the Math, 0% on the Ghosts"*) draws a clean distinction:

* **Weak Structural Platonism ("Mathematical Free Lunch") — Supported:**
  Evolution or engineering genuinely gets global competencies without encoding a central controller. The mathematical structure of the symmetric group $S_n$ (Coxeter/Bruhat lattice with no local minima on $I(v)$) guarantees global convergence from local swaps; likewise, in chimeric arrays (`Bubble + Selection`), algotype clustering emerges genuinely from differential motility (kinematic phase separation) without any algotype-sensing code.
* **Strong Dualist Ingress ("non-physical side-quests not produced by the medium") — Unsupported:**
  Every trajectory, `DG` excursion, and clustering wave is `100%` produced and quantitatively predicted by the Markov transition matrix of the local rules. Additionally, `morpholib` showed that the claim *"no error-handling code was added"* holds for Bubble Sort, yet fails for Insertion Sort (`InsertionSortCell.py` lines 68–82 contain an explicit 3-line `if status == FREEZE: prev = -1; continue` prefix reset whose removal increases error `4.5×`).
* **Falsifiability Criterion (Nathan Sweet / *Sweet Rationalism*, discussed in `morpholib`):**
  Sufficiency of the local dynamics $D$ does not by itself logically disprove a Platonic layer $P$, but scientifically $D + P$ earns evidential credit only when a pre-registered $D + P$ prediction outperforms the best pure-$D$ rival on held-out data.

### 4.2. Overlap and Specific Focus of This Study vs. `morpholib`

| Bubble Sort Audit Aspect | `barrtmos/morpholib` (`fractastical/morpholib`) | This Repository (`morphogenesis-in-bubble-sort`) |
| :--- | :--- | :--- |
| Elements crossing an `immovable` wall | Proved: **`0` crossings** (incl. Lean 4 theorem) | Independently confirmed: **`0` crossings**, `0.0%` perfect sorts, `6.6% → 1.9%` in true slots |
| Uphill steps on $I(v)$ | Proved: **`0` uphill steps** ($\Delta I = -1$), `DG` is an $E(v)$ projection (`[2,4,1,3] → [2,1,4,3]`) + Hoel Causal Emergence 2.0 ($\Delta\mathrm{CP}(I) = +0.119$, $\Delta\mathrm{CP}(E) = -0.253$) | Independently confirmed across `17,000` runs: **`0` uphill steps** on $I(v)$ and $S(v)$, `[3,4,1,2] → [3,1,4,2]`, `DG = 0.38` at `f = 0` |
| `DG` growth with immovable walls (`f = 0..3`) | Replicated: `0.38 → 0.41 → 0.49 → 0.51` (classical `0.08 → 0.23`); **cause of the rise not analyzed** | Replicated (`0.38 → 0.42 → 0.45 → 0.50`; classical `0.08 → 0.22`) + **flat `DG = 0.38` on `movable`** + **`4×100` vs. `100` scale control and the mechanism of the rise (Section 5)** |
| Fine-grained Bubble code audit | Focuses on 6 core architectural rules (`[U1]–[U6]`) and Insertion's `FREEZE` reset | Identifies additional Bubble-specific issues: `random.randint` duplicates (`3.2%`), `should_move` early halt (`26.2%` loss at `1` movable), Spearman plateau substitution, missing `/ n` in `DG`, mutual jamming of `2–3` movable cells (`50.4%`, `82.8%`) |

Both independent audits converge on the same core mechanics for Bubble Sort, while our scale-control experiment and Bubble-specific code findings complement `morpholib`.

---

## 5. Whole-Array `DG` Rise Under Partitioning: Observation (`9,000` Control Runs) and Mechanism (`4,000` Runs)

Even after establishing that individual `DG` dips are local projections of $E(v)$, **one quantitative effect remains non-trivial and worth investigating cleanly**.

### 5.1. The Observation

Across all three scheduling regimes on `N = 100`, adding `0` to `3` immovable walls consistently increases whole-array `DG` by **`+0.12..+0.14`**:
* classical Bubble Sort (smooth sweep): `0.08 → 0.13 → 0.17 → 0.22` (`+0.14`);
* authors' multithreaded Python (GIL bursts): `0.24 → 0.37` (`+0.13`);
* single-step random cell selection: `0.38 → 0.42 → 0.45 → 0.50` (`+0.12`).

On `movable` defects (where the array stays connected), `DG` remains flat (`0.38 → 0.37 → 0.38 → 0.38`).

### 5.2. Refutation of the Naive "Shorter Segments" Hypothesis

The simplest candidate explanation was finite-size scaling: `3` walls cut `N = 100` into `4` short segments of mean length `~24`, where boundary effects might elevate `DG`.

To test this directly, we ran a controlled experiment ([`src/run_scale_check.py`](src/run_scale_check.py) → [`results/scale_check.json`](results/scale_check.json), [`results/scale_check.txt`](results/scale_check.txt)) comparing three geometries across burst lengths `B ∈ {1, 5, 10}` (emulating GIL burst granularity), with `1,000` runs per cell (`9,000` runs in `6.13 s`, `max_steps` hits: `0`):

| Array Configuration (`1,000` runs per cell) | `DG` at `B = 1` (mean / med / `std`) | `DG` at `B = 5` (mean / med / `std`) | `DG` at `B = 10` (mean / med / `std`) | Mean Swaps (`B = 1`) |
| :--- | :---: | :---: | :---: | ---: |
| Plain array `N = 100` (no walls) | **`0.378`** / `0.377` / `0.030` | `0.274` / `0.274` / `0.020` | `0.218` / `0.217` / `0.017` | `2,474.0` |
| Plain array `N = 403` (no walls) | **`0.377`** / `0.377` / `0.008` | `0.233` / `0.233` / `0.005` | `0.165` / `0.164` / `0.004` | `40,580.0` |
| **`N = 403` with 3 walls at `[100, 201, 302]` (`4 × 100`)** | **`0.444`** / `0.444` / `0.017` | **`0.295`** / `0.294` / `0.010` | **`0.226`** / `0.226` / `0.009` | `9,906.0` |

![DG growth on solid walls and the 4x100 vs 100 control check](assets/fig3_dg_paradox_en.png)

### 5.3. The Question as Originally Posed

With `std = 0.017` over `1,000` runs, the `+0.066` jump at `B = 1` exceeds `50` standard errors of the mean and establishes two facts:
1. Without walls at `B = 1`, `DG` is scale-invariant between `N = 100` (`0.378`) and `N = 403` (`0.377`).
2. Yet placing `4` completely independent `100`-element segments into a single `N = 403` array separated by `3` immovable walls and computing `DG` on the **summed** trajectory $E_{\text{total}}(t) = \sum_{k=1}^{4} E_k(t) + E_{\text{walls}}(t)$ systematically elevates `DG` above a single `N = 100` array (`0.444` vs. `0.378` at `B = 1`, persisting at `B = 5` and `B = 10`).

**The Question as Originally Posed (answered in Section 5.4):**
Since the `4` segments never exchange elements, the surplus must arise purely from the **statistics of interleaving** $K$ independent trajectories $E_k(t)$ into one summed trace $E_{\text{total}}(t)$, and/or from boundary flips at the wall interfaces $E_{\text{walls}}(t)$ as edge elements of adjacent segments move. Isolating the exact mathematical contribution of interleaving vs. wall-boundary transitions is queued as the final experimental step before writing to the authors.

### 5.4. Mechanism: Interleaving the Steps of Independent Segments

Script: [`src/run_partition_check.py`](src/run_partition_check.py) → [`results/partition_check.json`](results/partition_check.json), [`results/partition_check.txt`](results/partition_check.txt) (`4,000` runs in the main experiment plus the same `3,000` `B = 1` runs as in `scale_check` for the reference table; `max_steps` hits: `0`).

**Notation.** Every valid swap changes the adjacent error by $\Delta E \in \{-1, 0, +1\}$: the drop inside the swapped pair disappears, and at most one new drop can appear on each side of the pair. A step with $\Delta E = +1$ is a **retreat (R)**; a step with $\Delta E = -1$ is an **advance (A)**. After zero steps are removed, `DG` averages $(D - U)/U$ over **all** episodes "a run of $U$ retreats followed by a run of $D$ advances", including failed episodes with $D < U$ (`wandering_index_fixed`).

**Experiment 1: the same steps in three orders.** We take `1,000` quartets of independent cell-view Bubble Sort runs at `N = 100` **without walls** (`B = 1`). The four step series are combined into one curve in three ways. *Separately* takes the mean of the four individual `DG` values. *Back to back* puts the whole first series, then the second, and so on. *Interleaved* is a uniformly random merge that keeps the order of steps within each series. That last one is how segment steps enter the shared `4 × 100` curve, where each move goes to a random cell out of all `403`.

| How the steps are recorded (`1,000` quartets) | `DG` (mean) | `std` | SEM |
| :--- | :---: | :---: | :---: |
| Each run separately | `0.378` | `0.015` | `0.0005` |
| Back to back | `0.383` | `0.015` | `0.0005` |
| **Interleaved (as in `4 × 100`)** | **`0.448`** | `0.018` | `0.0006` |

The set of steps is identical in all three rows; only their order changes, and interleaving alone raises `DG` by `+0.070` (over `100` standard errors). Placing the runs back to back barely matters. Its `+0.005` comes from three junctions and from averaging episodes as one pool rather than per run.

Walls are not needed for the effect: `0.448` without them vs. `0.444` with them (`4 × 100` in `scale_check`). This rules out the second candidate from 5.3: the $E_{\text{walls}}(t)$ contribution is at most a few thousandths, and it is more likely negative than positive. Each of the `6` element–wall pairs can flip from ordered to disordered at most once, because the value left of a wall only increases and the value right of a wall only decreases.

![The 4x100 puzzle solved: the same steps back to back vs. interleaved](assets/fig4_interleaving_en.png)

**Experiment 2: retreat share and a "memoryless coin".** Take a memoryless series in which a retreat occurs with probability $p$ and an advance with probability $q = 1 - p$. The run lengths $U$ and $D$ are then independent geometric variables, so

$$\mathrm{DG}_{\text{coin}}(p) = \mathbb{E}[D]\,\mathbb{E}[1/U] - 1 = \frac{q \ln(1/q)}{p^2} - 1, \qquad \mathrm{DG}_{\text{coin}}(1/2) = 2\ln 2 - 1 \approx 0.386.$$

`DG` is already positive for a fair coin, because an episode score is bounded below by $-1$ but unbounded above. The table compares real runs with a coin that has the same retreat share $p$ (same seeds as `scale_check` at `B = 1`):

| Configuration | Real `DG` | Retreat share $p$ | Coin `DG` at the same $p$ | Gap (coin − real) |
| :--- | :---: | :---: | :---: | :---: |
| Plain array `N = 100` | `0.378` | `0.4809` | `0.472` | `0.094` |
| `4 × 100` (403 with 3 walls) | `0.444` | `0.4813` | `0.470` | `0.026` |
| Plain array `N = 403` | `0.377` | `0.4952` | `0.407` | `0.030` |

**Why interleaving raises `DG`.** Within a single array, steps are anti-correlated: when the adjacent error jumps above its slowly declining "typical" level, the following steps are more likely to bring it back. As a result, `R A` episodes scoring `0` are more common than for a coin, and the real `DG` (`0.378`) sits well below the coin with the same retreat share (`0.472`).

In `4 × 100` the retreat share is the same (`0.481`), but the steps of the four segments alternate in the shared curve. Steps from other segments dilute each segment's anti-correlation, so `DG` approaches the coin value: the gap shrinks from `0.094` to `0.026`, roughly by a factor of `K = 4`.

A toy example: the logs `R A R A A` and `R A A R A` give `DG = 0.5` separately and back to back, but `0.67` interleaved (`R R A A R A A R A A`).

**Why the plain `N = 403` array did not rise.** Its steps are interleaved too: many distant regions work at once, and its gap to the coin (`0.030`) is about the same as for `4 × 100`. But its ceiling is lower. It makes `~16×` as many $\pm 1$ steps as a 100-array (`20,732` vs. `1,299` per run), yet its net drop in $E$ is only `~4×` larger (`~201` vs. `~50`). Each step therefore carries four times less net descent, the retreat share is closer to `0.5` (`0.495`), and a coin with that share gives only `0.407`.

The rise from interleaving and the lower ceiling almost exactly cancel, hence `0.377 ≈ 0.378`. Fact 1 in Section 5.3 ("scale-invariant") is thus a coincidental balance of two effects at the chosen lengths, not true scale invariance.

**Conclusion.** The `DG` rise on an array split into independent segments is a statistical property of the summed curve: interleaving the segments' steps destroys the retreat → advance anti-correlation within each of them. There is nothing to navigate around, and walls are not even required. On `movable` cells the array remains one connected process, no independent segments appear, and `DG` does not rise (`0.38 → 0.37 → 0.38 → 0.38`).

Limitations:
* In the main series (`N = 100`, segments of `~25` items on average), segment length acts on top of this mechanism. Their relative contributions were not measured here, so the `4 × 100` experiment refutes "short segments" only as the **sole** cause.
* Classical Bubble Sort makes an ordered left-to-right sweep rather than interleaved moves, so its rise on walls (`0.08 → 0.22`) is not explained by this mechanism. Like the rest, though, it appears exactly where there is no obstacle to navigate around.
