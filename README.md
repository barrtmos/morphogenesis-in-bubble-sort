> 🌐 **English** | [Русский](README.ru.md)

# Michael Levin's Smart Bubble Sort: A Visual Replication

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25523742.svg)](https://doi.org/10.5281/zenodo.25523742)

An independent, deterministic, and visual check of *Taining Zhang, Adam Goldstein, Michael Levin — "Classical Sorting Algorithms as a Model of Morphogenesis"* ([arXiv:2401.05375](https://arxiv.org/abs/2401.05375), *Adaptive Behavior* 2025), focused on **Bubble Sort**.

> **The idea in 20 seconds:** picture a line of 100 children trying to stand in height order. In standard Bubble Sort, a central "teacher" (an outer loop running left to right) swaps adjacent pairs. The authors removed the teacher: each element acts on its own — randomly looking at its left or right neighbor and swapping if they are out of order ("cell-view Bubble Sort"). Then 1–3 elements are "broken" (frozen), and the paper examines how the array continues sorting around obstacles and exhibits patterns resembling "delayed gratification" (a temporary dip in order followed by a larger rebound).
>
> **What this project is (and isn't) about:** Michael Levin is *not* claiming magic or expecting a deterministic loop to violate its own code. His philosophical move is a **shift of perspective** — viewing minimal local algorithms from the outside as behavioral patterns rather than solely as low-level `if` statements. This repository was built to **make that idea easy to see visually**, **check the numbers cleanly across 26,000 runs**, **note a few small code quirks and open questions**, and **clarify how much of the picture comes from the observer's perspective and choice of metric vs. the underlying dynamics**.

![Interactive stand: 1 glued wall — 81.8% by the paper's neighbor ruler, yet only 1 of 12 in its true slot](assets/stand_wall.png)

---

## 3 Key Findings — Visually and by the Numbers

### 1. One label ("frozen cell") hides two completely opposite defects

In the authors' code, two physically opposite modes are switched by commenting out one line inside `swap`:
* **"Glued to the floor" (`immovable` wall):** Bubble Sort can only swap adjacent items — nothing can jump over a wall. A glued cell permanently splits the array into isolated segments. Only **6.6% → 1.9%** of elements end up in their true global slots (**0.0%** fully sorted arrays), and cell-view Bubble Sort produces the **exact same final result** as classical Bubble Sort. The headline **98.1% → 94.6%** order comes from the paper's adjacent-neighbor metric, which checks only touching neighbors inside each segment and ignores the global split.
* **"Asleep" (`movable` defect):** initiates no swaps on its own, but active neighbors can still push it. With **1 sleeping cell**, cell-view Bubble Sort truly reaches **100.0%** perfect sorting (active neighbors push it from *both* sides, vs. **5.8%** for one-way classical Bubble Sort). With **2–3 sleeping cells**, however, two passive cells frequently meet adjacent out of order and permanently jam each other (**50.4%** and **82.8%** jammed runs).

![Two different meanings of a broken cell: immovable walls vs. movable asleep cells](assets/fig2_two_breakages_en.png)

<details>
<summary><b>See a live mutual jam of two sleeping cells in the interactive stand (screenshot)</b></summary>

![Mutual jam of two sleeping cells 7 and 1 in the interactive stand](assets/stand_jam.png)

</details>

---

### 2. Where "Delayed Gratification" (dip → boost) comes from: the neighbor ruler

Across all **17,000 runs**, Bubble Sort made **zero actual backward steps**: every single swap strictly reduces the total number of inverted pairs by `1` (the straight dashed line below).

Where do the dips on the blue curve come from? The paper measures disorder with an **adjacent-neighbor ruler** — counting how many neighbors stand out of order (`arr[i] < arr[i - 1]`). When a normal valid swap turns `[3, 4, 1, 2]` into `[3, 1, 4, 2]`, one big downward step (`4 > 1`) temporarily splits into two smaller steps (`3 > 1` and `4 > 2`), then both collapse to `0`. This happens **even with zero defects** (an average of `119.6` dip→boost episodes per run at `N = 100`).

![Two rulers on the exact same run: 4-bar diagram and real N=100 trajectory](assets/fig1_two_rulers_en.png)

<details>
<summary><b>See a live "dip → boost" phase highlighted in the interactive stand (screenshot)</b></summary>

![Live dip and boost phase in the interactive stand](assets/stand_dg.png)

</details>

---

### 3. Why the `DG` index rises on walls — and the `4 × 100` puzzle solved

In the paper, adding `0` to `3` immovable walls raises the average Delayed Gratification index `DG = (boost − dip) / dip` from `0.24` to `0.37` (in our single-step engine, from `0.38` to `0.50`). Our control experiments uncovered two surprises, and a third check explained them:
1. On **movable ("asleep") defects** — where obstacles are actually navigated around — `DG` **does not rise at all** (`0.38 → 0.37 → 0.38 → 0.38`). It rises **only on solid walls** — and rises by the exact same `+0.14` even in **deterministic classical Bubble Sort** (`0.08 → 0.22`), where cells have no autonomy whatsoever.
2. The obvious "shorter segments (~25 items)" explanation **failed a direct control check**: take an array of `403` items and cut it with 3 immovable walls into **four full segments of 100**. Even though every segment is a full 100 items long, the whole-array `DG` is still noticeably higher than a plain 100-item array (**`0.444`** vs. **`0.378`** at burst `B = 1`; meanwhile a plain `N = 403` array without walls gives **`0.377`**). This puzzle is now solved — see point 3.
3. **The answer: it's the order in which steps enter the shared curve.** Every swap leaves one mark in the neighbor ruler's "log": **R** — a retreat, i.e. a dip (one more adjacent error), or **A** — an advance toward the goal (one fewer). The log is cut into episodes "a run of R's, then a run of A's", each episode scores `(A − R) / R`, and `DG` is the average over episodes.
   * In a single array a retreat is usually cancelled by an advance soon after, so the log is full of short `R A` pairs scoring `0` — and `DG` stays low.
   * In `4 × 100` the four segments sort at the same time and write into **one** shared log, interleaved. A segment's `R A` pairs get split by other segments' marks, and the surplus A's (the array is sorting, so advances slightly outnumber retreats) stick to other segments' R's. Example: logs `R A R A A` and `R A A R A` give `DG = 0.5` each, still `0.5` when placed back to back, but `0.67` when interleaved (`R R A A R A A R A A`).
   * Direct test ([`src/run_partition_check.py`](src/run_partition_check.py)): the very same four 100-item runs, **with no walls at all**, give `0.378` separately, `0.383` back to back, and **`0.448`** interleaved — nearly the `4 × 100` value (`0.444`). Same steps; only their order changed.
   * A plain `403` array is "interleaved" too (many distant regions work at once), but each mark carries four times less surplus A, which pulls `DG` down. The two effects almost exactly cancel — `0.377 ≈ 0.378` is a coincidence.

   ![The 4x100 puzzle solved: the same steps back to back vs. interleaved](assets/fig4_interleaving_en.png)

   **Bottom line:** the `DG` rise on a partitioned array is a property of the log's statistics, not a sign of navigating around obstacles. Details and tables are in Section 5.4 of the [technical report](TECHNICAL_REPORT.md).

![DG growth on solid walls and the 4x100 vs 100 control check](assets/fig3_dg_paradox_en.png)

---

## The Core Algorithm in 20 Lines

The full deterministic reference engine (`SplitMix64`, 4 metrics, trajectory logger) lives in [`src/bubble_ref.py`](src/bubble_ref.py), paired with a bit-identical Numba twin (~390× faster) in [`src/bubble_fast.py`](src/bubble_fast.py). The core cell-view Bubble Sort loop is just:

```python
# Cell states: ACTIVE (normal), MOVABLE (asleep), IMMOVABLE (glued wall)
while has_any_valid_move(values, states):
    i = rng.rand_below(n)                  # pick a random cell
    if states[i] != ACTIVE:
        continue                           # broken cells never initiate a swap

    look_right = rng.rand_bit() == 1       # look 1 step left or right at random
    j = i + 1 if look_right else i - 1
    if not (0 <= j < n):
        continue

    out_of_order = (values[i] > values[j]) if look_right else (values[i] < values[j])
    if out_of_order and states[j] != IMMOVABLE:
        values[i], values[j] = values[j], values[i]
        states[i], states[j] = states[j], states[i]
```

That is the entire local rule — no explicit obstacle-avoidance logic, no memory of previous swaps, and no planned backtracking. Everything observed above emerges from this minimal loop together with the chosen measurement lens.

---

## Try It Yourself: Local Interactive Stand (`EN | RU`)

The repository includes an offline browser-based visual stand (no external CDN required; **defaults to English with an instant `EN | RU` toggle**): step-by-step bar animation on a 12-item lineup, defect-mode switcher, click-to-seek charts, highlighted "dip → boost" replay, 1,000-run batch summary, and one-click `pytest` runner.

```bash
# 1. Create a virtual environment (Python 3.12+)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Launch the local interactive stand
.venv/bin/python -m web.server --port 8765
```

Open **`http://127.0.0.1:8765`** in your browser (`Ctrl+C` to stop).

---

## 🔬 Want to Dig Deeper? (Technical & Analytical Report)

For readers who want full tables, code-level audit details, and the philosophical context:

* **[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)** ([Русская версия](TECHNICAL_REPORT.ru.md)) — structured technical report covering:
  * complete summary tables across all **`26,000` runs** (`17` modes × `1,000` at `N = 100` + `9,000` scale-control runs);
  * line-by-line audit of **6 technical discrepancies & bugs** in the authors' repository (`Zhangtaining/cell_research`);
  * philosophical framing (*Ingressing Minds*, "weak structural Platonism" vs. "strong dualist ingress") compared side-by-side with the independent `morpholib` audit;
  * formal statement of the `4 × 100` partitioned-array `DG` observation and its resolution (interleaving of independent segments' steps).
* **[`results/stage6_summary.txt`](results/stage6_summary.txt)**, **[`results/scale_check.txt`](results/scale_check.txt)** and **[`results/partition_check.txt`](results/partition_check.txt)** — raw summary tables (full JSON files sit alongside them in `results/`).

---

<details>
<summary><b>Repository map & commands to reproduce tests, experiments, and figures</b></summary>

```text
.
├── README.md                  # Visual overview (English — primary)
├── README.ru.md               # Visual overview (Russian)
├── TECHNICAL_REPORT.md        # Technical & analytical report (English — primary)
├── TECHNICAL_REPORT.ru.md     # Technical & analytical report (Russian)
├── requirements.txt           # Pinned Python package versions
│
├── assets/                    # PNG figures (EN + RU) and interactive stand screenshots
│   ├── fig1_two_rulers_en.png (+ fig1_two_rulers.png)
│   ├── fig2_two_breakages_en.png (+ fig2_two_breakages.png)
│   ├── fig3_dg_paradox_en.png (+ fig3_dg_paradox.png)
│   ├── fig4_interleaving_en.png (+ fig4_interleaving.png)
│   ├── stand_wall.png
│   ├── stand_dg.png
│   └── stand_jam.png
│
├── src/
│   ├── rng.py                 # Deterministic 64-bit SplitMix64 PRNG
│   ├── metrics.py             # 4 disorder metrics + fixed & authors' DG formulas
│   ├── bubble_ref.py          # Clean pure-Python reference engine
│   ├── bubble_fast.py         # Bit-identical Numba (@njit) twin (~390x faster)
│   ├── run_experiments.py     # Main batch: 17 modes × 1,000 runs at N=100
│   ├── run_scale_check.py     # Control check: 100 vs 403 (4×100) vs 403
│   ├── run_partition_check.py # 4×100 resolved: same steps back to back vs. interleaved
│   └── make_figures.py        # Regenerates PNG charts into assets/
│
├── web/                       # Offline interactive visual stand (EN | RU)
├── tests/                     # 10 pytest checks (incl. 335 Python-vs-Numba runs)
└── results/                   # Saved batch outputs (.txt and .json)
```

Commands from the repository root:

```bash
# Run all 10 automated tests (including step-by-step Python vs. Numba parity on 335 runs)
.venv/bin/python -m pytest -v

# Re-run the main 17,000-trial batch (~4 s)
.venv/bin/python -m src.run_experiments

# Re-run the 9,000-trial scale control (4×100 vs. 100, ~6 s)
.venv/bin/python -m src.run_scale_check

# 4×100 resolved: the same four 100-item runs back to back vs. interleaved (~20 s)
.venv/bin/python -m src.run_partition_check

# Regenerate the PNG charts in assets/
.venv/bin/python -m src.make_figures
```

> **Note on the authors' original code:** every module in this repository was written from scratch. The official authors' repository ([`Zhangtaining/cell_research`](https://github.com/Zhangtaining/cell_research)) was audited locally and is not redistributed here for licensing reasons.

</details>
