"""Разгадка опыта 4×100: почему разрезанный массив даёт DG выше, чем целая сотня.

Опыт 1 (главный): одни и те же шаги в разном порядке.
  Берутся 4 независимых прогона клеточного пузырька на N = 100 (без стен, B = 1).
  Из каждого берётся ряд изменений соседской ошибки E (+1 — откат, −1 — движение к
  цели, 0 — без изменения). DG считается тремя способами:
    1. «по отдельности» — у каждого прогона свой DG, берётся среднее четырёх;
    2. «подряд»         — ряды склеены друг за другом: весь первый, потом второй и т.д.;
    3. «вперемешку»     — ряды слиты в один случайным образом, внутренний порядок
                          шагов каждого прогона сохранён (так шаги идут в 4×100,
                          где отсеки сортируются одновременно).
  Шаги во всех трёх случаях одни и те же, меняется только порядок. Стен нет вовсе.

Опыт 2 (справочный): доля откатов и «монетка».
  Те же прогоны, что в run_scale_check.py при B = 1 (те же зёрна): N = 100,
  4×100 (403 с 3 стенами) и N = 403 без стен. Для каждого считается доля откатов p
  среди шагов ±1 и DG «монетки без памяти» с той же долей:
      DG_монетки(p) = (1 − p) · ln(1 / (1 − p)) / p² − 1   (при p = 0.5 это 2·ln2 − 1).

Сохраняет результаты в results/partition_check.json и results/partition_check.txt.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numba import njit

from src.bubble_fast import _rng_rand_below
from src.metrics import wandering_index_fixed
from src.run_scale_check import _run_whole_array_burst_njit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

N_PIECE = 100
PIECES = 4
NUM_QUARTETS = 1000
NUM_RUNS_REF = 1000
MAX_STEPS = 80_000_000
MASK64 = 0xFFFFFFFFFFFFFFFF


@njit(cache=True)
def _random_merge_njit(steps_concat: np.ndarray, lengths: np.ndarray, seed_u64: np.uint64) -> np.ndarray:
    """Случайно сливает K рядов шагов в один, сохраняя порядок шагов внутри каждого ряда.

    На каждой позиции следующий шаг берётся из ряда k с вероятностью, пропорциональной
    числу оставшихся в нём шагов (равномерно случайное слияние).
    """
    k_count = lengths.shape[0]
    offsets = np.zeros(k_count, dtype=np.int64)
    for k in range(1, k_count):
        offsets[k] = offsets[k - 1] + lengths[k - 1]
    taken = np.zeros(k_count, dtype=np.int64)
    total = steps_concat.shape[0]
    out = np.empty(total, dtype=np.int64)
    rng_state = seed_u64
    remaining = total
    for pos in range(total):
        rng_state, r = _rng_rand_below(rng_state, remaining)
        k = 0
        while r >= lengths[k] - taken[k]:
            r -= lengths[k] - taken[k]
            k += 1
        out[pos] = steps_concat[offsets[k] + taken[k]]
        taken[k] += 1
        remaining -= 1
    return out


def _piece_seed(quartet: int, piece: int) -> np.uint64:
    return np.uint64((quartet * 1_000_003 + piece * 7_919 + 0xC0FFEE) & MASK64)


def _merge_seed(quartet: int) -> np.uint64:
    return np.uint64((quartet * 2_654_435_761 + 17) & MASK64)


def _curve_from_steps(start: int, steps: np.ndarray) -> list[int]:
    curve = np.empty(steps.shape[0] + 1, dtype=np.int64)
    curve[0] = start
    np.cumsum(steps, out=curve[1:])
    curve[1:] += start
    return curve.tolist()


def _quartet_worker(quartet: int) -> tuple[float, float, float, int]:
    walls = np.empty(0, dtype=np.int64)
    starts = []
    steps_list = []
    separate = []
    hits = 0
    for piece in range(PIECES):
        curve, _swaps, hit = _run_whole_array_burst_njit(
            N_PIECE, walls, _piece_seed(quartet, piece), 1, MAX_STEPS
        )
        hits += int(hit)
        separate.append(wandering_index_fixed(curve.tolist()))
        starts.append(int(curve[0]))
        steps_list.append(np.diff(curve))

    start_total = sum(starts)
    steps_concat = np.concatenate(steps_list)
    lengths = np.array([s.shape[0] for s in steps_list], dtype=np.int64)

    dg_sequential = wandering_index_fixed(_curve_from_steps(start_total, steps_concat))
    merged = _random_merge_njit(steps_concat, lengths, _merge_seed(quartet))
    dg_interleaved = wandering_index_fixed(_curve_from_steps(start_total, merged))

    return statistics.fmean(separate), dg_sequential, dg_interleaved, hits


REF_CASES = [
    ("n100_plain", "Обычный массив из 100", 100, []),
    ("n403_3walls", "4×100 (403 с 3 стенами)", 403, [100, 201, 302]),
    ("n403_plain", "Обычный массив из 403", 403, []),
]


def _ref_worker(task: tuple) -> tuple[str, float, int, int, int]:
    case_key, n, walls, seed = task
    burst = 1
    # Те же зёрна, что в run_scale_check.py при B = 1
    seed_u64 = np.uint64((seed * 1_000_003 + burst * 97 + n * 13 + len(walls)) & MASK64)
    curve, _swaps, hit = _run_whole_array_burst_njit(
        n, np.array(walls, dtype=np.int64), seed_u64, burst, MAX_STEPS
    )
    diffs = np.diff(curve)
    ups = int(np.count_nonzero(diffs > 0))
    downs = int(np.count_nonzero(diffs < 0))
    dg = wandering_index_fixed(curve.tolist())
    return case_key, dg, ups, downs, int(hit)


def coin_dg(p_up: float) -> float:
    """DG ряда без памяти, где откат (+1) выпадает с вероятностью p_up, а движение (−1) — 1 − p_up."""
    q = 1.0 - p_up
    return q * math.log(1.0 / q) / (p_up * p_up) - 1.0


def _summary(values: list[float]) -> dict:
    return {
        "dg_avg": round(statistics.fmean(values), 4),
        "dg_std": round(statistics.pstdev(values), 4),
        "dg_sem": round(statistics.pstdev(values) / math.sqrt(len(values)), 4),
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Прогрев JIT
    _run_whole_array_burst_njit(12, np.array([4], dtype=np.int64), np.uint64(1), 1, 10_000)
    _random_merge_njit(np.array([1, -1, 1], dtype=np.int64), np.array([2, 1], dtype=np.int64), np.uint64(1))

    workers = max(1, os.cpu_count() or 2)
    t0 = time.perf_counter()
    with Pool(processes=workers) as pool:
        quartets = pool.map(_quartet_worker, range(1, NUM_QUARTETS + 1), chunksize=10)
        ref_tasks = [
            (case_key, n, walls, s)
            for case_key, _label, n, walls in REF_CASES
            for s in range(1, NUM_RUNS_REF + 1)
        ]
        ref_rows = pool.map(_ref_worker, ref_tasks, chunksize=10)
    elapsed = round(time.perf_counter() - t0, 2)

    separate = [q[0] for q in quartets]
    sequential = [q[1] for q in quartets]
    interleaved = [q[2] for q in quartets]
    hits_main = sum(q[3] for q in quartets)

    orders = {
        "separate": {"label": "каждый прогон по отдельности", **_summary(separate)},
        "sequential": {"label": "склеены подряд", **_summary(sequential)},
        "interleaved": {"label": "вперемешку (как в 4×100)", **_summary(interleaved)},
    }

    ref_table: dict[str, dict] = {}
    for case_key, label, n, walls in REF_CASES:
        sel = [r for r in ref_rows if r[0] == case_key]
        ups = sum(r[2] for r in sel)
        downs = sum(r[3] for r in sel)
        p_up = ups / (ups + downs)
        dg_real = statistics.fmean(r[1] for r in sel)
        dg_coin = coin_dg(p_up)
        ref_table[case_key] = {
            "label": label,
            "n": n,
            "walls": walls,
            "dg_real": round(dg_real, 4),
            "share_up": round(p_up, 4),
            "ups_per_run": round(ups / len(sel), 1),
            "downs_per_run": round(downs / len(sel), 1),
            "dg_coin_same_share": round(dg_coin, 4),
            "gap_coin_minus_real": round(dg_coin - dg_real, 4),
            "hit_max_steps": sum(r[4] for r in sel),
        }

    payload = {
        "num_quartets": NUM_QUARTETS,
        "piece_n": N_PIECE,
        "pieces": PIECES,
        "burst": 1,
        "num_runs_reference": NUM_RUNS_REF,
        "elapsed_sec": elapsed,
        "hit_max_steps_main": hits_main,
        "same_steps_three_orders": orders,
        "coin_reference": {"fair_coin_dg": round(2 * math.log(2) - 1, 4), "cases": ref_table},
    }
    (RESULTS_DIR / "partition_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "РАЗГАДКА 4×100: ОДНИ И ТЕ ЖЕ ШАГИ В РАЗНОМ ПОРЯДКЕ",
        "================================================================================",
        f"{NUM_QUARTETS} четвёрок прогонов N = {N_PIECE} без стен, B = 1 | Время: {elapsed} с | "
        f"Предохранитель: {hits_main + sum(r['hit_max_steps'] for r in ref_table.values())}",
        "",
        "Опыт 1. Четыре прогона по 100, шаги те же — меняется только порядок",
        f"{'Как записаны шаги':<34} | {'DG ср.':>7} | {'std':>6} | {'ст. ош.':>7}",
        "-" * 64,
    ]
    for key in ("separate", "sequential", "interleaved"):
        o = orders[key]
        lines.append(f"{o['label']:<34} | {o['dg_avg']:>7.3f} | {o['dg_std']:>6.3f} | {o['dg_sem']:>7.4f}")

    lines += [
        "",
        "Опыт 2. Доля откатов и «монетка без памяти» с той же долей (те же прогоны, что в scale_check, B = 1)",
        f"Честная монетка (доля откатов 0.5): DG = 2·ln2 − 1 = {2 * math.log(2) - 1:.3f}",
        f"{'Режим':<26} | {'DG':>6} | {'доля откатов':>12} | {'DG монетки':>10} | {'разрыв':>7}",
        "-" * 74,
    ]
    for case_key, _label, _n, _w in REF_CASES:
        r = ref_table[case_key]
        lines.append(
            f"{r['label']:<26} | {r['dg_real']:>6.3f} | {r['share_up']:>12.4f} | "
            f"{r['dg_coin_same_share']:>10.3f} | {r['gap_coin_minus_real']:>7.3f}"
        )

    out_txt = "\n".join(lines)
    (RESULTS_DIR / "partition_check.txt").write_text(out_txt + "\n", encoding="utf-8")
    print(out_txt)


if __name__ == "__main__":
    main()
