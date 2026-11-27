"""Контрольная проверка версии о «коротких кусках»: разрезанный массив против обычного массива длиной с кусок.

Сравнивает по 1 000 прогонов (индекс DG считается по ВСЕМУ массиву целиком):
1. Обычный массив из 100 элементов без преград.
2. Массив из 403 элементов с 3 неподвижными преградами на позициях 100, 201, 302
   (режут ряд ровно на 4 куска по 100 элементов).
3. Обычный массив из 403 элементов без преград (контроль влияния самой длины ряда).

Проверяется при B = 1 (по одному ходу) и B = 5, 10 (пачки ходов подряд у одной
проснувшейся клетки, как у потоков Python в коде авторов).
Сохраняет результаты в results/scale_check.json и results/scale_check.txt.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numba import njit

from src.bubble_fast import (
    _adj_local_triplet,
    _cell_can_move_honest,
    _rng_rand_below,
    _rng_rand_bit,
)
from src.metrics import STATE_ACTIVE, STATE_IMMOVABLE, wandering_index_fixed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


@njit(cache=True)
def _run_whole_array_burst_njit(
    n: int,
    wall_positions: np.ndarray,
    seed_u64: np.uint64,
    burst: int,
    max_steps: int,
):
    """Быстрое ядро клеточного пузырька с поддержкой пачек ходов (burst) и фиксированных стен."""
    rng_state = seed_u64

    values = np.empty(n, dtype=np.int64)
    for i in range(n):
        values[i] = i + 1

    for i in range(n - 1, 0, -1):
        rng_state, j = _rng_rand_below(rng_state, i + 1)
        tmp = values[i]
        values[i] = values[j]
        values[j] = tmp

    states = np.zeros(n, dtype=np.int64)
    for idx_w in range(wall_positions.shape[0]):
        states[wall_positions[idx_w]] = STATE_IMMOVABLE

    cur_adj = 0
    for i in range(1, n):
        if values[i] < values[i - 1]:
            cur_adj += 1

    # Начальное число инверсий задаёт точную верхнюю границу числа обменов
    max_swaps = (n * (n - 1)) // 2 + 1
    curve_adj = np.empty(max_swaps, dtype=np.int64)
    curve_adj[0] = cur_adj

    movable_cnt = 0
    for i in range(n):
        movable_cnt += _cell_can_move_honest(values, states, i, n)
    can_continue = movable_cnt > 0

    attempts = 0
    swaps = 0

    while can_continue and attempts < max_steps:
        rng_state, cell_idx = _rng_rand_below(rng_state, n)

        for _b in range(burst):
            if not can_continue or attempts >= max_steps:
                break
            attempts += 1

            if states[cell_idx] != STATE_ACTIVE:
                continue

            rng_state, bit = _rng_rand_bit(rng_state)
            target = cell_idx + 1 if bit == 1 else cell_idx - 1
            if target < 0 or target >= n:
                continue

            out_of_order = (
                values[cell_idx] > values[target]
                if bit == 1
                else values[cell_idx] < values[target]
            )
            if not out_of_order or states[target] == STATE_IMMOVABLE:
                continue

            lo = cell_idx if cell_idx < target else target
            hi = lo + 1

            k_start = lo - 1 if lo > 0 else 0
            k_end = hi + 2 if hi + 2 <= n else n
            before_mv = 0
            for k in range(k_start, k_end):
                before_mv += _cell_can_move_honest(values, states, k, n)

            before_adj = _adj_local_triplet(values, lo, hi, n)

            v_lo = values[lo]
            values[lo] = values[hi]
            values[hi] = v_lo

            after_adj = _adj_local_triplet(values, lo, hi, n)
            cur_adj += after_adj - before_adj
            swaps += 1
            curve_adj[swaps] = cur_adj

            # Клетка переехала на target и продолжает свою пачку шагов оттуда
            cell_idx = target

            after_mv = 0
            for k in range(k_start, k_end):
                after_mv += _cell_can_move_honest(values, states, k, n)
            movable_cnt += after_mv - before_mv
            can_continue = movable_cnt > 0

    hit_guard = can_continue and attempts >= max_steps
    return curve_adj[: swaps + 1], swaps, hit_guard


CASES = [
    ("n100_plain", "Обычный массив из 100 (без преград)", 100, []),
    ("n403_3walls", "Массив 403, 3 приклеенных (4 куска по 100)", 403, [100, 201, 302]),
    ("n403_plain", "Обычный массив из 403 (без преград)", 403, []),
]


def _worker(task: tuple) -> tuple[str, int, float, int, int]:
    case_key, n, walls, burst, seed = task
    walls_arr = np.array(walls, dtype=np.int64)
    # Разные независимые зерна для разных режимов и прогонов
    seed_u64 = np.uint64((seed * 1_000_003 + burst * 97 + n * 13 + len(walls)) & 0xFFFFFFFFFFFFFFFF)
    curve_np, swaps, hit = _run_whole_array_burst_njit(
        n=n,
        wall_positions=walls_arr,
        seed_u64=seed_u64,
        burst=burst,
        max_steps=80_000_000,
    )
    dg = wandering_index_fixed(curve_np.tolist())
    return case_key, burst, dg, int(swaps), int(hit)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # Прогрев JIT
    _run_whole_array_burst_njit(12, np.array([4], dtype=np.int64), np.uint64(1), 2, 10_000)

    num_runs = 1000
    bursts = [1, 5, 10]
    workers = max(1, os.cpu_count() or 2)

    tasks = [
        (case_key, n, walls, b, s)
        for b in bursts
        for case_key, _label, n, walls in CASES
        for s in range(1, num_runs + 1)
    ]

    t0 = time.perf_counter()
    with Pool(processes=workers) as pool:
        rows = pool.map(_worker, tasks, chunksize=25)
    elapsed = round(time.perf_counter() - t0, 2)

    total_guard = sum(r[4] for r in rows)
    results_table: dict[str, dict] = {}

    for case_key, label, n, walls in CASES:
        results_table[case_key] = {
            "label": label,
            "n": n,
            "walls": walls,
            "by_burst": {},
        }
        for b in bursts:
            sel = [r for r in rows if r[0] == case_key and r[1] == b]
            dgs = [r[2] for r in sel]
            sws = [r[3] for r in sel]
            results_table[case_key]["by_burst"][str(b)] = {
                "dg_avg": round(statistics.fmean(dgs), 3),
                "dg_median": round(statistics.median(dgs), 3),
                "dg_std": round(statistics.pstdev(dgs), 3),
                "swaps_avg": round(statistics.fmean(sws), 0),
                "hit_max_steps": sum(r[4] for r in sel),
            }

    payload = {
        "num_runs_per_cell": num_runs,
        "bursts": bursts,
        "elapsed_sec": elapsed,
        "total_hit_max_steps": total_guard,
        "cases": results_table,
    }

    (RESULTS_DIR / "scale_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        f"ПРОВЕРКА: РАЗРЕЗАННЫЙ МАССИВ (4 КУСКА ПО 100) ПРОТИВ ОБЫЧНОГО МАССИВА НА 100",
        "================================================================================",
        f"По {num_runs} прогонов на режим | Индекс DG по всему массиву целиком | Время: {elapsed} с | Предохранитель: {total_guard}",
        "",
        f"{'Режим':<46} | {'B = 1':>7} | {'B = 5':>7} | {'B = 10':>7} | {'Обменов (B=1)':>13}",
        "-" * 92,
    ]
    for case_key, label, _n, _w in CASES:
        by_b = results_table[case_key]["by_burst"]
        lines.append(
            f"{label:<46} | "
            f"{by_b['1']['dg_avg']:>7.3f} | "
            f"{by_b['5']['dg_avg']:>7.3f} | "
            f"{by_b['10']['dg_avg']:>7.3f} | "
            f"{int(by_b['1']['swaps_avg']):>13}"
        )

    out_txt = "\n".join(lines)
    (RESULTS_DIR / "scale_check.txt").write_text(out_txt + "\n", encoding="utf-8")
    print(out_txt)


if __name__ == "__main__":
    main()
