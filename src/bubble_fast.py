"""Быстрый скомпилированный близнец пузырька на Numba (@njit) + пакетный запуск (Этап 4).

Повторяет логику эталона (src/bubble_ref.py) шаг в шаг, побитно совпадая по генератору
случайных чисел SplitMix64, итогам сортировки и каждой точке всех 4 кривых беспорядка.
Метрики и условие остановки пересчитываются локально вокруг переставленной пары за O(1).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from multiprocessing import Pool

import numpy as np
from numba import njit

from src.bubble_ref import BubbleRunResult
from src.metrics import (
    STATE_ACTIVE,
    STATE_IMMOVABLE,
    STATE_MOVABLE,
    count_dips,
    plateau_count_authors_spearman,
    wandering_index_authors_buggy,
    wandering_index_fixed,
)

GOLDEN_GAMMA_U64 = np.uint64(0x9E3779B97F4A7C15)
MUL1_U64 = np.uint64(0xBF58476D1CE4E5B9)
MUL2_U64 = np.uint64(0x94D049BB133111EB)
SHIFT30 = np.uint64(30)
SHIFT27 = np.uint64(27)
SHIFT31 = np.uint64(31)
ONE_U64 = np.uint64(1)


@njit(cache=True)
def _rng_next_u64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    """Один шаг SplitMix64 в беззнаковой 64-битной арифметике."""
    state = state + GOLDEN_GAMMA_U64
    z = state
    z = (z ^ (z >> SHIFT30)) * MUL1_U64
    z = (z ^ (z >> SHIFT27)) * MUL2_U64
    val = z ^ (z >> SHIFT31)
    return state, val


@njit(cache=True)
def _rng_rand_below(state: np.uint64, upper: int) -> tuple[np.uint64, np.int64]:
    if upper <= 1:
        return state, np.int64(0)
    state, raw = _rng_next_u64(state)
    return state, np.int64(raw % np.uint64(upper))


@njit(cache=True)
def _rng_rand_bit(state: np.uint64) -> tuple[np.uint64, np.int64]:
    state, raw = _rng_next_u64(state)
    return state, np.int64(raw & ONE_U64)


@njit(cache=True)
def _cell_can_move_honest(values: np.ndarray, states: np.ndarray, idx: int, n: int) -> int:
    if states[idx] != STATE_ACTIVE:
        return 0
    if idx > 0 and states[idx - 1] != STATE_IMMOVABLE and values[idx] < values[idx - 1]:
        return 1
    if idx + 1 < n and states[idx + 1] != STATE_IMMOVABLE and values[idx] > values[idx + 1]:
        return 1
    return 0


@njit(cache=True)
def _has_any_move_authors_njit(values: np.ndarray, states: np.ndarray, n: int) -> bool:
    for i in range(n):
        if states[i] != STATE_ACTIVE:
            continue
        if i > 0 and states[i - 1] == STATE_ACTIVE and values[i] < values[i - 1]:
            return True
        if i + 1 < n and states[i + 1] == STATE_ACTIVE and values[i] > values[i + 1]:
            return True
    return False


@njit(cache=True)
def _initial_metrics_njit(values: np.ndarray, states: np.ndarray, n: int) -> tuple[int, int, int, int]:
    adj = 0
    for i in range(1, n):
        if values[i] < values[i - 1]:
            adj += 1

    inv = 0
    for i in range(n):
        vi = values[i]
        for j in range(i + 1, n):
            if vi > values[j]:
                inv += 1

    sp = 0
    for i in range(n):
        diff = values[i] - (i + 1)
        sp += diff if diff >= 0 else -diff

    h_inv = 0
    for i in range(n):
        if states[i] == STATE_IMMOVABLE:
            continue
        vi = values[i]
        for j in range(i + 1, n):
            if states[j] != STATE_IMMOVABLE and vi > values[j]:
                h_inv += 1

    return adj, inv, sp, h_inv


@njit(cache=True)
def _adj_local_triplet(values: np.ndarray, lo: int, hi: int, n: int) -> int:
    """Считает соседские сбои только на трёх стыках вокруг пары (lo, hi = lo + 1)."""
    cnt = 0
    if lo > 0 and values[lo] < values[lo - 1]:
        cnt += 1
    if values[hi] < values[lo]:
        cnt += 1
    if hi + 1 < n and values[hi + 1] < values[hi]:
        cnt += 1
    return cnt


@njit(cache=True)
def _run_bubble_core_njit(
    n: int,
    seed_u64: np.uint64,
    frozen_count: int,
    is_immovable: bool,
    is_cell_algo: bool,
    is_honest_rules: bool,
    max_steps: int,
    check_every: int,
):
    """Скомпилированное ядро одного прогона пузырька с O(1) обновлением метрик."""
    rng_state = seed_u64

    values = np.empty(n, dtype=np.int64)
    for i in range(n):
        values[i] = i + 1

    # Тасование Фишера — Йетса (идентично SplitMix64.shuffle)
    for i in range(n - 1, 0, -1):
        rng_state, j = _rng_rand_below(rng_state, i + 1)
        tmp = values[i]
        values[i] = values[j]
        values[j] = tmp

    states = np.zeros(n, dtype=np.int64)
    if frozen_count > 0:
        f_state = STATE_IMMOVABLE if is_immovable else STATE_MOVABLE
        if is_honest_rules:
            pool = np.empty(n, dtype=np.int64)
            for i in range(n):
                pool[i] = i
            for k in range(frozen_count):
                rng_state, off = _rng_rand_below(rng_state, n - k)
                pick = k + off
                tmp = pool[k]
                pool[k] = pool[pick]
                pool[pick] = tmp
                states[pool[k]] = f_state
        else:
            for _ in range(frozen_count):
                rng_state, pos = _rng_rand_below(rng_state, n)
                states[pos] = f_state

    initial_values = values.copy()
    initial_states = states.copy()

    actual_frozen = 0
    for i in range(n):
        if states[i] != STATE_ACTIVE:
            actual_frozen += 1

    cur_adj, cur_inv, cur_sp, cur_hl = _initial_metrics_njit(values, states, n)

    # В пузырьке число обменов никогда не превышает начальное число инверсий <= n*(n-1)//2
    max_swaps = cur_inv + 1
    curve_adj = np.empty(max_swaps, dtype=np.int64)
    curve_inv = np.empty(max_swaps, dtype=np.int64)
    curve_sp = np.empty(max_swaps, dtype=np.int64)
    curve_hl = np.empty(max_swaps, dtype=np.int64)

    curve_adj[0] = cur_adj
    curve_inv[0] = cur_inv
    curve_sp[0] = cur_sp
    curve_hl[0] = cur_hl

    attempts = 0
    swaps = 0
    frozen_attempts = 0
    hit_max_steps = False

    if is_cell_algo:
        movable_cells_cnt = 0
        if is_honest_rules:
            for i in range(n):
                movable_cells_cnt += _cell_can_move_honest(values, states, i, n)
            can_continue = movable_cells_cnt > 0
        else:
            can_continue = _has_any_move_authors_njit(values, states, n)

        while can_continue and attempts < max_steps:
            attempts += 1
            rng_state, idx = _rng_rand_below(rng_state, n)

            if states[idx] == STATE_ACTIVE:
                rng_state, bit = _rng_rand_bit(rng_state)
                look_right = bit == 1
                target = idx + 1 if look_right else idx - 1
                if 0 <= target < n:
                    out_of_order = (
                        values[idx] > values[target]
                        if look_right
                        else values[idx] < values[target]
                    )
                    if out_of_order:
                        if states[target] == STATE_IMMOVABLE:
                            frozen_attempts += 1
                        else:
                            lo = idx if idx < target else target
                            hi = lo + 1

                            # O(1): снимаем локальные показатели ДО обмена
                            before_adj = _adj_local_triplet(values, lo, hi, n)
                            v_lo = values[lo]
                            v_hi = values[hi]
                            d_lo_before = v_lo - (lo + 1)
                            d_hi_before = v_hi - (hi + 1)
                            before_sp = (d_lo_before if d_lo_before >= 0 else -d_lo_before) + (
                                d_hi_before if d_hi_before >= 0 else -d_hi_before
                            )

                            k_start = lo - 1 if lo > 0 else 0
                            k_end = hi + 2 if hi + 2 <= n else n
                            before_mv = 0
                            if is_honest_rules:
                                for k in range(k_start, k_end):
                                    before_mv += _cell_can_move_honest(values, states, k, n)

                            # Обмен соседей
                            values[lo] = v_hi
                            values[hi] = v_lo
                            s_tmp = states[lo]
                            states[lo] = states[hi]
                            states[hi] = s_tmp
                            swaps += 1

                            # O(1): пересчитываем локальные показатели ПОСЛЕ обмена
                            after_adj = _adj_local_triplet(values, lo, hi, n)
                            d_lo_after = v_hi - (lo + 1)
                            d_hi_after = v_lo - (hi + 1)
                            after_sp = (d_lo_after if d_lo_after >= 0 else -d_lo_after) + (
                                d_hi_after if d_hi_after >= 0 else -d_hi_after
                            )

                            cur_adj += after_adj - before_adj
                            cur_inv -= 1
                            cur_sp += after_sp - before_sp
                            cur_hl -= 1  # оба участника обмена не приклеены (не IMMOVABLE)

                            curve_adj[swaps] = cur_adj
                            curve_inv[swaps] = cur_inv
                            curve_sp[swaps] = cur_sp
                            curve_hl[swaps] = cur_hl

                            if is_honest_rules:
                                after_mv = 0
                                for k in range(k_start, k_end):
                                    after_mv += _cell_can_move_honest(values, states, k, n)
                                movable_cells_cnt += after_mv - before_mv
                                can_continue = movable_cells_cnt > 0

            if not is_honest_rules and (attempts % check_every == 0):
                can_continue = _has_any_move_authors_njit(values, states, n)

        hit_max_steps = can_continue and attempts >= max_steps

    else:
        # Обычный школьный пузырёк (слева направо)
        for _pass in range(n):
            swapped_in_pass = False
            for i in range(n - 1):
                if attempts >= max_steps:
                    hit_max_steps = True
                    break
                attempts += 1

                if states[i] != STATE_ACTIVE:
                    if states[i] == STATE_IMMOVABLE and values[i] > values[i + 1]:
                        frozen_attempts += 1
                    continue

                if values[i] > values[i + 1]:
                    if states[i + 1] == STATE_IMMOVABLE:
                        frozen_attempts += 1
                    else:
                        lo = i
                        hi = i + 1
                        before_adj = _adj_local_triplet(values, lo, hi, n)
                        v_lo = values[lo]
                        v_hi = values[hi]
                        d_lo_before = v_lo - (lo + 1)
                        d_hi_before = v_hi - (hi + 1)
                        before_sp = (d_lo_before if d_lo_before >= 0 else -d_lo_before) + (
                            d_hi_before if d_hi_before >= 0 else -d_hi_before
                        )

                        values[lo] = v_hi
                        values[hi] = v_lo
                        s_tmp = states[lo]
                        states[lo] = states[hi]
                        states[hi] = s_tmp
                        swaps += 1
                        swapped_in_pass = True

                        after_adj = _adj_local_triplet(values, lo, hi, n)
                        d_lo_after = v_hi - (lo + 1)
                        d_hi_after = v_lo - (hi + 1)
                        after_sp = (d_lo_after if d_lo_after >= 0 else -d_lo_after) + (
                            d_hi_after if d_hi_after >= 0 else -d_hi_after
                        )

                        cur_adj += after_adj - before_adj
                        cur_inv -= 1
                        cur_sp += after_sp - before_sp
                        cur_hl -= 1

                        curve_adj[swaps] = cur_adj
                        curve_inv[swaps] = cur_inv
                        curve_sp[swaps] = cur_sp
                        curve_hl[swaps] = cur_hl

            if hit_max_steps or not swapped_in_pass:
                break

    length = swaps + 1
    return (
        initial_values,
        initial_states,
        values,
        states,
        actual_frozen,
        attempts,
        swaps,
        frozen_attempts,
        hit_max_steps,
        curve_adj[:length],
        curve_inv[:length],
        curve_sp[:length],
        curve_hl[:length],
    )


def run_bubble_fast(
    n: int = 20,
    seed: int = 1,
    frozen_count: int = 1,
    frozen_mode: str = "immovable",
    algo_variant: str = "cell",
    rules_fidelity: str = "honest",
    max_steps: int = 200_000,
    authors_check_interval: int | None = None,
) -> BubbleRunResult:
    """Запускает скомпилированный Numba-близнец и возвращает тот же BubbleRunResult, что и эталон."""
    if n < 2:
        raise ValueError("Размер шеренги n должен быть не меньше 2.")
    if not (0 <= frozen_count <= n):
        raise ValueError("Число поломок frozen_count должно быть в пределах 0..n.")
    if frozen_mode not in ("movable", "immovable"):
        raise ValueError("frozen_mode должен быть 'movable' или 'immovable'.")
    if algo_variant not in ("cell", "classic"):
        raise ValueError("algo_variant должен быть 'cell' или 'classic'.")
    if rules_fidelity not in ("honest", "authors"):
        raise ValueError("rules_fidelity должен быть 'honest' или 'authors'.")

    seed_u64 = np.uint64(int(seed) & 0xFFFFFFFFFFFFFFFF)
    check_every = authors_check_interval if authors_check_interval is not None else max(10, 2 * n)

    (
        init_vals,
        init_states,
        fin_vals,
        fin_states,
        actual_frozen,
        attempts,
        swaps,
        frozen_attempts,
        hit_max_steps,
        c_adj_np,
        c_inv_np,
        c_sp_np,
        c_hl_np,
    ) = _run_bubble_core_njit(
        n=n,
        seed_u64=seed_u64,
        frozen_count=frozen_count,
        is_immovable=(frozen_mode == "immovable"),
        is_cell_algo=(algo_variant == "cell"),
        is_honest_rules=(rules_fidelity == "honest"),
        max_steps=max_steps,
        check_every=check_every,
    )

    c_adj = c_adj_np.tolist()
    c_inv = c_inv_np.tolist()
    c_sp = c_sp_np.tolist()
    c_hl = c_hl_np.tolist()

    return BubbleRunResult(
        n=n,
        seed=seed,
        algo_variant=algo_variant,
        frozen_count=frozen_count,
        actual_frozen_count=int(actual_frozen),
        frozen_mode=frozen_mode,
        rules_fidelity=rules_fidelity,
        max_steps=max_steps,
        initial_values=init_vals.tolist(),
        initial_states=init_states.tolist(),
        final_values=fin_vals.tolist(),
        final_states=fin_states.tolist(),
        attempts=int(attempts),
        swaps=int(swaps),
        frozen_attempts=int(frozen_attempts),
        hit_max_steps=bool(hit_max_steps),
        curve_adj_errors=c_adj,
        curve_inversions=c_inv,
        curve_spearman=c_sp,
        curve_healthy_inv=c_hl,
        adj_dips_count=count_dips(c_adj),
        inversions_dips_count=count_dips(c_inv),
        spearman_dips_count=count_dips(c_sp),
        wandering_fixed=wandering_index_fixed(c_adj),
        wandering_authors_buggy=wandering_index_authors_buggy(c_adj),
        spearman_plateaus_authors=plateau_count_authors_spearman(c_sp),
        steps=None,
    )


@dataclass
class BatchSummary:
    """Сводка массовой серии прогонов (с обязательным отчётом по предохранителю шагов)."""

    num_runs: int
    n: int
    algo_variant: str
    frozen_count: int
    frozen_mode: str
    rules_fidelity: str
    max_steps: int

    hit_max_steps_count: int
    final_adj_errors: list[int]
    final_inversions: list[int]
    final_spearman: list[int]
    final_on_own_place: list[int]
    adj_dips_counts: list[int]
    inversions_dips_counts: list[int]
    spearman_dips_counts: list[int]
    wandering_fixed_list: list[float]
    wandering_authors_buggy_list: list[float]
    spearman_plateaus_list: list[int]


def _worker_single_summary(args: tuple) -> tuple:
    n, seed, frozen_count, frozen_mode, algo_variant, rules_fidelity, max_steps = args
    r = run_bubble_fast(
        n=n,
        seed=seed,
        frozen_count=frozen_count,
        frozen_mode=frozen_mode,
        algo_variant=algo_variant,
        rules_fidelity=rules_fidelity,
        max_steps=max_steps,
    )
    on_place = sum(1 for i, v in enumerate(r.final_values) if v == i + 1)
    return (
        int(r.hit_max_steps),
        r.curve_adj_errors[-1],
        r.curve_inversions[-1],
        r.curve_spearman[-1],
        on_place,
        r.adj_dips_count,
        r.inversions_dips_count,
        r.spearman_dips_count,
        r.wandering_fixed,
        r.wandering_authors_buggy,
        r.spearman_plateaus_authors,
    )


def warmup_jit() -> None:
    """Прогревает компилятор Numba на крошечном прогоне перед замером скорости или пулом."""
    run_bubble_fast(n=6, seed=1, frozen_count=1, frozen_mode="movable", algo_variant="cell")
    run_bubble_fast(n=6, seed=1, frozen_count=1, frozen_mode="immovable", algo_variant="classic")


def run_batch_parallel(
    seeds: list[int],
    n: int = 100,
    frozen_count: int = 1,
    frozen_mode: str = "immovable",
    algo_variant: str = "cell",
    rules_fidelity: str = "honest",
    max_steps: int = 500_000,
    workers: int | None = None,
) -> BatchSummary:
    """Массовый параллельный прогон на всех ядрах процессора через multiprocessing.Pool."""
    warmup_jit()
    tasks = [
        (n, int(s), frozen_count, frozen_mode, algo_variant, rules_fidelity, max_steps)
        for s in seeds
    ]
    n_workers = workers if workers is not None else max(1, (os.cpu_count() or 2))

    if n_workers == 1 or len(tasks) < 32:
        rows = [_worker_single_summary(t) for t in tasks]
    else:
        with Pool(processes=n_workers) as pool:
            rows = pool.map(_worker_single_summary, tasks, chunksize=max(8, len(tasks) // (n_workers * 4)))

    return BatchSummary(
        num_runs=len(rows),
        n=n,
        algo_variant=algo_variant,
        frozen_count=frozen_count,
        frozen_mode=frozen_mode,
        rules_fidelity=rules_fidelity,
        max_steps=max_steps,
        hit_max_steps_count=sum(r[0] for r in rows),
        final_adj_errors=[r[1] for r in rows],
        final_inversions=[r[2] for r in rows],
        final_spearman=[r[3] for r in rows],
        final_on_own_place=[r[4] for r in rows],
        adj_dips_counts=[r[5] for r in rows],
        inversions_dips_counts=[r[6] for r in rows],
        spearman_dips_counts=[r[7] for r in rows],
        wandering_fixed_list=[r[8] for r in rows],
        wandering_authors_buggy_list=[r[9] for r in rows],
        spearman_plateaus_list=[r[10] for r in rows],
    )
