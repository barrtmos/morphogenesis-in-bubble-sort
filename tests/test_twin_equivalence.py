"""Строгая проверка побитового и пошагового совпадения Эталона (Python) и Близнеца (Numba) — Этап 4."""

from __future__ import annotations

import math

from src.bubble_fast import run_batch_parallel, run_bubble_fast, warmup_jit
from src.bubble_ref import BubbleRunResult, run_bubble_experiment


def _assert_identical_runs(ref: BubbleRunResult, fast: BubbleRunResult) -> None:
    assert ref.initial_values == fast.initial_values
    assert ref.initial_states == fast.initial_states
    assert ref.final_values == fast.final_values
    assert ref.final_states == fast.final_states
    assert ref.actual_frozen_count == fast.actual_frozen_count
    assert ref.attempts == fast.attempts
    assert ref.swaps == fast.swaps
    assert ref.frozen_attempts == fast.frozen_attempts
    assert ref.hit_max_steps == fast.hit_max_steps

    # Каждая точка каждой из 4 кривых обязана совпадать шаг в шаг!
    assert ref.curve_adj_errors == fast.curve_adj_errors
    assert ref.curve_inversions == fast.curve_inversions
    assert ref.curve_spearman == fast.curve_spearman
    assert ref.curve_healthy_inv == fast.curve_healthy_inv

    assert ref.adj_dips_count == fast.adj_dips_count
    assert ref.inversions_dips_count == fast.inversions_dips_count
    assert ref.spearman_dips_count == fast.spearman_dips_count
    assert math.isclose(ref.wandering_fixed, fast.wandering_fixed, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(ref.wandering_authors_buggy, fast.wandering_authors_buggy, rel_tol=1e-12, abs_tol=1e-12)
    assert ref.spearman_plateaus_authors == fast.spearman_plateaus_authors


def test_numba_twin_matches_python_ref_on_320_runs() -> None:
    """Быстрый близнец на Numba совпадает с эталоном Python шаг в шаг (каждая точка всех 4 кривых) на 320 разных прогонах."""
    warmup_jit()
    total_checked = 0

    for n in (10, 30):
        for algo in ("cell", "classic"):
            for rules in ("honest", "authors"):
                for mode in ("movable", "immovable"):
                    for f_cnt in (0, 1, 2, 3):
                        for seed in range(1, 6):
                            ref = run_bubble_experiment(
                                n=n,
                                seed=seed,
                                frozen_count=f_cnt,
                                frozen_mode=mode,
                                algo_variant=algo,
                                rules_fidelity=rules,
                                max_steps=100_000,
                            )
                            fast = run_bubble_fast(
                                n=n,
                                seed=seed,
                                frozen_count=f_cnt,
                                frozen_mode=mode,
                                algo_variant=algo,
                                rules_fidelity=rules,
                                max_steps=100_000,
                            )
                            _assert_identical_runs(ref, fast)
                            total_checked += 1

    assert total_checked == 320


def test_numba_twin_matches_on_full_size_100_and_step_guard() -> None:
    """На полном размере статьи (N=100) и при срабатывании предохранителя шагов близнец Numba даёт 100% тот же результат, что и эталон."""
    for seed in range(1, 11):
        ref = run_bubble_experiment(
            n=100,
            seed=seed,
            frozen_count=2,
            frozen_mode="immovable",
            algo_variant="cell",
            rules_fidelity="honest",
            max_steps=400_000,
        )
        fast = run_bubble_fast(
            n=100,
            seed=seed,
            frozen_count=2,
            frozen_mode="immovable",
            algo_variant="cell",
            rules_fidelity="honest",
            max_steps=400_000,
        )
        _assert_identical_runs(ref, fast)

    # Проверка полного совпадения при обрыве по предохранителю шагов (max_steps)
    for seed in (1, 2, 3, 4, 5):
        ref_lim = run_bubble_experiment(n=50, seed=seed, frozen_count=1, max_steps=250)
        fast_lim = run_bubble_fast(n=50, seed=seed, frozen_count=1, max_steps=250)
        assert ref_lim.hit_max_steps is True
        _assert_identical_runs(ref_lim, fast_lim)


def test_parallel_batch_runner_and_guard_report() -> None:
    """Пакетный запуск на нескольких ядрах выдаёт точную статистику и считает срабатывания предохранителя шагов."""
    seeds = list(range(1, 65))
    batch = run_batch_parallel(
        seeds=seeds,
        n=40,
        frozen_count=1,
        frozen_mode="movable",
        algo_variant="cell",
        rules_fidelity="honest",
        max_steps=200_000,
        workers=2,
    )
    assert batch.num_runs == 64
    assert batch.hit_max_steps_count == 0
    assert all(inv == 0 for inv in batch.final_inversions)
    assert all(d == 0 for d in batch.inversions_dips_counts)
    assert all(d == 0 for d in batch.spearman_dips_counts)

    # Малый лимит шагов -> предохранитель обязан зафиксировать все упёршиеся прогоны
    batch_capped = run_batch_parallel(
        seeds=list(range(1, 17)),
        n=40,
        frozen_count=0,
        max_steps=20,
        workers=1,
    )
    assert batch_capped.hit_max_steps_count == 16
