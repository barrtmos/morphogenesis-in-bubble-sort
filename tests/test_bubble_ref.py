"""Модульные проверки эталонного движка пузырька на чистом Python (Этап 3)."""

from __future__ import annotations

from src.bubble_ref import run_bubble_experiment
from src.metrics import (
    STATE_ACTIVE,
    STATE_IMMOVABLE,
    adj_errors,
    count_dips,
    inversions,
    plateau_count_authors_spearman,
    spearman_distance,
    wandering_index_authors_buggy,
    wandering_index_fixed,
)
from src.rng import SplitMix64


def test_rng_reproducibility() -> None:
    """Генератор SplitMix64 выдаёт строго одинаковую цепочку чисел и перемешивание при одном номере расклада."""
    g1 = SplitMix64(12345)
    g2 = SplitMix64(12345)
    seq1 = [g1.next_u64() for _ in range(50)]
    seq2 = [g2.next_u64() for _ in range(50)]
    assert seq1 == seq2

    a1 = list(range(1, 31))
    a2 = list(range(1, 31))
    g1.shuffle(a1)
    g2.shuffle(a2)
    assert a1 == a2
    assert sorted(a1) == list(range(1, 31))


def test_healthy_bubble_sorts_completely() -> None:
    """Без поломок и клеточный, и школьный пузырёк выстраивают шеренгу идеально (все 4 линейки = 0)."""
    for variant in ("cell", "classic"):
        for seed in range(1, 15):
            res = run_bubble_experiment(
                n=20,
                seed=seed,
                frozen_count=0,
                algo_variant=variant,
            )
            assert not res.hit_max_steps
            assert res.final_values == list(range(1, 21))
            assert res.curve_adj_errors[-1] == 0
            assert res.curve_inversions[-1] == 0
            assert res.curve_spearman[-1] == 0
            assert res.curve_healthy_inv[-1] == 0


def test_movable_frozen_sorted_by_cell_bubble() -> None:
    """При 1 пассивной поломке ряд всегда собирается в 0 ошибок, а при 2–3 сбой возможен только если две пассивные клетки уткнулись друг в друга."""
    # При ровно 1 пассивной клетке у неё все соседи живые -> 100% идеальная сборка всегда
    for seed in range(1, 25):
        res = run_bubble_experiment(
            n=20,
            seed=seed,
            frozen_count=1,
            frozen_mode="movable",
            algo_variant="cell",
            rules_fidelity="honest",
        )
        assert not res.hit_max_steps
        assert res.actual_frozen_count == 1
        assert res.final_values == list(range(1, 21))
        assert res.curve_inversions[-1] == 0
        assert res.curve_spearman[-1] == 0

    # При 2–3 пассивных клетках любой оставшийся соседский сбой обязан быть парой из ДВУХ пассивных клеток подряд
    saw_mutual_block = False
    for frozen_cnt in (2, 3):
        for seed in range(1, 20):
            res = run_bubble_experiment(
                n=20,
                seed=seed,
                frozen_count=frozen_cnt,
                frozen_mode="movable",
                algo_variant="cell",
                rules_fidelity="honest",
            )
            assert not res.hit_max_steps
            for i in range(1, res.n):
                if res.final_values[i] < res.final_values[i - 1]:
                    saw_mutual_block = True
                    assert res.final_states[i - 1] != STATE_ACTIVE
                    assert res.final_states[i] != STATE_ACTIVE
    assert saw_mutual_block


def test_immovable_wall_blocks_crossing() -> None:
    """Приклеенная к полу клетка никогда не сдвигается со старта, а числа слева и справа никогда не проходят сквозь стену."""
    for seed in range(1, 20):
        res = run_bubble_experiment(
            n=22,
            seed=seed,
            frozen_count=1,
            frozen_mode="immovable",
            algo_variant="cell",
            rules_fidelity="honest",
        )
        wall_idx = res.initial_states.index(STATE_IMMOVABLE)
        assert res.final_states[wall_idx] == STATE_IMMOVABLE
        assert res.final_values[wall_idx] == res.initial_values[wall_idx]

        # Набор чисел слева от стены и справа от стены остаётся неизменным, но отсортированным внутри своей части
        left_before = sorted(res.initial_values[:wall_idx])
        right_before = sorted(res.initial_values[wall_idx + 1 :])
        assert res.final_values[:wall_idx] == left_before
        assert res.final_values[wall_idx + 1 :] == right_before

        # При этом соседских сбоев в конце не больше 2 (только на стыках со стеной!)
        assert res.curve_adj_errors[-1] <= 2


def test_inversions_and_spearman_never_worsen() -> None:
    """На 80 случайных прогонах всех режимов перепутанные пары падают ровно на 1 за обмен, а Спирмен ни разу не растёт."""
    for mode in ("movable", "immovable"):
        for f_cnt in (0, 1, 2, 3):
            for seed in range(1, 11):
                res = run_bubble_experiment(
                    n=25,
                    seed=seed,
                    frozen_count=f_cnt,
                    frozen_mode=mode,
                    algo_variant="cell",
                )
                # 1) Инверсии падают строго на 1 на каждом обмене
                for t in range(1, len(res.curve_inversions)):
                    assert res.curve_inversions[t] == res.curve_inversions[t - 1] - 1
                assert res.inversions_dips_count == 0

                # 2) Расстояние Спирмена меняется только на -2 или 0 (никогда не ухудшается!)
                for t in range(1, len(res.curve_spearman)):
                    delta = res.curve_spearman[t] - res.curve_spearman[t - 1]
                    assert delta in (-2, 0)
                assert res.spearman_dips_count == 0


def test_adjacent_metric_creates_false_dips_and_formulas() -> None:
    """Соседская линейка авторов даёт ложный нырок на [3, 4, 1, 2] -> [3, 1, 4, 2], а формулы нырков и бага авторов работают точно."""
    before = [3, 4, 1, 2]
    after = [3, 1, 4, 2]

    assert adj_errors(before) == 1
    assert adj_errors(after) == 2  # Соседская линейка выросла!
    assert inversions(after) < inversions(before)  # 3 < 4
    assert spearman_distance(after) < spearman_distance(before)  # 6 < 8

    # Проверка формулы нырков и бага с делением на n в конце кривой
    curve_ending_with_uptick = [10, 6, 8, 2, 3]
    assert count_dips(curve_ending_with_uptick) == 2
    # Первый эпизод: рост +2 (6->8), затем спад -6 (8->2) => выигрыш (6 - 2)/2 = 2.0; затем одиночный +1 в конце
    assert wandering_index_fixed(curve_ending_with_uptick) == 2.0
    assert wandering_index_authors_buggy(curve_ending_with_uptick) == 2.0  # при n=1 совпадает

    # При двух эпизодах + одиночном подъёме в конце баг авторов не делит сумму на n=2!
    curve_two_dips_plus_tail = [12, 8, 10, 4, 6, 0, 1]
    # Эпизод 1: +2, -6 -> (6-2)/2 = 2.0; Эпизод 2: +2, -6 -> 2.0; среднее = 2.0, а сумма без деления = 4.0
    assert wandering_index_fixed(curve_two_dips_plus_tail) == 2.0
    assert wandering_index_authors_buggy(curve_two_dips_plus_tail) == 4.0

    # Плато Спирмена: [10, 8, 8, 6, 4, 4, 2] -> 2 плоских участка перед снижением
    assert plateau_count_authors_spearman([10, 8, 8, 6, 4, 4, 2]) == 2


def test_authors_mode_quirks_and_step_guard() -> None:
    """Режим авторов воспроизводит дубли индексов поломок, а предохранитель шагов штатно срабатывает при малом лимите."""
    # На серии из 40 запусков при N=10 и заказе 3 поломок в режиме авторов неизбежно встречаются дубли индексов
    saw_duplicate_pick = False
    for seed in range(1, 41):
        res = run_bubble_experiment(
            n=10,
            seed=seed,
            frozen_count=3,
            frozen_mode="immovable",
            rules_fidelity="authors",
        )
        assert res.actual_frozen_count <= 3
        if res.actual_frozen_count < 3:
            saw_duplicate_pick = True
    assert saw_duplicate_pick

    # Проверка срабатывания предохранителя шагов
    res_limited = run_bubble_experiment(n=25, seed=7, frozen_count=0, max_steps=5)
    assert res_limited.hit_max_steps is True
    assert res_limited.attempts == 5
