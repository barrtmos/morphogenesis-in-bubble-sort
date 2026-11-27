"""Чистый читаемый эталон сортировки пузырьком на Python (Этап 3).

В этом модуле специально нет никаких скрытых трюков и внешних библиотек:
вся логика выбора клетки, поломки и обмена видна как на ладони в несколько десятков строк.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.metrics import (
    STATE_ACTIVE,
    STATE_IMMOVABLE,
    STATE_MOVABLE,
    compute_all_metrics,
    count_dips,
    plateau_count_authors_spearman,
    wandering_index_authors_buggy,
    wandering_index_fixed,
)
from src.rng import SplitMix64


@dataclass
class BubbleRunResult:
    """Полный результат одного прогона пузырька."""

    n: int
    seed: int
    algo_variant: str        # "cell" (клеточный) | "classic" (обычный школьный)
    frozen_count: int        # сколько поломок заказывали
    actual_frozen_count: int # сколько реально сломалось (в режиме авторов бывают дубли)
    frozen_mode: str         # "movable" (толкаемая) | "immovable" (приклеенная)
    rules_fidelity: str      # "honest" (честные) | "authors" (с особенностями кода авторов)
    max_steps: int

    initial_values: list[int]
    initial_states: list[int]
    final_values: list[int]
    final_states: list[int]

    attempts: int            # всего попыток хода
    swaps: int               # реальных перестановок соседей
    frozen_attempts: int     # сколько раз упёрлись в приклеенную стену
    hit_max_steps: bool      # сработал ли предохранитель по числу шагов

    # Кривые всех 4 линеек беспорядка (длина = swaps + 1: старт + после каждого обмена)
    curve_adj_errors: list[int]
    curve_inversions: list[int]
    curve_spearman: list[int]
    curve_healthy_inv: list[int]

    # Сводные показатели «нырков»
    adj_dips_count: int
    inversions_dips_count: int
    spearman_dips_count: int
    wandering_fixed: float
    wandering_authors_buggy: float
    spearman_plateaus_authors: int

    # Подробные кадры для плеера Визуального стенда (если record_trajectory=True)
    steps: list[dict] | None = None


def has_any_valid_move_honest(values: list[int], states: list[int]) -> bool:
    """Честная проверка: остался ли в шеренге хотя бы один реально возможный обмен."""
    n = len(values)
    for i in range(n):
        if states[i] != STATE_ACTIVE:
            continue
        if i > 0 and states[i - 1] != STATE_IMMOVABLE and values[i] < values[i - 1]:
            return True
        if i + 1 < n and states[i + 1] != STATE_IMMOVABLE and values[i] > values[i + 1]:
            return True
    return False


def has_any_move_authors(values: list[int], states: list[int]) -> bool:
    """Проверка остановки как в коде авторов (BubbleSortCell.should_move).

    Клетка проверяет только живых (ACTIVE) соседей и полностью игнорирует FREEZE-соседей.
    Из-за этого при «толкаемой» поломке сортировка может остановиться раньше времени,
    если живые клетки уже выстроились относительно своих живых соседей.
    """
    n = len(values)
    for i in range(n):
        if states[i] != STATE_ACTIVE:
            continue
        if i > 0 and states[i - 1] == STATE_ACTIVE and values[i] < values[i - 1]:
            return True
        if i + 1 < n and states[i + 1] == STATE_ACTIVE and values[i] > values[i + 1]:
            return True
    return False


def prepare_initial_lineup(
    n: int,
    seed: int,
    frozen_count: int,
    frozen_mode: str,
    rules_fidelity: str,
) -> tuple[list[int], list[int], SplitMix64]:
    """Создаёт перемешанную шеренгу 1..N и расставляет поломки по заданным правилам."""
    if n < 2:
        raise ValueError("Размер шеренги n должен быть не меньше 2.")
    if not (0 <= frozen_count <= n):
        raise ValueError("Число поломок frozen_count должно быть в пределах 0..n.")
    if frozen_mode not in ("movable", "immovable"):
        raise ValueError("frozen_mode должен быть 'movable' или 'immovable'.")
    if rules_fidelity not in ("honest", "authors"):
        raise ValueError("rules_fidelity должен быть 'honest' или 'authors'.")

    rng = SplitMix64(seed)
    values = list(range(1, n + 1))
    rng.shuffle(values)

    states = [STATE_ACTIVE] * n
    if frozen_count > 0:
        f_state = STATE_IMMOVABLE if frozen_mode == "immovable" else STATE_MOVABLE
        if rules_fidelity == "honest":
            # Строго уникальные позиции без повторов (частичное перемешивание индексов)
            pool = list(range(n))
            for k in range(frozen_count):
                pick = k + rng.rand_below(n - k)
                pool[k], pool[pick] = pool[pick], pool[k]
                states[pool[k]] = f_state
        else:
            # Как в коде авторов: независимые тычки random.randint (возможны совпадения!)
            for _ in range(frozen_count):
                pos = rng.rand_below(n)
                states[pos] = f_state

    return values, states, rng


def run_bubble_experiment(
    n: int = 20,
    seed: int = 1,
    frozen_count: int = 1,
    frozen_mode: str = "immovable",
    algo_variant: str = "cell",
    rules_fidelity: str = "honest",
    max_steps: int = 200_000,
    authors_check_interval: int | None = None,
    record_trajectory: bool = False,
) -> BubbleRunResult:
    """Запускает один прогон пузырька и возвращает все метрики (и историю шагов для стенда)."""
    if algo_variant not in ("cell", "classic"):
        raise ValueError("algo_variant должен быть 'cell' или 'classic'.")

    values, states, rng = prepare_initial_lineup(
        n=n,
        seed=seed,
        frozen_count=frozen_count,
        frozen_mode=frozen_mode,
        rules_fidelity=rules_fidelity,
    )
    initial_values = list(values)
    initial_states = list(states)
    actual_frozen = sum(1 for s in states if s != STATE_ACTIVE)

    m0 = compute_all_metrics(values, states)
    curve_adj = [m0["adj_errors"]]
    curve_inv = [m0["inversions"]]
    curve_sp = [m0["spearman"]]
    curve_hl = [m0["healthy_inv"]]

    steps_log: list[dict] | None = None
    if record_trajectory:
        steps_log = [
            {
                "step": 0,
                "values": list(values),
                "states": list(states),
                "swap": None,
                "blocked": None,
                "dip": False,
                "plateau_spearman": False,
                "metrics": dict(m0),
                "note": _format_start_note(n, seed, actual_frozen, frozen_count, frozen_mode, algo_variant),
            }
        ]

    attempts = 0
    swaps = 0
    frozen_attempts = 0
    shown_blocks = 0

    if algo_variant == "cell":
        check_every = authors_check_interval if authors_check_interval is not None else max(10, 2 * n)
        can_continue = (
            has_any_valid_move_honest(values, states)
            if rules_fidelity == "honest"
            else has_any_move_authors(values, states)
        )

        while can_continue and attempts < max_steps:
            attempts += 1
            idx = rng.rand_below(n)
            did_swap = False

            if states[idx] == STATE_ACTIVE:
                look_right = rng.rand_bit() == 1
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
                            if steps_log is not None and shown_blocks < 3:
                                shown_blocks += 1
                                steps_log.append(
                                    {
                                        "step": len(steps_log),
                                        "values": list(values),
                                        "states": list(states),
                                        "swap": None,
                                        "blocked": [idx, target],
                                        "dip": False,
                                        "plateau_spearman": False,
                                        "metrics": dict(
                                            {
                                                "adj_errors": curve_adj[-1],
                                                "inversions": curve_inv[-1],
                                                "spearman": curve_sp[-1],
                                                "healthy_inv": curve_hl[-1],
                                            }
                                        ),
                                        "note": (
                                            f"Участник с ростом {values[idx]} (место №{idx + 1}) попытался "
                                            f"сдвинуть приклеенного №{target + 1} (рост {values[target]}), "
                                            f"но стена не двигается."
                                        ),
                                    }
                                )
                        else:
                            v_actor, v_other = values[idx], values[target]
                            involved_movable = states[target] == STATE_MOVABLE
                            values[idx], values[target] = values[target], values[idx]
                            states[idx], states[target] = states[target], states[idx]
                            swaps += 1
                            did_swap = True

                            m = compute_all_metrics(values, states)
                            is_dip = m["adj_errors"] > curve_adj[-1]
                            is_plat = m["spearman"] == curve_sp[-1]
                            prev_adj, prev_inv = curve_adj[-1], curve_inv[-1]

                            curve_adj.append(m["adj_errors"])
                            curve_inv.append(m["inversions"])
                            curve_sp.append(m["spearman"])
                            curve_hl.append(m["healthy_inv"])

                            if steps_log is not None:
                                lo_i, hi_i = (idx, target) if idx < target else (target, idx)
                                steps_log.append(
                                    {
                                        "step": len(steps_log),
                                        "values": list(values),
                                        "states": list(states),
                                        "swap": [lo_i, hi_i],
                                        "blocked": None,
                                        "dip": is_dip,
                                        "plateau_spearman": is_plat,
                                        "metrics": m,
                                        "note": _format_swap_note(
                                            v_actor,
                                            v_other,
                                            lo_i,
                                            hi_i,
                                            involved_movable,
                                            is_dip,
                                            prev_adj,
                                            m["adj_errors"],
                                            prev_inv,
                                            m["inversions"],
                                        ),
                                    }
                                )

            if rules_fidelity == "honest":
                if did_swap:
                    can_continue = has_any_valid_move_honest(values, states)
            else:
                # Имитация периодического опроса no_cells_should_move раз в окно шагов
                if attempts % check_every == 0:
                    can_continue = has_any_move_authors(values, states)

        hit_max_steps = can_continue and attempts >= max_steps

    else:
        # Обычный школьный пузырёк: внешний учитель идёт слева направо по парам (i, i + 1)
        hit_max_steps = False
        for _pass in range(n):
            swapped_in_pass = False
            for i in range(n - 1):
                if attempts >= max_steps:
                    hit_max_steps = True
                    break
                attempts += 1

                # Инициатором проверки пары (i, i + 1) выступает левый элемент i
                if states[i] != STATE_ACTIVE:
                    if states[i] == STATE_IMMOVABLE and values[i] > values[i + 1]:
                        frozen_attempts += 1
                    continue

                if values[i] > values[i + 1]:
                    if states[i + 1] == STATE_IMMOVABLE:
                        frozen_attempts += 1
                        if steps_log is not None and shown_blocks < 3:
                            shown_blocks += 1
                            steps_log.append(
                                {
                                    "step": len(steps_log),
                                    "values": list(values),
                                    "states": list(states),
                                    "swap": None,
                                    "blocked": [i, i + 1],
                                    "dip": False,
                                    "plateau_spearman": False,
                                    "metrics": {
                                        "adj_errors": curve_adj[-1],
                                        "inversions": curve_inv[-1],
                                        "spearman": curve_sp[-1],
                                        "healthy_inv": curve_hl[-1],
                                    },
                                    "note": (
                                        f"Школьный проход слева направо: участник {values[i]} (№{i + 1}) "
                                        f"упёрся в приклеенную стену №{i + 2} (рост {values[i + 1]})."
                                    ),
                                }
                            )
                    else:
                        v_actor, v_other = values[i], values[i + 1]
                        involved_movable = states[i + 1] == STATE_MOVABLE
                        values[i], values[i + 1] = values[i + 1], values[i]
                        states[i], states[i + 1] = states[i + 1], states[i]
                        swaps += 1
                        swapped_in_pass = True

                        m = compute_all_metrics(values, states)
                        is_dip = m["adj_errors"] > curve_adj[-1]
                        is_plat = m["spearman"] == curve_sp[-1]
                        prev_adj, prev_inv = curve_adj[-1], curve_inv[-1]

                        curve_adj.append(m["adj_errors"])
                        curve_inv.append(m["inversions"])
                        curve_sp.append(m["spearman"])
                        curve_hl.append(m["healthy_inv"])

                        if steps_log is not None:
                            steps_log.append(
                                {
                                    "step": len(steps_log),
                                    "values": list(values),
                                    "states": list(states),
                                    "swap": [i, i + 1],
                                    "blocked": None,
                                    "dip": is_dip,
                                    "plateau_spearman": is_plat,
                                    "metrics": m,
                                    "note": _format_swap_note(
                                        v_actor,
                                        v_other,
                                        i,
                                        i + 1,
                                        involved_movable,
                                        is_dip,
                                        prev_adj,
                                        m["adj_errors"],
                                        prev_inv,
                                        m["inversions"],
                                    ),
                                }
                            )
            if hit_max_steps or not swapped_in_pass:
                break

    if steps_log is not None and len(steps_log) > 1:
        steps_log[-1]["note"] = (
            steps_log[-1]["note"]
            + f" [Итог: обменов = {swaps}, сбои соседей = {curve_adj[-1]}, "
            f"перепутано пар = {curve_inv[-1]}, Спирмен = {curve_sp[-1]}]"
        )

    return BubbleRunResult(
        n=n,
        seed=seed,
        algo_variant=algo_variant,
        frozen_count=frozen_count,
        actual_frozen_count=actual_frozen,
        frozen_mode=frozen_mode,
        rules_fidelity=rules_fidelity,
        max_steps=max_steps,
        initial_values=initial_values,
        initial_states=initial_states,
        final_values=list(values),
        final_states=list(states),
        attempts=attempts,
        swaps=swaps,
        frozen_attempts=frozen_attempts,
        hit_max_steps=hit_max_steps,
        curve_adj_errors=curve_adj,
        curve_inversions=curve_inv,
        curve_spearman=curve_sp,
        curve_healthy_inv=curve_hl,
        adj_dips_count=count_dips(curve_adj),
        inversions_dips_count=count_dips(curve_inv),
        spearman_dips_count=count_dips(curve_sp),
        wandering_fixed=wandering_index_fixed(curve_adj),
        wandering_authors_buggy=wandering_index_authors_buggy(curve_adj),
        spearman_plateaus_authors=plateau_count_authors_spearman(curve_sp),
        steps=steps_log,
    )


def result_to_stand_demo(res: BubbleRunResult) -> dict:
    """Упаковывает результат эталонного прогона в формат плеера Визуального стенда."""
    algo_lbl = "Клеточный пузырёк" if res.algo_variant == "cell" else "Школьный пузырёк"
    if res.frozen_count == 0:
        f_lbl = "без поломок"
    else:
        kind = "приклеенных 🔒" if res.frozen_mode == "immovable" else "пассивных 💤"
        f_lbl = f"{res.actual_frozen_count} {kind}"
        if res.actual_frozen_count != res.frozen_count:
            f_lbl += f" (заказано {res.frozen_count}, совпали индексы!)"
    rules_lbl = "честные правила" if res.rules_fidelity == "honest" else "режим кода авторов"

    run_id = (
        f"ref_n{res.n}_s{res.seed}_{res.algo_variant}_"
        f"f{res.frozen_count}_{res.frozen_mode}_{res.rules_fidelity}"
    )
    title = f"Эталон: N={res.n}, расклад №{res.seed} | {algo_lbl}, {f_lbl} ({rules_lbl})"
    watch_hint = (
        f"Итог прогона за {res.swaps} обменов ({res.attempts} попыток): "
        f"сбои соседей = {res.curve_adj_errors[-1]}, перепутано пар = {res.curve_inversions[-1]}, "
        f"Спирмен = {res.curve_spearman[-1]}. "
        f"Ложных «нырков» соседской линейки: {res.adj_dips_count} "
        f"(у перепутанных пар и Спирмена ухудшений: {res.inversions_dips_count} и {res.spearman_dips_count})."
    )
    return {
        "id": run_id,
        "title": title,
        "short_title": title,
        "watch_hint": watch_hint,
        "n": res.n,
        "steps": res.steps or [],
    }


def _format_start_note(
    n: int,
    seed: int,
    actual_frozen: int,
    frozen_count: int,
    frozen_mode: str,
    algo_variant: str,
) -> str:
    algo = "Клеточный пузырёк" if algo_variant == "cell" else "Школьный пузырёк (слева направо)"
    if frozen_count == 0:
        return f"Старт ({algo}, N={n}, расклад №{seed}): все участники исправны."
    kind = "приклеено к полу 🔒" if frozen_mode == "immovable" else "пассивных (толкаемых) 💤"
    dup_info = (
        f" (запрашивали {frozen_count}, но случайный выбор попал дважды в одну клетку!)"
        if actual_frozen != frozen_count
        else ""
    )
    return f"Старт ({algo}, N={n}, расклад №{seed}): {actual_frozen} {kind}{dup_info}."


def _format_swap_note(
    v_actor: int,
    v_other: int,
    lo_i: int,
    hi_i: int,
    involved_movable: bool,
    is_dip: bool,
    prev_adj: int,
    new_adj: int,
    prev_inv: int,
    new_inv: int,
) -> str:
    if involved_movable:
        return (
            f"Живой участник (рост {v_actor}) поменялся местами с пассивным участником "
            f"(рост {v_other}) на местах №{lo_i + 1} и №{hi_i + 1}."
        )
    if is_dip:
        return (
            f"ЛОЖНЫЙ «НЫРОК»: обмен {v_actor} и {v_other} (№{lo_i + 1} и №{hi_i + 1}). "
            f"Линейка авторов выросла ({prev_adj} -> {new_adj}), хотя перепутанных пар "
            f"стало строго меньше ({prev_inv} -> {new_inv})!"
        )
    return f"Обмен участников {v_actor} и {v_other} на местах №{lo_i + 1} и №{hi_i + 1}."
