"""Демонстрационные сценарии для Визуального стенда (Этап 2).

Формируют честные пошаговые записи пузырька на коротких рядах (4 и 12 столбиков),
чтобы сразу проверить глазами интерфейс стенда: пошаговый плеер, подсветку
«нырков», поведение приклеенной и толкаемой клетки и сравнение двух рядов бок о бок.
"""

from __future__ import annotations

STATE_ACTIVE = 0     # Исправный участник
STATE_MOVABLE = 1    # Сломан: сам не ходит, но соседи могут двигать («толкаемый»)
STATE_IMMOVABLE = 2  # Сломан: намертво приклеен к полу («стена»)


def compute_metrics(values: list[int], states: list[int]) -> dict[str, int]:
    """Считает 4 линейки беспорядка для шеренги из чисел 1..N."""
    n = len(values)

    # 1. Линейка авторов: сколько раз правый сосед оказался ниже левого
    adj_errors = 0
    for i in range(1, n):
        if values[i] < values[i - 1]:
            adj_errors += 1

    # 2. Глобальные инверсии: сколько всего пар во всей шеренге стоят не по росту
    inversions = 0
    for i in range(n):
        vi = values[i]
        for j in range(i + 1, n):
            if vi > values[j]:
                inversions += 1

    # 3. Суммарное расстояние до своих законных мест (1..N) — расстояние Спирмена
    spearman = 0
    for i, v in enumerate(values):
        spearman += abs(v - (i + 1))

    # 4. Перепутанные пары только среди исправных (если вычеркнуть приклеенные стены)
    healthy_vals = [v for v, s in zip(values, states) if s != STATE_IMMOVABLE]
    healthy_inv = 0
    m = len(healthy_vals)
    for i in range(m):
        vi = healthy_vals[i]
        for j in range(i + 1, m):
            if vi > healthy_vals[j]:
                healthy_inv += 1

    return {
        "adj_errors": adj_errors,
        "inversions": inversions,
        "spearman": spearman,
        "healthy_inv": healthy_inv,
    }


def _make_step(
    step_idx: int,
    values: list[int],
    states: list[int],
    swap: list[int] | None = None,
    blocked: list[int] | None = None,
    note: str = "",
    prev_metrics: dict[str, int] | None = None,
) -> dict:
    metrics = compute_metrics(values, states)
    dip = prev_metrics is not None and metrics["adj_errors"] > prev_metrics["adj_errors"]
    plateau_spearman = (
        prev_metrics is not None
        and swap is not None
        and metrics["spearman"] == prev_metrics["spearman"]
    )
    return {
        "step": step_idx,
        "values": list(values),
        "states": list(states),
        "swap": swap,
        "blocked": blocked,
        "dip": dip,
        "plateau_spearman": plateau_spearman,
        "metrics": metrics,
        "note": note,
    }


def build_demo_4_dip() -> dict:
    """Демо 1: 4 столбика [3, 4, 1, 2] — откуда берётся ложный «нырок» без всяких поломок."""
    vals = [3, 4, 1, 2]
    states = [STATE_ACTIVE] * 4
    steps = []

    s0 = _make_step(
        0,
        vals,
        states,
        note=(
            "Старт: 4 участника без единой поломки — [3, 4, 1, 2]. "
            "Сейчас соседский сбой всего один (между 4 и 1), а реально перепутано 4 пары."
        ),
    )
    steps.append(s0)

    plan = [
        (
            1,
            2,
            "ЛОЖНЫЙ «НЫРОК»: поменялись 4 и 1 -> [3, 1, 4, 2]. Оба приблизились к своим местам "
            "(инверсии упали 4 -> 3, Спирмен упал 8 -> 6), но соседских ступенек вниз стало 2 "
            "(3>1 и 4>2)! Линейка авторов рисует «шаг назад».",
        ),
        (
            0,
            1,
            "Поменялись 3 и 1 -> [1, 3, 4, 2]. Единица встала на своё законное место №1.",
        ),
        (
            2,
            3,
            "Поменялись 4 и 2 -> [1, 3, 2, 4]. Четвёрка встала на место №4. Обрати внимание: "
            "соседский сбой остался равен 1 (плато), хотя перепутанных пар стало меньше.",
        ),
        (
            1,
            2,
            "Финал: поменялись 3 и 2 -> [1, 2, 3, 4]. Все участники стоят строго по росту!",
        ),
    ]

    for idx, (i, j, note) in enumerate(plan, start=1):
        vals[i], vals[j] = vals[j], vals[i]
        steps.append(
            _make_step(
                idx,
                vals,
                states,
                swap=[i, j],
                note=note,
                prev_metrics=steps[-1]["metrics"],
            )
        )

    return {
        "id": "demo_4_dip",
        "title": "Демо 1 (4 столбика): разоблачение «нырка» без поломок",
        "short_title": "4 столбика: ложный нырок",
        "watch_hint": (
            "Нажми «Шаг вперёд» один раз (на Шаг 1): увидишь своими глазами, как обычный полезный "
            "обмен в пузырьке заставляет линейку авторов подпрыгнуть вверх с 1 до 2 (красная зона на графике), "
            "хотя все реальные показатели беспорядка при этом уверенно снижаются."
        ),
        "n": 4,
        "steps": steps,
    }


def _simulate_demo_12(mode: str) -> dict:
    """Генерирует детерминированный демонстрационный прогон из 12 столбиков."""
    # Один и тот же стартовый расклад для честного сравнения глазами
    start_vals = [11, 8, 12, 3, 9, 6, 7, 2, 10, 1, 5, 4]
    n = len(start_vals)
    vals = list(start_vals)

    if mode == "immovable":
        states = [STATE_ACTIVE] * n
        states[5] = STATE_IMMOVABLE  # рост 6 приклеен на позиции №6 (индекс 5)
    elif mode == "movable":
        states = [STATE_ACTIVE] * n
        states[5] = STATE_MOVABLE    # рост 6 «спит», но соседи могут его двигать
    else:
        states = [STATE_ACTIVE] * n

    # Простой детерминированный генератор (SplitMix-подобный шаг) для выбора клетки и стороны
    rng = 0x9E3779B97F4A7C15

    def next_u64() -> int:
        nonlocal rng
        rng = (rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = rng
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    steps = []
    if mode == "immovable":
        start_note = (
            "Старт (12 участников): на месте №6 намертво приклеен к полу участник с ростом 6 (замок). "
            "Слева от него застряли высокие (11, 8, 12, 9), а справа — малыши (2, 1, 5, 4)."
        )
    elif mode == "movable":
        start_note = (
            "Старт (тот же самый ряд из 12 участников): участник с ростом 6 на месте №6 пассивен — "
            "сам шагов не начинает, но живые соседи могут меняться с ним местами."
        )
    else:
        start_note = (
            "Старт (тот же самый ряд из 12 участников, все здоровы): контрольный прогон без поломок."
        )

    steps.append(_make_step(0, vals, states, note=start_note))

    shown_blocks = 0

    def has_any_valid_move() -> bool:
        for idx in range(n):
            if states[idx] != STATE_ACTIVE:
                continue
            # Взгляд влево
            if idx > 0 and states[idx - 1] != STATE_IMMOVABLE and vals[idx] < vals[idx - 1]:
                return True
            # Взгляд вправо
            if idx < n - 1 and states[idx + 1] != STATE_IMMOVABLE and vals[idx] > vals[idx + 1]:
                return True
        return False

    guard = 0
    while has_any_valid_move() and guard < 5000:
        guard += 1
        cell_idx = next_u64() % n
        if states[cell_idx] != STATE_ACTIVE:
            continue

        look_right = (next_u64() & 1) == 1
        target_idx = cell_idx + 1 if look_right else cell_idx - 1
        if target_idx < 0 or target_idx >= n:
            continue

        need_swap = (
            vals[cell_idx] > vals[target_idx]
            if look_right
            else vals[cell_idx] < vals[target_idx]
        )
        if not need_swap:
            continue

        # Попытка сдвинуть приклеенную стену
        if states[target_idx] == STATE_IMMOVABLE:
            if shown_blocks < 3:
                shown_blocks += 1
                steps.append(
                    _make_step(
                        len(steps),
                        vals,
                        states,
                        blocked=[cell_idx, target_idx],
                        note=(
                            f"Участник с ростом {vals[cell_idx]} (место №{cell_idx + 1}) попытался "
                            f"поменяться с приклеенным №{target_idx + 1} (рост {vals[target_idx]}), "
                            f"но стена не двигается!"
                        ),
                        prev_metrics=steps[-1]["metrics"],
                    )
                )
            continue

        i_lo, i_hi = (cell_idx, target_idx) if cell_idx < target_idx else (target_idx, cell_idx)
        involved_movable = states[target_idx] == STATE_MOVABLE
        v_actor, v_other = vals[cell_idx], vals[target_idx]

        vals[cell_idx], vals[target_idx] = vals[target_idx], vals[cell_idx]
        states[cell_idx], states[target_idx] = states[target_idx], states[cell_idx]

        prev_m = steps[-1]["metrics"]
        new_m = compute_metrics(vals, states)
        is_dip = new_m["adj_errors"] > prev_m["adj_errors"]

        if involved_movable:
            note = (
                f"Живой участник (рост {v_actor}) поменялся местами с пассивным участником "
                f"(рост {v_other}) — соседи сами передвинули «спящего» на место №{cell_idx + 1}."
            )
        elif is_dip:
            note = (
                f"ЛОЖНЫЙ «НЫРОК»: обмен участников {v_actor} и {v_other} (места №{i_lo + 1} и №{i_hi + 1}). "
                f"Сбои соседей выросли ({prev_m['adj_errors']} -> {new_m['adj_errors']}), хотя "
                f"перепутанных пар стало меньше ({prev_m['inversions']} -> {new_m['inversions']})!"
            )
        else:
            note = (
                f"Обмен участников с ростом {vals[i_hi]} и {vals[i_lo]} "
                f"на местах №{i_lo + 1} и №{i_hi + 1}."
            )

        steps.append(
            _make_step(
                len(steps),
                vals,
                states,
                swap=[i_lo, i_hi],
                note=note,
                prev_metrics=prev_m,
            )
        )

    # Финальное резюме на последнем шаге
    last = steps[-1]
    fm = last["metrics"]
    if mode == "immovable":
        last["note"] = (
            f"СТОП: больше никто не может сделать ход. Посмотри на итог: линейка авторов показывает "
            f"всего {fm['adj_errors']} сбоя (будто почти полный порядок!), хотя стена навсегда заперла "
            f"высоких слева (8, 9, 11, 12), а малышей справа (1, 2, 4, 5) — Спирмен = {fm['spearman']}, "
            f"перепутано {fm['inversions']} пар!"
        )
        return {
            "id": "demo_12_immovable",
            "title": "Демо 2 (12 столбиков): «приклеенный к полу» — два изолированных отсека",
            "short_title": "12 столбиков: приклеенный 🔒",
            "watch_hint": (
                "Перемотай в конец или нажми «Пуск»: левая и правая половинки выстроятся каждая сама в себе, "
                "но сквозь красный замок на месте №6 никто не пройдёт. При этом синяя линия авторов упадёт "
                "почти в ноль (всего 2 соседских сбоя), маскируя развал шеренги."
            ),
            "n": n,
            "steps": steps,
        }
    if mode == "movable":
        last["note"] = (
            "ФИНАЛ: идеальный строй 1..12 (все линейки беспорядка = 0)! Пассивного участника с ростом 6 "
            "живые соседи сначала сдвигали в сторону, пропуская малышей налево и высоких направо, а затем "
            "вернули точно на его законное место №6."
        )
        return {
            "id": "demo_12_movable",
            "title": "Демо 3 (12 столбиков): «пассивный (толкаемый)» — соседи доносят спящего",
            "short_title": "12 столбиков: толкаемый 💤",
            "watch_hint": (
                "Следи за жёлтым столбиком (рост 6): сам он ни разу не начинает ход, но активные соседи "
                "передают его из рук в руки, пока вся шеренга полностью не соберётся по росту."
            ),
            "n": n,
            "steps": steps,
        }

    last["note"] = (
        "ФИНАЛ (здоровая шеренга без поломок): полный порядок 1..12. Обрати внимание на красные полоски "
        "на графике — ложные «нырки» соседской линейки возникают даже тогда, когда сломанных клеток 0!"
    )
    return {
        "id": "demo_12_healthy",
        "title": "Демо 4 (12 столбиков): без поломок — «нырки» есть даже у здоровых",
        "short_title": "12 столбиков: без поломок",
        "watch_hint": (
            "Здесь вообще нет сломанных участников, но на синей кривой авторов всё равно видны красные "
            "участки роста («нырки»), тогда как число перепутанных пар падает строго на каждом шаге."
        ),
        "n": n,
        "steps": steps,
    }


def get_all_demos() -> list[dict]:
    """Возвращает набор демонстрационных прогонов для Визуального стенда."""
    return [
        build_demo_4_dip(),
        _simulate_demo_12("immovable"),
        _simulate_demo_12("movable"),
        _simulate_demo_12("healthy"),
    ]
