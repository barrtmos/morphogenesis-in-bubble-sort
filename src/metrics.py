"""Метрики («линейки») порядка и формулы подсчёта «нырков» (отложенного вознаграждения).

Содержит:
1. Четыре линейки беспорядка на одном шаге:
   - adj_errors: локальные сбои между ближайшими соседями (ошибка монотонности авторов);
   - inversions: общее число всех перепутанных пар во всей шеренге;
   - spearman: суммарное расстояние участников до своих законных мест;
   - healthy_inv: число перепутанных пар только среди не приклеенных к полу участников.
2. Подсчёт «нырков» по кривой прогона:
   - простое число шагов ухудшения (count_dips);
   - индекс «блуждания» (wandering / delayed gratification) в исправленном виде
     и в точном виде из скриптов авторов (включая их баг и подмену для Спирмена).
"""

from __future__ import annotations

STATE_ACTIVE = 0     # Исправный участник
STATE_MOVABLE = 1    # Пассивный: сам ход не начинает, но соседи могут двигать
STATE_IMMOVABLE = 2  # Приклеен к полу: сдвинуть нельзя никому


def adj_errors(values: list[int]) -> int:
    """Линейка авторов: сколько раз правый сосед оказался строго меньше левого."""
    err = 0
    for i in range(1, len(values)):
        if values[i] < values[i - 1]:
            err += 1
    return err


def inversions(values: list[int]) -> int:
    """Глобальное число перепутанных пар (i < j, но values[i] > values[j])."""
    n = len(values)
    inv = 0
    for i in range(n):
        vi = values[i]
        for j in range(i + 1, n):
            if vi > values[j]:
                inv += 1
    return inv


def spearman_distance(values: list[int]) -> int:
    """Сумма расстояний каждого числа до его законного места в отсортированном ряду.

    Работает за O(N) для перестановок 1..N или 0..N-1, и через сортировку для любых чисел.
    """
    n = len(values)
    if n == 0:
        return 0
    lo = min(values)
    hi = max(values)
    if hi - lo == n - 1 and len(set(values)) == n:
        total = 0
        for i, v in enumerate(values):
            total += abs(v - (i + lo))
        return total

    target = sorted(values)
    return sum(abs(v - t) for v, t in zip(values, target))


def healthy_inversions(values: list[int], states: list[int]) -> int:
    """Число перепутанных пар только среди не приклеенных к полу участников."""
    filtered = [v for v, s in zip(values, states) if s != STATE_IMMOVABLE]
    return inversions(filtered)


def compute_all_metrics(values: list[int], states: list[int]) -> dict[str, int]:
    """Возвращает сразу все 4 линейки беспорядка для текущего состояния шеренги."""
    return {
        "adj_errors": adj_errors(values),
        "inversions": inversions(values),
        "spearman": spearman_distance(values),
        "healthy_inv": healthy_inversions(values, states),
    }


def count_dips(curve: list[int]) -> int:
    """Сколько раз за прогон показатель беспорядка вырос по сравнению с предыдущим шагом."""
    dips = 0
    for i in range(1, len(curve)):
        if curve[i] > curve[i - 1]:
            dips += 1
    return dips


def _dedup_consecutive(curve: list[int]) -> list[int]:
    res: list[int] = []
    for x in curve:
        if not res or res[-1] != x:
            res.append(x)
    return res


def _discrepancy_segments(curve: list[int], deduplicate: bool = True) -> list[int]:
    """Склеивает подряд идущие приращения одного знака (как get_discrepency_arr у авторов)."""
    arr = _dedup_consecutive(curve) if deduplicate else list(curve)
    if len(arr) < 2:
        return [0]
    diffs = [arr[i] - arr[i - 1] for i in range(1, len(arr))]
    res: list[int] = []
    acc = diffs[0]
    for i in range(1, len(diffs)):
        if diffs[i - 1] * diffs[i] > 0:
            acc += diffs[i]
        else:
            res.append(acc)
            acc = diffs[i]
    res.append(acc)
    return res


def wandering_index_fixed(curve: list[int]) -> float:
    """Исправленный индекс «отложенного вознаграждения» авторов по кривой беспорядка.

    Для каждого эпизода, где беспорядок сначала вырос на +d_up, а затем упал на -d_down,
    считается отношение чистого выигрыша к размеру отступления: (d_down - d_up) / d_up,
    после чего берётся честное среднее по всем таким эпизодам.
    """
    d_arr = _discrepancy_segments(curve, deduplicate=True)
    first_pos = next((idx for idx, val in enumerate(d_arr) if val > 0), len(d_arr))
    if first_pos >= len(d_arr) - 1:
        return 0.0

    total = 0.0
    count = 0
    i = first_pos
    while i < len(d_arr):
        j = i + 1
        if j >= len(d_arr) or d_arr[j] > 0:
            break
        if d_arr[i] > 0:
            total += -(d_arr[j] + d_arr[i]) / d_arr[i]
            count += 1
        i += 2
    return total / count if count > 0 else 0.0


def wandering_index_authors_buggy(curve: list[int]) -> float:
    """Точная копия avg_wandering_range из кода авторов (с пропущенным делением на n в конце)."""
    d_arr = _discrepancy_segments(curve, deduplicate=True)
    first_pos = next((idx for idx, val in enumerate(d_arr) if val > 0), len(d_arr))
    if first_pos >= len(d_arr) - 1:
        return 0.0

    res = 0.0
    n = 0
    i = first_pos
    while i < len(d_arr):
        j = i + 1
        if j >= len(d_arr) or d_arr[j] > 0:
            return res  # Баг авторов (строка 88 delay_gratification_analysis_for_not_move.py)
        res += -(d_arr[j] + d_arr[i]) / d_arr[i]
        n += 1
        i += 2
    return res / n if n > 0 else 0.0


def plateau_count_authors_spearman(curve: list[int]) -> int:
    """Точная копия avg_wandering_range_2 из delay_gratification_analysis_spearsman.py авторов.

    Считает не ухудшения (которых у Спирмена в пузырьке 0), а число ровных ступенек (плато),
    после которых метрика продолжила снижаться.
    """
    d_arr = _discrepancy_segments(curve, deduplicate=False)
    leading_zero = 0
    plateaus = 0
    for val in d_arr:
        if val == 0:
            leading_zero += 1
        else:
            if leading_zero != 0:
                plateaus += 1
                leading_zero = 0
    return plateaus
