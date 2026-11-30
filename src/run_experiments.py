"""Массовые проверочные серии на пузырьке — Этап 6.

Гоняет по 1000 независимых прогонов на режим при размере очереди из статьи (N = 100)
на проверенном ускорителе Numba, отбирает показательные расклады (seed) и сохраняет
результаты в results/stage6_summary.json и results/stage6_summary.txt.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from multiprocessing import Pool
from pathlib import Path

from src.bubble_fast import run_bubble_fast, warmup_jit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def count_dip_boost_episodes(adj_curve: list[int]) -> int:
    """Считает число полных двухфазных связок «откат вниз -> буст с перекрытием вверх»."""
    episodes = 0
    total = len(adj_curve)
    t = 0
    while t < total - 2:
        if adj_curve[t + 1] <= adj_curve[t]:
            t += 1
            continue
        t_start = t
        err_before = adj_curve[t_start]

        k = t_start + 1
        while k + 1 < total and adj_curve[k + 1] >= adj_curve[k]:
            k += 1
        t_bottom = k
        err_bottom = adj_curve[t_bottom]

        m = t_bottom
        best_err = err_bottom
        best_pos = t_bottom
        while m + 1 < total and adj_curve[m + 1] <= adj_curve[m]:
            m += 1
            if adj_curve[m] < best_err:
                best_err = adj_curve[m]
                best_pos = m

        dip_size = err_bottom - err_before
        boost_size = err_bottom - best_err
        if dip_size > 0 and boost_size > dip_size:
            episodes += 1
            t = best_pos
        else:
            t = t_bottom + 1
    return episodes


def _eval_single_run(task: tuple) -> dict:
    n, seed, f_cnt, f_mode, algo, rules, max_steps = task
    r = run_bubble_fast(
        n=n,
        seed=seed,
        frozen_count=f_cnt,
        frozen_mode=f_mode,
        algo_variant=algo,
        rules_fidelity=rules,
        max_steps=max_steps,
    )
    max_pairs = n * (n - 1) // 2
    max_adj = n - 1
    fin_adj = r.curve_adj_errors[-1]
    fin_inv = r.curve_inversions[-1]
    fin_sp = r.curve_spearman[-1]
    on_place = sum(1 for i, v in enumerate(r.final_values) if v == i + 1)

    return {
        "seed": seed,
        "actual_frozen": r.actual_frozen_count,
        "swaps": r.swaps,
        "hit_max_steps": int(r.hit_max_steps),
        "final_adj_errors": fin_adj,
        "final_inversions": fin_inv,
        "final_spearman": fin_sp,
        "on_own_place": on_place,
        "perfect_sort": int(fin_inv == 0),
        "levin_order_pct": (1.0 - fin_adj / max_adj) * 100.0,
        "real_order_pct": (1.0 - fin_inv / max_pairs) * 100.0,
        "on_own_place_pct": (on_place / n) * 100.0,
        "adj_dips": r.adj_dips_count,
        "inv_dips": r.inversions_dips_count,
        "sp_dips": r.spearman_dips_count,
        "episodes": count_dip_boost_episodes(r.curve_adj_errors),
        "wandering_fixed": r.wandering_fixed,
        "wandering_buggy": r.wandering_authors_buggy,
        "sp_plateaus": r.spearman_plateaus_authors,
    }


def run_series(
    pool: Pool,
    *,
    key: str,
    label: str,
    n: int,
    num_runs: int,
    frozen_count: int,
    frozen_mode: str,
    algo_variant: str,
    rules_fidelity: str,
    max_steps: int = 600_000,
) -> tuple[dict, list[dict]]:
    tasks = [
        (n, s, frozen_count, frozen_mode, algo_variant, rules_fidelity, max_steps)
        for s in range(1, num_runs + 1)
    ]
    rows = pool.map(_eval_single_run, tasks, chunksize=25)

    def avg(field: str) -> float:
        return round(statistics.fmean(r[field] for r in rows), 2)

    def med(field: str) -> float:
        return round(float(statistics.median(r[field] for r in rows)), 2)

    dup_runs = sum(1 for r in rows if r["actual_frozen"] < frozen_count)

    summary = {
        "key": key,
        "label": label,
        "n": n,
        "num_runs": num_runs,
        "algo_variant": algo_variant,
        "rules_fidelity": rules_fidelity,
        "frozen_count": frozen_count,
        "frozen_mode": frozen_mode,
        "max_steps": max_steps,
        "hit_max_steps_count": sum(r["hit_max_steps"] for r in rows),
        "duplicate_frozen_runs": dup_runs,
        "perfect_sort_pct": round(sum(r["perfect_sort"] for r in rows) / num_runs * 100.0, 1),
        "levin_order_pct_avg": avg("levin_order_pct"),
        "real_order_pct_avg": avg("real_order_pct"),
        "on_own_place_pct_avg": avg("on_own_place_pct"),
        "final_adj_errors_avg": avg("final_adj_errors"),
        "final_inversions_avg": avg("final_inversions"),
        "final_spearman_avg": avg("final_spearman"),
        "swaps_avg": avg("swaps"),
        "episodes_avg": avg("episodes"),
        "adj_dips_avg": avg("adj_dips"),
        "real_inv_dips_total": sum(r["inv_dips"] for r in rows),
        "real_sp_dips_total": sum(r["sp_dips"] for r in rows),
        "wandering_fixed_avg": avg("wandering_fixed"),
        "wandering_Fixed_median": med("wandering_fixed"),
        "wandering_buggy_avg": avg("wandering_buggy"),
        "sp_plateaus_avg": avg("sp_plateaus"),
    }
    return summary, rows


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    warmup_jit()

    n = 100
    num_runs = 1000
    workers = max(1, os.cpu_count() or 2)

    t0 = time.perf_counter()
    series_list: list[dict] = []
    raw_by_key: dict[str, list[dict]] = {}

    configs = [
        # 1. Главная серия: клеточный пузырёк, честные правила
        ("cell_healthy_0", "Клеточный: 0 поломок (здоровая)", 0, "movable", "cell", "honest"),
        ("cell_immov_1", "Клеточный: 1 приклеен (стена)", 1, "immovable", "cell", "honest"),
        ("cell_immov_2", "Клеточный: 2 приклеены (стены)", 2, "immovable", "cell", "honest"),
        ("cell_immov_3", "Клеточный: 3 приклеены (стены)", 3, "immovable", "cell", "honest"),
        ("cell_mov_1", "Клеточный: 1 уснул (толкаемый)", 1, "movable", "cell", "honest"),
        ("cell_mov_2", "Клеточный: 2 уснули (толкаемые)", 2, "movable", "cell", "honest"),
        ("cell_mov_3", "Клеточный: 3 уснули (толкаемые)", 3, "movable", "cell", "honest"),
        # 2. Сравнение со школьным пузырьком (слева направо)
        ("classic_healthy_0", "Школьный: 0 поломок", 0, "movable", "classic", "honest"),
        ("classic_immov_1", "Школьный: 1 приклеен (стена)", 1, "immovable", "classic", "honest"),
        ("classic_immov_2", "Школьный: 2 приклеены (стены)", 2, "immovable", "classic", "honest"),
        ("classic_immov_3", "Школьный: 3 приклеены (стены)", 3, "immovable", "classic", "honest"),
        ("classic_mov_1", "Школьный: 1 уснул (толкаемый)", 1, "movable", "classic", "honest"),
        ("classic_mov_2", "Школьный: 2 уснули (толкаемые)", 2, "movable", "classic", "honest"),
        ("classic_mov_3", "Школьный: 3 уснули (толкаемые)", 3, "movable", "classic", "honest"),
        # 3. Проверка влияния багов/особенностей кода авторов (дубли индексов + ранняя остановка)
        ("authors_immov_3", "Режим кода авторов: 3 приклеены", 3, "immovable", "cell", "authors"),
        ("authors_mov_1", "Режим кода авторов: 1 уснул", 1, "movable", "cell", "authors"),
        ("authors_mov_3", "Режим кода авторов: 3 уснули", 3, "movable", "cell", "authors"),
    ]

    with Pool(processes=workers) as pool:
        for key, label, f_cnt, f_mode, algo, rules in configs:
            summary, rows = run_series(
                pool,
                key=key,
                label=label,
                n=n,
                num_runs=num_runs,
                frozen_count=f_cnt,
                frozen_mode=f_mode,
                algo_variant=algo,
                rules_fidelity=rules,
            )
            series_list.append(summary)
            raw_by_key[key] = rows

    elapsed = round(time.perf_counter() - t0, 2)
    total_runs = len(configs) * num_runs
    total_guard_hits = sum(s["hit_max_steps_count"] for s in series_list)
    total_real_dips = sum(s["real_inv_dips_total"] + s["real_sp_dips_total"] for s in series_list)

    # Шаг 6.3: отбор 3 самых показательных раскладов на N=100 (и единого расклада N=12 для стенда)
    best_wall_1 = max(
        raw_by_key["cell_immov_1"],
        key=lambda r: r["levin_order_pct"] - r["on_own_place_pct"],
    )
    best_sleep_jam_2 = min(
        raw_by_key["cell_mov_2"],
        key=lambda r: r["on_own_place_pct"],
    )
    best_healthy_dips = max(
        raw_by_key["cell_healthy_0"],
        key=lambda r: r["episodes"],
    )

    showcase_runs = [
        {
            "id": "showcase_wall_illusion",
            "title": "Разделение массива стеной (N=100, 1 приклеен)",
            "params": {"n": 100, "seed": best_wall_1["seed"], "frozen_count": 1, "frozen_mode": "immovable", "algo_variant": "cell", "rules_fidelity": "honest"},
            "highlights": {
                "levin_order_pct": round(best_wall_1["levin_order_pct"], 1),
                "on_own_place": best_wall_1["on_own_place"],
                "final_inversions": best_wall_1["final_inversions"],
            },
        },
        {
            "id": "showcase_sleeping_jam",
            "title": "Взаимный клин двух спящих клеток (N=100, 2 уснули)",
            "params": {"n": 100, "seed": best_sleep_jam_2["seed"], "frozen_count": 2, "frozen_mode": "movable", "algo_variant": "cell", "rules_fidelity": "honest"},
            "highlights": {
                "levin_order_pct": round(best_sleep_jam_2["levin_order_pct"], 1),
                "on_own_place": best_sleep_jam_2["on_own_place"],
                "final_inversions": best_sleep_jam_2["final_inversions"],
            },
        },
        {
            "id": "showcase_healthy_false_dips",
            "title": "Ложные связки «откат -> буст» вообще без поломок (N=100, 0 поломок)",
            "params": {"n": 100, "seed": best_healthy_dips["seed"], "frozen_count": 0, "frozen_mode": "movable", "algo_variant": "cell", "rules_fidelity": "honest"},
            "highlights": {
                "episodes": best_healthy_dips["episodes"],
                "adj_dips": best_healthy_dips["adj_dips"],
                "real_dips": 0,
            },
        },
        {
            "id": "showcase_visual_12",
            "title": "Единый демонстрационный расклад стенда (N=12, все 5 режимов сразу)",
            "params": {"n": 12, "seed": 5, "rules_fidelity": "honest"},
            "highlights": {"note": "На одном стартовом ряде одновременно видны: стена, перенос 1 спящего, клин 2 спящих и связки откат->буст."},
        },
    ]

    payload = {
        "meta": {
            "n": n,
            "runs_per_series": num_runs,
            "total_runs": total_runs,
            "elapsed_sec": elapsed,
            "total_hit_max_steps": total_guard_hits,
            "total_real_dips_across_all_runs": total_real_dips,
        },
        "series": {s["key"]: s for s in series_list},
        "series_list": series_list,
        "showcase_runs": showcase_runs,
    }

    json_path = RESULTS_DIR / "stage6_summary.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Читаемая текстовая таблица
    lines = [
        "СВОДКА МАССОВЫХ ПРОГОНОВ ЭТАПА 6 (ОЧЕРЕДЬ N=100, ПО 1000 ПРОГОНОВ НА РЕЖИМ)",
        "================================================================================",
        f"Всего прогонов: {total_runs} | Время расчёта: {elapsed} с | Срабатываний предохранителя шагов: {total_guard_hits}",
        f"Реальных шагов назад (по перепутанным парам и Спирмену) за все {total_runs} прогонов: {total_real_dips}",
        "",
        f"{'Режим':<38} | {'По Левину':>9} | {'На месте':>9} | {'Идеал%':>7} | {'Откат->буст':>11} | {'Инд.(испр/баг)':>15}",
        "-" * 102,
    ]
    for s in series_list:
        lines.append(
            f"{s['label']:<38} | "
            f"{s['levin_order_pct_avg']:>8.1f}% | "
            f"{s['on_own_place_pct_avg']:>8.1f}% | "
            f"{s['perfect_sort_pct']:>6.1f}% | "
            f"{s['episodes_avg']:>11.1f} | "
            f"{s['wandering_fixed_avg']:>6.2f} / {s['wandering_buggy_avg']:<6.2f}"
        )

    txt_path = RESULTS_DIR / "stage6_summary.txt"
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
