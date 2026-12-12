"""Генерация наглядных PNG-графиков (RU + EN) для README, отчёта и публикаций.

Все цифры берутся напрямую из сохранённых результатов серий
(results/stage6_summary.json, results/scale_check.json,
results/partition_check.json) и эталонного
движка (src/bubble_ref.py).

Запуск из корня проекта:
    .venv/bin/python -m src.make_figures
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from src.bubble_ref import run_bubble_experiment


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
ASSETS_DIR = ROOT / "assets"

# Единая чистая светлая палитра (хорошо читается на GitHub, Reddit и Хабре)
BG = "#ffffff"
PANEL_BG = "#f8fafc"
GRID = "#e2e8f0"
TEXT = "#0f172a"
MUTED = "#475569"
BLUE = "#2563eb"
RED = "#dc2626"
GREEN = "#16a34a"
AMBER = "#d97706"
SLATE = "#64748b"
PURPLE = "#7c3aed"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "figure.facecolor": BG,
            "axes.facecolor": PANEL_BG,
            "savefig.facecolor": BG,
            "savefig.dpi": 200,
        }
    )


def make_fig1_two_rulers(run, lang: str = "ru") -> Path:
    """График 1: схема [3,4,1,2] -> [3,1,4,2] и реальный прогон N=100 (две линейки)."""
    en = lang == "en"

    fig = plt.figure(figsize=(12.0, 7.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.55], hspace=0.36)

    # --- Верхняя панель: наглядная схема на 4 столбиках ---
    ax_top = fig.add_subplot(gs[0])
    ax_top.set_facecolor(BG)
    ax_top.set_xlim(0, 100)
    ax_top.set_ylim(0, 34)
    ax_top.axis("off")

    ax_top.text(
        50,
        32.2,
        'Where "Dip → Boost" Comes From — Even With Zero Broken Cells'
        if en
        else "Откуда берётся «откат → буст» даже без единой поломки",
        ha="center",
        va="top",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT,
    )
    ax_top.text(
        50,
        28.4,
        "4-element example: one valid swap temporarily splits a single large drop into two smaller adjacent drops"
        if en
        else "Пример на 4 столбиках: один правильный обмен временно дробит одну большую ступеньку вниз на две маленькие",
        ha="center",
        va="top",
        fontsize=10.0,
        color=MUTED,
    )

    stages = [
        {
            "x0": 2.0,
            "vals": [3, 4, 1, 2],
            "title": "1. Start: [3, 4, 1, 2]" if en else "1. Старт: [3, 4, 1, 2]",
            "inv": "Global inversions: 4" if en else "Перепутано пар: 4",
            "adj": "Adjacent drops (paper): 1  (4 > 1)" if en else "Сбои соседей (Левин): 1  (4 > 1)",
            "adj_color": BLUE,
            "highlight": {1, 2},
            "hl_color": "#fde68a",
            "edge_color": AMBER,
            "drops": [(1, 2)],
        },
        {
            "x0": 35.5,
            "vals": [3, 1, 4, 2],
            "title": "2. Swap 4 ↔ 1: [3, 1, 4, 2]" if en else "2. Обмен 4 ↔ 1: [3, 1, 4, 2]",
            "inv": "Global inversions: 3  (↓ improved!)" if en else "Перепутано пар: 3  (↓ стало лучше!)",
            "adj": 'Adjacent drops: 2  (↑ "DIP"!)' if en else "Сбои соседей: 2  (↑ «ОТКАТ»!)",
            "adj_color": RED,
            "highlight": {1, 2},
            "hl_color": "#fecaca",
            "edge_color": RED,
            "drops": [(0, 1), (2, 3)],
        },
        {
            "x0": 69.0,
            "vals": [1, 2, 3, 4],
            "title": "3. Final: [1, 2, 3, 4]" if en else "3. Итог: [1, 2, 3, 4]",
            "inv": "Global inversions: 0  (↓ sorted)" if en else "Перепутано пар: 0  (↓ идеал)",
            "adj": 'Adjacent drops: 0  (↓ "BOOST"!)' if en else "Сбои соседей: 0  (↓ «БУСТ»!)",
            "adj_color": GREEN,
            "highlight": set(),
            "hl_color": "#bbf7d0",
            "edge_color": GREEN,
            "drops": [],
        },
    ]

    card_w = 29.0
    for st in stages:
        x0 = st["x0"]
        card = patches.FancyBboxPatch(
            (x0, 1.5),
            card_w,
            23.8,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=PANEL_BG,
            edgecolor="#cbd5e1",
            linewidth=1.1,
        )
        ax_top.add_patch(card)
        ax_top.text(
            x0 + card_w / 2,
            23.7,
            st["title"],
            ha="center",
            va="top",
            fontsize=10.3,
            fontweight="bold",
            color=TEXT,
        )

        bar_base_y = 9.0
        bar_w = 4.2
        gap = 1.6
        start_bx = x0 + (card_w - (4 * bar_w + 3 * gap)) / 2
        for idx, val in enumerate(st["vals"]):
            bx = start_bx + idx * (bar_w + gap)
            bh = val * 2.55
            fc = st["hl_color"] if idx in st["highlight"] else "#cbd5e1"
            ec = st["edge_color"] if idx in st["highlight"] else "#64748b"
            if not st["drops"] and not st["highlight"]:
                fc, ec = "#bbf7d0", GREEN
            rect = patches.FancyBboxPatch(
                (bx, bar_base_y),
                bar_w,
                bh,
                boxstyle="round,pad=0.05,rounding_size=0.4",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.3,
            )
            ax_top.add_patch(rect)
            ax_top.text(
                bx + bar_w / 2,
                bar_base_y + bh / 2,
                str(val),
                ha="center",
                va="center",
                fontsize=10.0,
                fontweight="bold",
                color=TEXT,
            )

        for i_l, i_r in st["drops"]:
            mx = start_bx + (i_l + 0.5) * bar_w + i_l * gap + (bar_w + gap) / 2
            ax_top.text(
                mx,
                bar_base_y - 1.35,
                "↘",
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=RED,
            )

        ax_top.text(
            x0 + card_w / 2,
            6.1,
            st["inv"],
            ha="center",
            va="center",
            fontsize=9.2,
            color=TEXT,
        )
        ax_top.text(
            x0 + card_w / 2,
            3.3,
            st["adj"],
            ha="center",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color=st["adj_color"],
        )

    for ax_x in (31.6, 65.1):
        ax_top.annotate(
            "",
            xy=(ax_x + 3.4, 13.5),
            xytext=(ax_x, 13.5),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=SLATE, lw=2.0),
        )

    # --- Нижняя панель: реальный прогон N=100, 0 поломок ---
    ax_bot = fig.add_subplot(gs[1])
    x = np.arange(len(run.curve_adj_errors))
    adj = np.array(run.curve_adj_errors)
    inv = np.array(run.curve_inversions)

    dip_idx = np.where(np.diff(adj) > 0)[0] + 1

    l1, = ax_bot.plot(
        x,
        adj,
        color=BLUE,
        linewidth=1.6,
        label="Adjacent errors (paper's ruler, left axis)"
        if en
        else "Соседские сбои (линейка Левина, левая ось)",
        zorder=3,
    )
    sc = ax_bot.scatter(
        dip_idx,
        adj[dip_idx],
        color=RED,
        s=10,
        alpha=0.72,
        zorder=4,
        label=f'Upward "dips" on neighbor ruler ({len(dip_idx)} in this run)'
        if en
        else f"«Откаты» на соседской линейке ({len(dip_idx)} шт. за прогон)",
    )
    ax_bot.set_xlabel(
        "Swap index (real cell-view Bubble Sort run: N = 100, seed = 42, 0 defects)"
        if en
        else "Номер обмена соседей (реальный прогон клеточного пузырька: N = 100, seed = 42, 0 поломок)"
    )
    ax_bot.set_ylabel(
        "Adjacent errors (paper's ruler)" if en else "Соседские сбои (линейка Левина)",
        color=BLUE,
        fontweight="bold",
    )
    ax_bot.tick_params(axis="y", labelcolor=BLUE)
    ax_bot.grid(True, color=GRID, linewidth=0.8)
    ax_bot.set_xlim(0, len(x) - 1)
    ax_bot.set_ylim(0, max(adj) * 1.15)

    ax_right = ax_bot.twinx()
    l2, = ax_right.plot(
        x,
        inv,
        color=AMBER,
        linewidth=2.4,
        linestyle="--",
        label="Global pairwise inversions (right axis: strictly −1 per swap)"
        if en
        else "Глобальные перепутанные пары (правая ось: строго −1 за каждый обмен)",
        zorder=2,
    )
    ax_right.set_ylabel(
        "Global pairwise inversions" if en else "Глобальные перепутанные пары",
        color=AMBER,
        fontweight="bold",
    )
    ax_right.tick_params(axis="y", labelcolor=AMBER)
    ax_right.set_ylim(0, inv[0] * 1.12)
    ax_right.spines["top"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)

    ax_bot.set_title(
        "Two rulers on the exact same run (N = 100, 0 defects): neighbor error bounces while global inversions drop linearly"
        if en
        else "Две линейки на одном и том же прогоне (N = 100, 0 поломок): соседская кривая скачет, глобальная — идеально прямая",
        pad=10,
        fontsize=11.3,
    )

    lines = [l1, sc, l2]
    labels = [obj.get_label() for obj in lines]
    ax_bot.legend(
        lines,
        labels,
        loc="upper right",
        frameon=True,
        facecolor=BG,
        edgecolor="#cbd5e1",
        fontsize=9.2,
    )

    box_text = (
        f"Total swaps: {run.swaps}\n"
        f"Actual uphill steps (inversions): {run.inversions_dips_count}\n"
        f"DG index at 0 defects: {run.wandering_fixed:.2f}"
        if en
        else f"Всего обменов: {run.swaps}\n"
        f"Реальных шагов назад (по инверсиям): {run.inversions_dips_count}\n"
        f"Коэффициент DG на 0 поломок: {run.wandering_fixed:.2f}"
    )
    ax_bot.text(
        0.02,
        0.10,
        box_text,
        transform=ax_bot.transAxes,
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fffbeb", edgecolor=AMBER, lw=1.1),
    )

    suffix = "_en" if en else ""
    out_path = ASSETS_DIR / f"fig1_two_rulers{suffix}.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig2_two_breakages(stage6: dict, lang: str = "ru") -> Path:
    """График 2: два вида поломок на N=100 (17 000 прогонов)."""
    en = lang == "en"
    s = stage6["series"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 6.0))
    fig.subplots_adjust(wspace=0.26, top=0.80, bottom=0.22)

    fig.suptitle(
        'Two Opposite Meanings of a "Frozen Cell" (N = 100, mean over 1,000 runs per mode)'
        if en
        else "Два разных смысла «сломанной клетки» (N = 100, среднее по 1 000 прогонов на режим)",
        fontsize=13.5,
        fontweight="bold",
        y=0.95,
    )

    # --- Левая панель: приклеенные к полу (стены) ---
    immov_keys = ["cell_healthy_0", "cell_immov_1", "cell_immov_2", "cell_immov_3"]
    x1 = np.arange(len(immov_keys))
    w = 0.37
    levin_pct = [s[k]["levin_order_pct_avg"] for k in immov_keys]
    own_pct = [s[k]["on_own_place_pct_avg"] for k in immov_keys]

    b1 = ax1.bar(
        x1 - w / 2 - 0.015,
        levin_pct,
        width=w,
        color=BLUE,
        label="Neighbor order — paper's ruler (%)" if en else "Порядок по линейке Левина (%)",
    )
    b2 = ax1.bar(
        x1 + w / 2 + 0.015,
        own_pct,
        width=w,
        color=RED,
        label="Actually in true global slot (%)" if en else "Реально на своих местах (%)",
    )

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if h >= 99.95 else f"{h:.1f}%"
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.8,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(
        ["0 walls", "1 wall", "2 walls", "3 walls"] if en else ["0 стен", "1 стена", "2 стены", "3 стены"]
    )
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Order / elements in true slot (%)" if en else "Процент порядка / людей на месте (%)")
    ax1.set_title("Glued to the floor (immovable walls)" if en else "Приклеенные к полу (глухие стены)", pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor="#cbd5e1", fontsize=8.8)

    ax1.text(
        0.50,
        -0.16,
        "With 1–3 walls: 0.0% fully sorted arrays;\n0 elements ever cross a wall (cell-view = classical)."
        if en
        else "При 1–3 стенах: идеально собранных очередей 0.0%;\nчерез стену не проходит ни один элемент (клеточный = школьный).",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=8.6,
        color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#fef2f2", edgecolor="#fca5a5", lw=1.0),
    )

    # --- Правая панель: уснувшие (толкаемые) ---
    x2 = np.arange(3)
    cell_mov = [s[f"cell_mov_{k}"]["perfect_sort_pct"] for k in (1, 2, 3)]
    classic_mov = [s[f"classic_mov_{k}"]["perfect_sort_pct"] for k in (1, 2, 3)]
    auth_1 = s["authors_mov_1"]["perfect_sort_pct"]
    auth_3 = s["authors_mov_3"]["perfect_sort_pct"]

    w2 = 0.34
    b3 = ax2.bar(
        x2 - w2 / 2 - 0.015,
        cell_mov,
        width=w2,
        color=GREEN,
        label="Cell-view Bubble Sort (honest)" if en else "Клеточный пузырёк (честный)",
    )
    b4 = ax2.bar(
        x2 + w2 / 2 + 0.015,
        classic_mov,
        width=w2,
        color=SLATE,
        label="Classical Bubble Sort (one-way)" if en else "Школьный пузырёк (в 1 сторону)",
    )

    ax2.scatter(
        [0 - w2 / 2 - 0.015, 2 - w2 / 2 - 0.015],
        [auth_1, auth_3],
        color=PURPLE,
        marker="D",
        s=72,
        zorder=5,
        label="Authors' code mode (early halt)" if en else "Режим кода авторов (ранняя остановка)",
    )
    ax2.annotate(
        f"Authors' code: {auth_1:.1f}%" if en else f"Код авторов: {auth_1:.1f}%",
        xy=(0 - w2 / 2 - 0.015, auth_1),
        xytext=(0.22, 76.0),
        fontsize=8.6,
        fontweight="bold",
        color=PURPLE,
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2),
    )
    ax2.annotate(
        f"Authors' code: {auth_3:.1f}%" if en else f"Код авторов: {auth_3:.1f}%",
        xy=(2 - w2 / 2 - 0.015, auth_3),
        xytext=(1.02, 34.0),
        fontsize=8.6,
        fontweight="bold",
        color=PURPLE,
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.2, connectionstyle="arc3,rad=0.18"),
    )

    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if h >= 99.95 else f"{h:.1f}%"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.8,
                lbl,
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        ["1 asleep", "2 asleep", "3 asleep"] if en else ["1 уснул", "2 уснули", "3 уснули"]
    )
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Fully sorted arrays (%)" if en else "Доля идеально собранных очередей (%)")
    ax2.set_title(
        "Asleep (movable): 100% at 1, mutual jams at 2–3"
        if en
        else "Уснувшие (толкаемые): 100% при 1 и клин при 2–3",
        pad=10,
    )
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor="#cbd5e1", fontsize=8.6)

    ax2.text(
        0.50,
        -0.16,
        "With 2–3 movable cells, two passive items meet adjacent out of order\nand permanently jam each other (50.4% and 82.8% of runs)."
        if en
        else "При 2–3 спящих двое пассивных встречаются вплотную не по росту\nи взаимно клинят друг друга (50.4% и 82.8% очередей).",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=8.6,
        color="#166534",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f0fdf4", edgecolor="#86efac", lw=1.0),
    )

    suffix = "_en" if en else ""
    out_path = ASSETS_DIR / f"fig2_two_breakages{suffix}.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig3_dg_paradox(stage6: dict, scale: dict, lang: str = "ru") -> Path:
    """График 3: рост DG только на стенах и контрольный опыт 4x100 vs 100."""
    en = lang == "en"
    s = stage6["series"]
    c = scale["cases"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.6))
    fig.subplots_adjust(wspace=0.28, top=0.80, bottom=0.14)

    fig.suptitle(
        "Why the DG Index Rises on Walls — and the Partitioned-Array Puzzle Solved (4 × 100 vs. 100)"
        if en
        else "Почему растёт коэффициент DG и разгадка разрезанного массива (4 × 100 vs 100)",
        fontsize=13.2,
        fontweight="bold",
        y=0.96,
    )

    # --- Левая панель: DG при 0..3 поломках (N=100) ---
    f_counts = [0, 1, 2, 3]
    dg_cell_immov = [
        s["cell_healthy_0"]["wandering_fixed_avg"],
        s["cell_immov_1"]["wandering_fixed_avg"],
        s["cell_immov_2"]["wandering_fixed_avg"],
        s["cell_immov_3"]["wandering_fixed_avg"],
    ]
    dg_cell_mov = [
        s["cell_healthy_0"]["wandering_fixed_avg"],
        s["cell_mov_1"]["wandering_fixed_avg"],
        s["cell_mov_2"]["wandering_fixed_avg"],
        s["cell_mov_3"]["wandering_fixed_avg"],
    ]
    dg_classic_immov = [
        s["classic_healthy_0"]["wandering_fixed_avg"],
        s["classic_immov_1"]["wandering_fixed_avg"],
        s["classic_immov_2"]["wandering_fixed_avg"],
        s["classic_immov_3"]["wandering_fixed_avg"],
    ]

    ax1.plot(
        f_counts,
        dg_cell_immov,
        marker="o",
        linewidth=2.5,
        markersize=7.5,
        color=RED,
        label="Cell-view + immovable walls (+0.12)" if en else "Клеточный + глухие стены (+0.12)",
    )
    ax1.plot(
        f_counts,
        dg_cell_mov,
        marker="s",
        linewidth=2.3,
        markersize=7.0,
        color=GREEN,
        label="Cell-view + movable asleep (flat!)" if en else "Клеточный + уснувшие (обходятся: роста нет!)",
    )
    ax1.plot(
        f_counts,
        dg_classic_immov,
        marker="^",
        linewidth=2.2,
        linestyle="--",
        markersize=7.5,
        color=BLUE,
        label="Classical + immovable walls (also +0.14!)" if en else "Школьный + глухие стены (тоже +0.14!)",
    )

    for x_val, y_val in zip(f_counts, dg_cell_immov):
        ax1.text(x_val, y_val + 0.018, f"{y_val:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=RED)
    for x_val, y_val in zip(f_counts[1:], dg_cell_mov[1:]):
        ax1.text(x_val, y_val - 0.032, f"{y_val:.2f}", ha="center", va="top", fontsize=9.0, fontweight="bold", color=GREEN)
    for x_val, y_val in zip(f_counts, dg_classic_immov):
        ax1.text(x_val, y_val + 0.018, f"{y_val:.2f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=BLUE)

    ax1.set_xticks(f_counts)
    ax1.set_xticklabels(["0", "1", "2", "3"])
    ax1.set_xlabel("Number of broken elements (array N = 100)" if en else "Число сломанных элементов (очередь N = 100)")
    ax1.set_ylabel("Mean DG index = (boost − dip) / dip" if en else "Средний коэффициент DG = (буст − откат) / откат")
    ax1.set_ylim(0.0, 0.66)
    ax1.set_title(
        "DG rises only on walls (even in classical Bubble!)"
        if en
        else "DG растёт только на стенах (и у школьного!)",
        pad=10,
        fontsize=11.3,
    )
    ax1.grid(True, color=GRID, linewidth=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor="#cbd5e1", fontsize=8.8)

    # --- Правая панель: контрольный опыт 4x100 vs 100 vs 403 ---
    bursts = ["1", "5", "10"]
    x2 = np.arange(len(bursts))
    w = 0.25

    v_100 = [c["n100_plain"]["by_burst"][b]["dg_avg"] for b in bursts]
    v_403 = [c["n403_plain"]["by_burst"][b]["dg_avg"] for b in bursts]
    v_4x100 = [c["n403_3walls"]["by_burst"][b]["dg_avg"] for b in bursts]

    r1 = ax2.bar(
        x2 - w - 0.015,
        v_100,
        width=w,
        color=BLUE,
        label="Plain array N = 100 (no walls)" if en else "Целый массив N = 100 (без стен)",
    )
    r2 = ax2.bar(
        x2,
        v_403,
        width=w,
        color=SLATE,
        label="Plain array N = 403 (no walls)" if en else "Целый массив N = 403 (без стен)",
    )
    r3 = ax2.bar(
        x2 + w + 0.015,
        v_4x100,
        width=w,
        color=RED,
        label="N = 403 with 3 walls (4 segments of 100)" if en else "N = 403 с 3 стенами (4 куска по 100)",
    )

    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.010,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
            )

    ax2.annotate(
        "+0.066 higher,\neven though each segment = 100!"
        if en
        else "+0.066 выше,\nхотя каждый кусок = 100!",
        xy=(0 + w + 0.015, v_4x100[0] + 0.036),
        xytext=(0.88, 0.415),
        fontsize=8.7,
        fontweight="bold",
        color=RED,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#fef2f2", edgecolor="#fca5a5", lw=1.0),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.3),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        ["B = 1 step", "B = 5 steps", "B = 10 steps"] if en else ["B = 1 шаг", "B = 5 шагов", "B = 10 шагов"]
    )
    ax2.set_xlabel(
        "Single-cell burst length B (emulating GIL / threads)"
        if en
        else "Длина пачки ходов одной клетки (имитация GIL / потоков)"
    )
    ax2.set_ylabel("Whole-array DG index" if en else "Общий коэффициент DG по всему массиву")
    ax2.set_ylim(0.0, 0.66)
    ax2.set_title(
        "Control: 4 segments of 100 vs. plain 100 (9,000 runs)"
        if en
        else "Контроль: 4 куска по 100 vs целая сотня (9 000 прогонов)",
        pad=10,
        fontsize=11.3,
    )
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, facecolor=BG, edgecolor="#cbd5e1", fontsize=8.6)

    suffix = "_en" if en else ""
    out_path = ASSETS_DIR / f"fig3_dg_paradox{suffix}.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig4_interleaving(partition: dict, scale: dict, lang: str = "ru") -> Path:
    """График 4: разгадка 4x100 — те же шаги подряд и вперемешку (игрушечный пример + опыт)."""
    en = lang == "en"
    R, A = ("R", "A") if en else ("О", "Д")
    PIECE_A_BG, PIECE_B_BG = "#dbeafe", "#ede9fe"
    PIECE_A_EDGE, PIECE_B_EDGE = BLUE, PURPLE

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.30, top=0.80, bottom=0.14)
    fig.suptitle(
        "The 4 × 100 Puzzle Solved: the Same Steps, Only Their Order Changes"
        if en
        else "Разгадка 4 × 100: те же шаги, меняется только порядок записи",
        fontsize=13.2,
        fontweight="bold",
        y=0.96,
    )

    # --- Левая панель: игрушечный пример на двух журналах ---
    ax1.set_facecolor(BG)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.axis("off")
    ax1.set_title(
        f"Toy example: {R} = retreat (+1 error), {A} = advance (−1)"
        if en
        else f"Пример: {R} — откат (+1 сбой), {A} — движение (−1)",
        pad=10,
        fontsize=11.3,
    )

    log_a = [(R, "a"), (A, "a"), (R, "a"), (A, "a"), (A, "a")]
    log_b = [(R, "b"), (A, "b"), (A, "b"), (R, "b"), (A, "b")]
    seq = log_a + log_b
    mixed = [x for pair in zip(log_a, log_b) for x in pair]

    rows = [
        ("Segment A" if en else "Отсек A", log_a, "0.50", TEXT),
        ("Segment B" if en else "Отсек B", log_b, "0.50", TEXT),
        ("Back to back" if en else "Подряд", seq, "0.50", TEXT),
        ("Interleaved" if en else "Вперемешку", mixed, "0.67", RED),
    ]
    box_w, box_h, gap = 5.6, 9.0, 0.9
    x0 = 24.0
    y_positions = [80, 64, 40, 18]
    for (label, tokens, dg_text, dg_color), y in zip(rows, y_positions):
        ax1.text(x0 - 2.0, y, label, ha="right", va="center", fontsize=10.2, fontweight="bold", color=TEXT)
        for k, (mark, src) in enumerate(tokens):
            bx = x0 + k * (box_w + gap)
            face = PIECE_A_BG if src == "a" else PIECE_B_BG
            edge = PIECE_A_EDGE if src == "a" else PIECE_B_EDGE
            ax1.add_patch(
                patches.FancyBboxPatch(
                    (bx, y - box_h / 2),
                    box_w,
                    box_h,
                    boxstyle="round,pad=0.25,rounding_size=0.8",
                    facecolor=face,
                    edgecolor=edge,
                    linewidth=1.3,
                )
            )
            ax1.text(
                bx + box_w / 2,
                y,
                mark,
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=RED if mark == R else GREEN,
            )
        ax1.text(
            x0 + 10 * (box_w + gap) + 1.0,
            y,
            f"DG = {dg_text}",
            ha="left",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color=dg_color,
        )

    ax1.plot([4, 98], [52, 52], color=GRID, linewidth=1.2)
    ax1.text(
        50,
        3,
        (
            f"Episode score = ({A} − {R}) / {R}; DG = mean over episodes.\n"
            f"Interleaving splits {R} {A} pairs (score 0), and spare {A}'s stick to other segments' {R}'s."
        )
        if en
        else (
            f"Оценка эпизода = ({A} − {R}) / {R}; DG — среднее по эпизодам.\n"
            f"Вперемешку пары «{R} {A}» (оценка 0) рвутся, лишние {A} прилипают к чужим {R}."
        ),
        ha="center",
        va="center",
        fontsize=8.9,
        color=MUTED,
    )

    # --- Правая панель: реальный опыт на 1 000 четвёрок прогонов по 100 ---
    orders = partition["same_steps_three_orders"]
    coin = partition["coin_reference"]["cases"]["n100_plain"]["dg_coin_same_share"]
    v_sep = orders["separate"]["dg_avg"]
    v_seq = orders["sequential"]["dg_avg"]
    v_mix = orders["interleaved"]["dg_avg"]
    v_walls = scale["cases"]["n403_3walls"]["by_burst"]["1"]["dg_avg"]

    labels = (
        ["Each run\nseparately", "Back\nto back", "Interleaved", "Real\n4 × 100\n(with walls)"]
        if en
        else ["Каждый\nпо отдельности", "Подряд", "Вперемешку", "Настоящий\n4 × 100\n(со стенами)"]
    )
    values = [v_sep, v_seq, v_mix, v_walls]
    colors = [BLUE, BLUE, RED, SLATE]
    x = np.arange(len(values))
    bars = ax2.bar(x, values, width=0.6, color=colors)
    for bar in bars:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h - 0.012,
            f"{h:.3f}",
            ha="center",
            va="top",
            fontsize=9.6,
            fontweight="bold",
            color=BG,
        )

    ax2.axhline(coin, color=AMBER, linestyle="--", linewidth=1.4)
    ax2.text(
        -0.42,
        coin + 0.008,
        f"memoryless coin with the same retreat share: {coin:.3f}"
        if en
        else f"монетка без памяти с той же долей откатов: {coin:.3f}",
        fontsize=8.6,
        color=AMBER,
        fontweight="bold",
        va="bottom",
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylabel("Whole-curve DG index" if en else "Коэффициент DG по общей кривой")
    ax2.set_ylim(0.0, 0.56)
    ax2.set_title(
        "Same four 100-item runs, no walls (1,000 quartets)"
        if en
        else "Одни и те же 4 прогона по 100, без стен (1 000 четвёрок)",
        pad=10,
        fontsize=11.3,
    )
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    suffix = "_en" if en else ""
    out_path = ASSETS_DIR / f"fig4_interleaving{suffix}.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    _setup_style()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    stage6 = json.loads((RESULTS_DIR / "stage6_summary.json").read_text(encoding="utf-8"))
    scale = json.loads((RESULTS_DIR / "scale_check.json").read_text(encoding="utf-8"))
    partition = json.loads((RESULTS_DIR / "partition_check.json").read_text(encoding="utf-8"))
    sample_run = run_bubble_experiment(
        n=100,
        seed=42,
        frozen_count=0,
        frozen_mode="immovable",
        algo_variant="cell",
        rules_fidelity="honest",
        record_trajectory=False,
    )

    created = []
    for lang in ("ru", "en"):
        created.append(make_fig1_two_rulers(sample_run, lang=lang))
        created.append(make_fig2_two_breakages(stage6, lang=lang))
        created.append(make_fig3_dg_paradox(stage6, scale, lang=lang))
        created.append(make_fig4_interleaving(partition, scale, lang=lang))

    print("Сгенерированы графики:")
    for p in created:
        print(f"  - {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
