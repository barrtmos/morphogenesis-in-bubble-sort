"""Локальный HTTP-сервер Визуального стенда.

Запуск:
    .venv/bin/python -m web.server --port 8765
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent

from src.bubble_ref import BubbleRunResult, run_bubble_experiment


def _find_plotly_js() -> Path | None:
    try:
        import plotly

        candidate = Path(plotly.__file__).resolve().parent / "package_data" / "plotly.min.js"
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    return None


def extract_dip_boost_episodes(adj_curve: list[int]) -> list[dict]:
    """Находит на кривой Левина полные двухфазные связки «откат вниз -> буст вверх выше прежнего».

    adj_curve — число соседских сбоев на каждом шаге:
      - когда adj_curve РАСТЁТ — порядок по Левину ПАДАЕТ (фаза «откат»);
      - когда следом adj_curve ПАДАЕТ ниже стартового уровня — порядок по Левину
        взлетает ВЫШЕ, чем был до отката (фаза «буст»).
    """
    episodes: list[dict] = []
    total = len(adj_curve)
    t = 0
    while t < total - 2:
        # Ищем начало ухудшения (рост числа соседских сбоев)
        if adj_curve[t + 1] <= adj_curve[t]:
            t += 1
            continue

        t_start = t
        err_before = adj_curve[t_start]

        # 1. Фаза «отката»: идём до пика сбоев (дна порядка по Левину)
        k = t_start + 1
        while k + 1 < total and adj_curve[k + 1] >= adj_curve[k]:
            k += 1
        t_bottom = k
        err_bottom = adj_curve[t_bottom]

        # 2. Фаза «буста»: идём пока сбои снижаются (порядок по Левину растёт)
        m = t_bottom
        best_pos = t_bottom
        best_err = err_bottom
        while m + 1 < total and adj_curve[m + 1] <= adj_curve[m]:
            m += 1
            if adj_curve[m] < best_err:
                best_err = adj_curve[m]
                best_pos = m

        dip_size = err_bottom - err_before
        boost_size = err_bottom - best_err

        # Настоящая связка «откат -> буст»: после отката порядок поднялся ВЫШЕ уровня до отката
        if dip_size > 0 and boost_size > dip_size:
            episodes.append(
                {
                    "start": t_start,
                    "bottom": t_bottom,
                    "end": best_pos,
                    "dip_errors": dip_size,
                    "boost_errors": boost_size,
                    "net_gain_ratio": round((boost_size - dip_size) / dip_size, 2),
                }
            )
            t = best_pos
        else:
            t = t_bottom + 1

    return episodes


def _pack_run_for_ui(res: BubbleRunResult, key: str, title: str) -> dict:
    raw_steps = res.steps or []
    max_pairs = res.n * (res.n - 1) // 2
    max_adj = max(1, res.n - 1)

    # Строим кривую соседских сбоев прямо по кадрам плеера (включая кадры удара об стену)
    frame_adj_curve = [s["metrics"]["adj_errors"] for s in raw_steps]
    episodes = extract_dip_boost_episodes(frame_adj_curve)

    # Размечаем каждый кадр: входит ли он в фазу «отката» или в фазу «буста»
    phase_by_step: dict[int, str] = {}
    for ep in episodes:
        for idx in range(ep["start"] + 1, ep["bottom"] + 1):
            phase_by_step[idx] = "dip"
        for idx in range(ep["bottom"] + 1, ep["end"] + 1):
            phase_by_step[idx] = "boost"

    steps = []
    for s in raw_steps:
        st_idx = s["step"]
        vals = s["values"]
        states = s["states"]
        m = s["metrics"]
        phase = phase_by_step.get(st_idx, "")

        on_own_place = sum(1 for i, v in enumerate(vals) if v == i + 1)
        levin_order_pct = round((1.0 - m["adj_errors"] / max_adj) * 100, 1)
        real_order_pct = round((1.0 - m["inversions"] / max_pairs) * 100, 1) if max_pairs > 0 else 100.0

        steps.append(
            {
                "step": st_idx,
                "values": vals,
                "states": states,
                "swap": s["swap"],
                "blocked": s["blocked"],
                "phase": phase,  # "" | "dip" | "boost"
                "adj_errors": m["adj_errors"],
                "inversions": m["inversions"],
                "spearman": m["spearman"],
                "on_own_place": on_own_place,
                "levin_order_pct": levin_order_pct,
                "real_order_pct": real_order_pct,
                "note": _human_step_text(s, vals, states, phase, lang="en"),
                "note_en": _human_step_text(s, vals, states, phase, lang="en"),
                "note_ru": _human_step_text(s, vals, states, phase, lang="ru"),
            }
        )

    return {
        "key": key,
        "title": title,
        "n": res.n,
        "seed": res.seed,
        "frozen_count": res.actual_frozen_count,
        "frozen_mode": res.frozen_mode,
        "wandering_index": round(res.wandering_fixed, 2),
        "episodes": episodes,
        "steps": steps,
    }


def _human_step_text(
    step_obj: dict,
    vals: list[int],
    states: list[int],
    phase: str,
    lang: str = "ru",
) -> str:
    if lang == "en":
        if step_obj["step"] == 0:
            return f"Start: the exact same shuffled line of {len(vals)} items. Goal: sort by height from 1 to {len(vals)}."

        blocked = step_obj.get("blocked")
        if blocked:
            a, w = blocked
            return f"Item {vals[a]} bumped into glued item {vals[w]} — the wall cannot move, so nobody can pass."

        swap = step_obj.get("swap")
        if swap:
            i, j = swap
            lo_val, hi_val = vals[i], vals[j]
            if phase == "dip":
                return (
                    f"DIP PHASE (PAPER'S RULER): swapped {hi_val} and {lo_val}. Both actually moved closer to home, "
                    f"but adjacent downward steps increased — so the paper's neighbor ruler shows a drop!"
                )
            if phase == "boost":
                return (
                    f"BOOST PHASE (PAPER'S RULER): swapped {hi_val} and {lo_val}. Adjacent steps collapse — "
                    f"the paper's curve jumps upward (while global order simply kept rising steadily all along)."
                )
            if states[i] == 1 or states[j] == 1:
                p_val = lo_val if states[i] == 1 else hi_val
                a_val = hi_val if states[i] == 1 else lo_val
                return f"Active item {a_val} swapped with sleeping item {p_val} — nudging it closer to its target slot."
            return f"Swapped {hi_val} and {lo_val}."

        return ""

    if step_obj["step"] == 0:
        return f"Старт: одна и та же перемешанная очередь из {len(vals)} человек. Задача — встать по росту от 1 до {len(vals)}."

    blocked = step_obj.get("blocked")
    if blocked:
        a, w = blocked
        return f"Участник {vals[a]} ткнулся в приклеенного {vals[w]} — стена не двигается, пройти нельзя."

    swap = step_obj.get("swap")
    if swap:
        i, j = swap
        lo_val, hi_val = vals[i], vals[j]
        if phase == "dip":
            return (
                f"ФАЗА «ОТКАТА» ПО ЛЕВИНУ: поменялись {hi_val} и {lo_val}. Реально оба приблизились к своим местам, "
                f"но соседских ступенек вниз стало больше — линейка Левина рисует спад!"
            )
        if phase == "boost":
            return (
                f"ФАЗА «БУСТА» ПО ЛЕВИНУ: поменялись {hi_val} и {lo_val}. Соседние ступеньки схлопываются — "
                f"линия Левина резко отыгрывает вверх (а реальный порядок просто спокойно рос всё это время)."
            )
        if states[i] == 1 or states[j] == 1:
            p_val = lo_val if states[i] == 1 else hi_val
            a_val = hi_val if states[i] == 1 else lo_val
            return f"Живой участник {a_val} поменялся со спящим {p_val} — передвинул его ближе к нужному месту."
        return f"Поменялись местами {hi_val} и {lo_val}."

    return ""


def _pick_unified_seed(n: int = 12, start_from: int = 5) -> int:
    """Находит номер расклада, где на ОДНОЙ И ТОЙ ЖЕ очереди из 12 человек видны все эффекты сразу."""
    for s in range(start_from, start_from + 1500):
        r0 = run_bubble_experiment(n=n, seed=s, frozen_count=0, frozen_mode="movable")
        rs1 = run_bubble_experiment(n=n, seed=s, frozen_count=1, frozen_mode="movable")
        rs2 = run_bubble_experiment(n=n, seed=s, frozen_count=2, frozen_mode="movable")
        rw1 = run_bubble_experiment(n=n, seed=s, frozen_count=1, frozen_mode="immovable")
        rw2 = run_bubble_experiment(n=n, seed=s, frozen_count=2, frozen_mode="immovable")

        w1_pos = rw1.initial_states.index(2)
        wrong_s2 = sum(1 for i, v in enumerate(rs2.final_values) if v != i + 1)
        wrong_w1 = sum(1 for i, v in enumerate(rw1.final_values) if v != i + 1)

        if (
            3 <= w1_pos <= n - 4
            and wrong_w1 >= 7
            and wrong_s2 >= 4
            and len(extract_dip_boost_episodes(r0.curve_adj_errors)) >= 2
            and len(extract_dip_boost_episodes(rs1.curve_adj_errors)) >= 2
            and len(extract_dip_boost_episodes(rs2.curve_adj_errors)) >= 1
            and len(extract_dip_boost_episodes(rw1.curve_adj_errors)) >= 1
        ):
            return s
    return 5


def build_unified_modes(random_roll: bool = False) -> dict[str, dict]:
    """Строит все 5 режимов строго на ОДНОЙ И ТОЙ ЖЕ стартовой очереди из 12 человек."""
    start_seed = random.randint(10, 4000) if random_roll else 5
    seed = _pick_unified_seed(12, start_seed)

    r_healthy = run_bubble_experiment(n=12, seed=seed, frozen_count=0, frozen_mode="movable", record_trajectory=True)
    r_sleep1 = run_bubble_experiment(n=12, seed=seed, frozen_count=1, frozen_mode="movable", record_trajectory=True)
    r_sleep2 = run_bubble_experiment(n=12, seed=seed, frozen_count=2, frozen_mode="movable", record_trajectory=True)
    r_wall1 = run_bubble_experiment(n=12, seed=seed, frozen_count=1, frozen_mode="immovable", record_trajectory=True)
    r_wall2 = run_bubble_experiment(n=12, seed=seed, frozen_count=2, frozen_mode="immovable", record_trajectory=True)

    return {
        "healthy": _pack_run_for_ui(r_healthy, "healthy", "Без поломок"),
        "sleep1": _pack_run_for_ui(r_sleep1, "sleep1", "1 уснул (толкаемый)"),
        "sleep2": _pack_run_for_ui(r_sleep2, "sleep2", "2 уснули (толкаемые)"),
        "wall1": _pack_run_for_ui(r_wall1, "wall1", "1 приклеен (стена)"),
        "wall2": _pack_run_for_ui(r_wall2, "wall2", "2 приклеены (стены)"),
    }


def discover_tests_metadata() -> list[dict]:
    tests_dir = PROJECT_ROOT / "tests"
    items: list[dict] = []
    if not tests_dir.is_dir():
        return items

    for path in sorted(tests_dir.glob("test_*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except Exception:
            continue
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                doc = (ast.get_docstring(node) or "").strip()
                nodeid = f"tests/{path.name}::{node.name}"
                items.append({"nodeid": nodeid, "description": doc or node.name, "status": "not_run"})
    return items


def run_pytest_suite() -> dict:
    discovered = {item["nodeid"]: item for item in discover_tests_metadata()}
    if not discovered:
        return {"ran": False, "summary": "Тесты не найдены.", "tests": []}

    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "--tb=short", "tests"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    elapsed = round(time.perf_counter() - t0, 3)

    for line in (proc.stdout or "").splitlines():
        ls = line.strip()
        for nodeid, item in discovered.items():
            if ls.startswith(nodeid):
                if " PASSED" in ls:
                    item["status"] = "passed"
                elif " FAILED" in ls or " ERROR" in ls:
                    item["status"] = "failed"

    tests_list = list(discovered.values())
    passed = sum(1 for t in tests_list if t["status"] == "passed")
    failed = sum(1 for t in tests_list if t["status"] == "failed")
    total = len(tests_list)
    return {
        "ran": True,
        "passed": passed,
        "failed": failed,
        "total": total,
        "elapsed": elapsed,
        "summary": f"Passed: {passed} of {total} ({elapsed} s)"
        if failed == 0
        else f"Failed: {failed} of {total}",
        "summary_en": f"Passed: {passed} of {total} ({elapsed} s)"
        if failed == 0
        else f"Failed: {failed} of {total}",
        "summary_ru": f"Проверено: {passed} из {total} успешно ({elapsed} с)"
        if failed == 0
        else f"Ошибок: {failed} из {total}",
        "tests": tests_list,
    }


class StandRequestHandler(BaseHTTPRequestHandler):
    modes_cache: dict[str, dict] | None = None
    plotly_js_bytes: bytes | None = None
    last_tests_result: dict | None = None

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"[stand] {fmt % args}\n")

    def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(self, data: bytes, content_type: str, cache: str = "no-store") -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        route = urlparse(self.path).path

        if route in ("/", "/index.html"):
            self._send_bytes((WEB_DIR / "index.html").read_bytes(), "text/html; charset=utf-8")
            return

        if route == "/plotly.min.js":
            if StandRequestHandler.plotly_js_bytes is None:
                p = _find_plotly_js()
                StandRequestHandler.plotly_js_bytes = p.read_bytes() if p else b""
            self._send_bytes(
                StandRequestHandler.plotly_js_bytes,
                "application/javascript; charset=utf-8",
                cache="public, max-age=3600",
            )
            return

        if route == "/api/modes":
            if StandRequestHandler.modes_cache is None:
                StandRequestHandler.modes_cache = build_unified_modes(random_roll=False)
            self._send_json({"modes": StandRequestHandler.modes_cache})
            return

        if route == "/api/stage6":
            s6_path = PROJECT_ROOT / "results" / "stage6_summary.json"
            if s6_path.is_file():
                self._send_bytes(s6_path.read_bytes(), "application/json; charset=utf-8")
            else:
                self._send_json({"error": "Данные Этапа 6 ещё не сгенерированы."}, status=HTTPStatus.NOT_FOUND)
            return

        if route == "/api/tests-status":
            if StandRequestHandler.last_tests_result is not None:
                self._send_json(StandRequestHandler.last_tests_result)
                return
            tests = discover_tests_metadata()
            self._send_json(
                {
                    "ran": False,
                    "total": len(tests),
                    "summary": f"Ready to run ({len(tests)} checks).",
                    "summary_en": f"Ready to run ({len(tests)} checks).",
                    "summary_ru": f"Готово к запуску ({len(tests)} проверок).",
                    "tests": tests,
                }
            )
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        route = urlparse(self.path).path

        if route == "/api/reroll":
            StandRequestHandler.modes_cache = build_unified_modes(random_roll=True)
            self._send_json({"modes": StandRequestHandler.modes_cache})
            return

        if route == "/api/run-tests":
            result = run_pytest_suite()
            StandRequestHandler.last_tests_result = result
            self._send_json(result)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Визуальный стенд проверки тезиса Левина")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    server = ReusableThreadingHTTPServer((args.host, args.port), StandRequestHandler)
    print(f"Визуальный стенд запущен: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
