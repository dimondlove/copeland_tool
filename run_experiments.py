#!/usr/bin/env python3
"""
Прогонщик серии экспериментов: для каждого запуска генерирует набор профилей, обрабатывает его,
сохраняет отчёт в UTF-8 и удаляет данные (чтобы не занимать диск).

    python run_experiments.py --list                     # показать план, размеры, что уже сделано
    python run_experiments.py basic                      # основная часть (E1, E2, E3, E5, E6, E7)
    python run_experiments.py E1 E2                      # только выбранные серии
    python run_experiments.py heavy --max-rows 0         # тяжёлые запуски (часы, десятки ГБ), без лимита
    python run_experiments.py basic --zip                # в конце упаковать отчёты в reports.zip

Уже готовые отчёты пропускаются (можно прервать и продолжить позже); --force пересчитывает заново.
Серии:
    E1  3 кандидата, избирателей 3..20: со связями и только строгие
    E2  4 кандидата: строгие 3..10, со связями 3..6
    E3  5 кандидатов: строгие 3..5, со связями 3
    E5  то же с разрешением ничьих по Борда (--tiebreak borda)
    E6  примеры профилей (циклы, ничьи, расхождение с Борда) с подробным разбором
    E7  полные CSV для небольших наборов (для углублённого анализа)
    heavy  очень большие наборы (часы и десятки ГБ)
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from generate_profiles import estimate, human_bytes

HERE = Path(__file__).resolve().parent


def task(m: int, n: int, strict: bool, tag: str, extra=(), csv_out: bool = False) -> dict:
    mode = "strict" if strict else "weak"
    return {"name": f"{tag}m{m}_n{n:02d}_{mode}", "m": m, "n": n, "strict": strict,
            "args": list(extra), "csv": csv_out}


def build_plan() -> dict[str, list[dict]]:
    plan: dict[str, list[dict]] = {}
    plan["E1"] = ([task(3, n, True, "E1_") for n in range(3, 21)]
                  + [task(3, n, False, "E1_") for n in range(3, 21)])
    plan["E2"] = ([task(4, n, True, "E2_") for n in range(3, 11)]
                  + [task(4, n, False, "E2_") for n in range(3, 7)])
    plan["E3"] = [task(5, n, True, "E3_") for n in (3, 4, 5)] + [task(5, 3, False, "E3_")]
    tb = ["--tiebreak", "borda"]
    plan["E5"] = ([task(3, n, s, "E5_borda_", tb) for n in range(3, 13) for s in (True, False)]
                  + [task(4, n, True, "E5_borda_", tb) for n in range(3, 9)]
                  + [task(4, n, False, "E5_borda_", tb) for n in (3, 4, 5)]
                  + [task(5, n, True, "E5_borda_", tb) for n in (3, 4)])
    plan["E6"] = [
        task(3, 3, True, "E6_cycle_", ["--only", "cycle", "--max-print", "5", "--detail"]),
        task(3, 5, True, "E6_cycle_", ["--only", "cycle", "--max-print", "5"]),
        task(3, 4, False, "E6_tie_", ["--only", "tie", "--max-print", "10"]),
        task(4, 3, True, "E6_borda_differs_", ["--only", "borda-differs", "--max-print", "10", "--detail"]),
        task(4, 4, False, "E6_no_condorcet_", ["--only", "no-condorcet", "--max-print", "10"]),
        task(5, 3, True, "E6_cycle_", ["--only", "cycle", "--max-print", "5"]),
    ]
    plan["E7"] = ([task(3, n, False, "E7_csv_", csv_out=True) for n in (3, 4, 5, 6)]
                  + [task(3, n, True, "E7_csv_", csv_out=True) for n in (3, 4, 5, 6, 8)]
                  + [task(4, n, True, "E7_csv_", csv_out=True) for n in (3, 4, 5)]
                  + [task(4, 3, False, "E7_csv_", csv_out=True)])
    plan["heavy"] = ([task(4, n, True, "H_") for n in (11, 12)]
                     + [task(4, 7, False, "H_"), task(5, 4, False, "H_"), task(5, 6, True, "H_")])
    return plan


BASIC = ["E1", "E2", "E3", "E5", "E6", "E7"]


def report_path(out: Path, t: dict) -> Path:
    return out / f"{t['name']}.txt"


def describe(t: dict, out: Path) -> tuple[int, str, bool]:
    est = estimate(t["m"], t["n"], t["strict"], False)
    return est["rows"], human_bytes(est["bytes"]), report_path(out, t).exists()


def run_task(t: dict, out: Path, tmp: Path, workers: int, py: str) -> dict:
    est = estimate(t["m"], t["n"], t["strict"], False)
    data_dir = tmp / t["name"]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    t0 = time.time()
    gen_cmd = [py, str(HERE / "generate_profiles.py"), "-m", str(t["m"]), "-n", str(t["n"]),
               "-o", str(data_dir), "--yes", "--quiet", "--overwrite"] + (["--strict"] if t["strict"] else [])
    g = subprocess.run(gen_cmd, capture_output=True, env=env, cwd=HERE)
    if g.returncode != 0:
        raise RuntimeError("генерация не удалась: " + g.stderr.decode("utf-8", "replace").strip())
    t_gen = time.time() - t0
    try:
        w = workers if workers >= 0 else (0 if est["rows"] > 3_000_000 else 1)
        cmd = [py, str(HERE / "copeland.py"), str(data_dir), "--quiet", "--workers", str(w)]
        if not any(a in t["args"] for a in ("--max-print",)):
            cmd += ["--max-print", "0"]
        cmd += t["args"]
        if t["csv"]:
            cmd += ["--csv", str(out / f"{t['name']}.csv"), "--csv-max-rows", "0"]
        t1 = time.time()
        p = subprocess.run(cmd, capture_output=True, env=env, cwd=HERE)
        if p.returncode != 0:
            raise RuntimeError("обработка не удалась: " + p.stderr.decode("utf-8", "replace").strip())
        t_proc = time.time() - t1
        header = (f"# Запуск: кандидатов {t['m']}, избирателей {t['n']}, "
                  f"{'только строгие ранжирования' if t['strict'] else 'ранжирования со связями'}"
                  + (f", параметры: {' '.join(t['args'])}" if t["args"] else "") + "\n")
        report_path(out, t).write_text(header + p.stdout.decode("utf-8", "replace"), encoding="utf-8")
    finally:
        shutil.rmtree(data_dir, ignore_errors=True)
    return {"name": t["name"], "m": t["m"], "n": t["n"], "strict": t["strict"], "rows": est["rows"],
            "gen_sec": round(t_gen, 1), "proc_sec": round(t_proc, 1)}


def main() -> int:
    plan = build_plan()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="*", help=f"серии: {', '.join(plan)} или basic (по умолчанию basic)")
    ap.add_argument("--list", action="store_true", help="показать план и выйти")
    ap.add_argument("--force", action="store_true", help="пересчитать даже готовые отчёты")
    ap.add_argument("--max-rows", type=int, default=1_000_000_000,
                    help="пропускать запуски с большим числом профилей (по умолчанию 1 млрд; 0 = без лимита)")
    ap.add_argument("--workers", type=int, default=-1,
                    help="процессов для подсчёта (-1 = авто: все ядра на больших наборах; 0 = все ядра; 1 = один)")
    ap.add_argument("--out", default="reports", help="папка для отчётов")
    ap.add_argument("--tmp", default="data/tmp_runs", help="временная папка для наборов профилей")
    ap.add_argument("--zip", action="store_true", help="в конце упаковать отчёты в <out>.zip")
    a = ap.parse_args()

    names = a.sets or ["basic"]
    chosen: list[str] = []
    for s in names:
        group = BASIC if s == "basic" else [s]
        for g in group:
            if g not in plan:
                ap.error(f"неизвестная серия '{g}'. Доступны: {', '.join(plan)}, basic")
            if g not in chosen:
                chosen.append(g)
    out, tmp = Path(a.out), Path(a.tmp)
    tasks = [(g, t) for g in chosen for t in plan[g]]

    if a.list:
        print(f"{'серия':6} {'запуск':34} {'профилей':>16} {'диск':>10}  статус")
        total_rows = 0
        for g, t in tasks:
            rows, size, done = describe(t, out)
            skip = a.max_rows and rows > a.max_rows
            total_rows += 0 if (done or skip) else rows
            print(f"{g:6} {t['name']:34} {rows:>16,} {size:>10}  {'готово' if done else ('пропуск (лимит)' if skip else 'ждёт')}".replace(",", " "))
        print(f"\nВсего профилей к обработке: {total_rows:,}".replace(",", " "))
        return 0

    out.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.csv"
    new = not manifest.exists()
    done_n = failed = 0
    with manifest.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";")
        if new:
            w.writerow(["запуск", "кандидатов", "избирателей", "только_строгие", "профилей", "генерация_с", "обработка_с"])
        for i, (g, t) in enumerate(tasks, start=1):
            rows, size, done = describe(t, out)
            rows_txt = f"{rows:,}".replace(",", " ")
            tag = f"[{i}/{len(tasks)}] {g} {t['name']} ({rows_txt} профилей, {size})"
            if done and not a.force:
                print(f"{tag}: уже готово, пропуск")
                continue
            if a.max_rows and rows > a.max_rows:
                print(f"{tag}: пропуск (больше --max-rows {a.max_rows}; для тяжёлых запусков добавьте --max-rows 0)")
                continue
            print(f"{tag}: запуск...", flush=True)
            try:
                r = run_task(t, out, tmp, a.workers, sys.executable)
            except (RuntimeError, OSError) as exc:
                failed += 1
                print(f"   ОШИБКА: {exc}")
                continue
            done_n += 1
            w.writerow([r["name"], r["m"], r["n"], int(r["strict"]), r["rows"], r["gen_sec"], r["proc_sec"]])
            fh.flush()
            print(f"   готово: генерация {r['gen_sec']} с, обработка {r['proc_sec']} с")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nГотово запусков: {done_n}, ошибок: {failed}. Отчёты: {out}/")
    if a.zip:
        archive = shutil.make_archive(str(out), "zip", root_dir=str(out))
        print(f"Архив для отправки: {archive} ({human_bytes(Path(archive).stat().st_size)})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())