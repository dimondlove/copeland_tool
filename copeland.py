#!/usr/bin/env python3
"""
Инструмент анализа коллективного выбора: процедура Копленда. Обработка файлов с профилями.

Режим 1 (основной): обработка файлов, созданных generate_profiles.py: все возможные профили.
        python copeland.py profiles_4c_5v/                    # папка с meta.json и файлами part_*.npy
        python copeland.py profiles/part_0001.npy profiles/part_0002.npy   # несколько файлов
Режим 2: один профиль из текстового файла.
        python copeland.py profile.txt

Для каждого профиля: очки Копленда, победитель(и), победитель/проигравший Кондорсе, цикл большинства,
итоговое ранжирование. В конце сводка по всему набору. Ограничения набора: 3-5 кандидатов, 3-20 избирателей.

Соглашения: связь в ранжировании избирателя (ab>c) = нет предпочтения (в паре a,b он не голосует);
в дуэли побеждает тот, кого строго предпочитает больше избирателей, при равенстве ничья;
очки Копленда = победы - поражения; Борда со связями: строго худшая даёт 1 очко, равная 0,5.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from copeland_core import (LETTERS, ProfileError, _tables, analyze_chunk, copeland, format_report, group_ranking,
                           parse_profile, pattern_table, profile_label, profile_rows)

META_NAME = "meta.json"
DEFAULT_MAX_PRINT = 100
DEFAULT_CSV_MAX_ROWS = 2_000_000
CHUNK_BYTES = 32_000_000
ONLY_CHOICES = ["cycle", "no-condorcet", "condorcet", "tie", "unique", "borda-differs"]
ONLY_HELP = {
    "cycle": "есть цикл в отношении «побеждает большинство»",
    "no-condorcet": "нет победителя Кондорсе",
    "condorcet": "есть победитель Кондорсе",
    "tie": "ничья за первое место по Копленду",
    "unique": "единственный победитель по Копленду",
    "borda-differs": "победитель(и) по Копленду и по Борда различаются",
}


# --------------------------------------------------------------------------
# Наборы файлов
# --------------------------------------------------------------------------
@dataclass
class Dataset:
    meta_path: Path
    meta: dict
    shards: list[Path] = field(default_factory=list)

    @property
    def m(self) -> int:
        return self.meta["candidates"]

    @property
    def n(self) -> int:
        return self.meta["voters"]

    @property
    def ordered(self) -> bool:
        return self.meta["ordered"]

    @property
    def orders(self):
        return [tuple(tuple(block) for block in o) for o in self.meta["orders"]]

    @property
    def title(self) -> str:
        kind = "только строгие" if self.meta["strict"] else "со связями"
        who = "избиратели различимы" if self.ordered else "избиратели неразличимы"
        return f"кандидатов {self.m}, избирателей {self.n}, ранжирований {self.meta['n_orders']} ({kind}; {who})"


def load_meta(meta_path: Path) -> dict:
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProfileError(f"Не удалось прочитать {meta_path}: {exc}") from exc
    for key in ("candidates", "voters", "orders", "shards", "ordered", "n_orders"):
        if key not in meta:
            raise ProfileError(f"{meta_path}: в описании набора нет поля '{key}' (файл создан другой программой?).")
    return meta


def resolve_inputs(paths: list[str]) -> list[Dataset]:
    """Папки, meta.json и файлы .npy -> наборы с выбранными файлами (дубликаты убираются)."""
    datasets: dict[Path, Dataset] = {}
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            meta_path, selected = p / META_NAME, None
        elif p.suffix.lower() == ".json":
            meta_path, selected = p, None
        elif p.suffix.lower() == ".npy":
            meta_path, selected = p.parent / META_NAME, p
        else:
            raise ProfileError(f"Не понимаю тип входа '{raw}': ожидается папка набора, meta.json или файл .npy.")
        if not p.exists():
            raise ProfileError(f"Не найден: {raw}")
        if not meta_path.exists():
            raise ProfileError(f"Рядом с {raw} нет {META_NAME}: без описания набора файлы нельзя расшифровать. "
                               "Файлы нужно создавать через generate_profiles.py.")
        key = meta_path.resolve()
        if key not in datasets:
            datasets[key] = Dataset(meta_path, load_meta(meta_path))
        ds = datasets[key]
        files = [meta_path.parent / s["file"] for s in ds.meta["shards"]] if selected is None else [selected]
        for f in files:
            if not f.exists():
                raise ProfileError(f"Файл набора не найден: {f}")
            if f.resolve() not in seen:
                seen.add(f.resolve())
                ds.shards.append(f)
    return list(datasets.values())


# --------------------------------------------------------------------------
# Обработка
# --------------------------------------------------------------------------
@dataclass
class Summary:
    m: int
    total: int = 0
    n_winners: dict = field(default_factory=dict)
    unique_wins: np.ndarray = None
    in_tie_wins: np.ndarray = None
    with_cw: int = 0
    cw_violations: int = 0
    cycles: int = 0
    borda_same: int = 0
    selected: int = 0
    printed: int = 0
    csv_rows: int = 0
    pattern_counts: np.ndarray = None

    def __post_init__(self):
        self.unique_wins = np.zeros(self.m, dtype=np.int64)
        self.in_tie_wins = np.zeros(self.m, dtype=np.int64)
        self.pattern_counts = np.zeros(pattern_table(self.m)["size"], dtype=np.int64)

    def add_chunk(self, res: dict, win_mask, n_w, borda_mask, n_selected: int) -> None:
        self.total += len(n_w)
        for k, c in zip(*np.unique(n_w, return_counts=True)):
            self.n_winners[int(k)] = self.n_winners.get(int(k), 0) + int(c)
        self.unique_wins += (win_mask & (n_w == 1)[:, None]).sum(axis=0)
        self.in_tie_wins += (win_mask & (n_w > 1)[:, None]).sum(axis=0)
        has_cw = res["cw"] >= 0
        self.with_cw += int(has_cw.sum())
        rows_cw = np.flatnonzero(has_cw)
        self.cw_violations += int((~(win_mask[rows_cw, res["cw"][rows_cw]] & (n_w[rows_cw] == 1))).sum())
        self.cycles += int(res["cycle"].sum())
        self.borda_same += int((win_mask == borda_mask).all(axis=1).sum())
        self.selected += n_selected
        self.pattern_counts += np.bincount(res["code"], minlength=len(self.pattern_counts))

    def merge(self, o: "Summary") -> None:
        self.total += o.total
        for k, v in o.n_winners.items():
            self.n_winners[k] = self.n_winners.get(k, 0) + v
        self.unique_wins += o.unique_wins
        self.in_tie_wins += o.in_tie_wins
        self.with_cw += o.with_cw
        self.cw_violations += o.cw_violations
        self.cycles += o.cycles
        self.borda_same += o.borda_same
        self.selected += o.selected
        self.pattern_counts += o.pattern_counts


def select_mask(only: str | None, res: dict, win_mask: np.ndarray, n_w: np.ndarray, borda_mask: np.ndarray) -> np.ndarray:
    if only is None:
        return np.ones(len(n_w), dtype=bool)
    return {"cycle": lambda: res["cycle"], "no-condorcet": lambda: res["cw"] < 0, "condorcet": lambda: res["cw"] >= 0,
            "tie": lambda: n_w > 1, "unique": lambda: n_w == 1,
            "borda-differs": lambda: ~(win_mask == borda_mask).all(axis=1)}[only]()


def winner_masks(res: dict, tiebreak: str | None):
    scores, borda = res["scores"], res["borda"]
    win_mask = scores == scores.max(axis=1, keepdims=True)
    if tiebreak == "borda":
        tb = np.where(win_mask, borda, -np.inf)
        win_mask &= tb == tb.max(axis=1, keepdims=True)
    return win_mask, win_mask.sum(axis=1), borda == borda.max(axis=1, keepdims=True)


def fmt_int(x: int) -> str:
    return f"{x:,}".replace(",", " ")


def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


_G: dict = {}


def _init_worker(orders, m, n_orders, tiebreak, only):
    _G.update(B=_tables(orders, m)[0], m=m, K=n_orders, tiebreak=tiebreak, only=only)


def _load_idx(path, start, stop, K) -> np.ndarray:
    idx = np.asarray(np.load(path, mmap_mode="r")[start:stop], dtype=np.intp)
    if idx.size and (idx.max() >= K or idx.min() < 0):
        raise ProfileError(f"{Path(path).name}: номера ранжирований вне диапазона 0..{K - 1} (файл повреждён или не от этого набора).")
    return idx


def _worker(task) -> Summary:
    path, start, stop = task
    idx = _load_idx(path, start, stop, _G["K"])
    res = analyze_chunk(idx, _G["B"])
    win_mask, n_w, borda_mask = winner_masks(res, _G["tiebreak"])
    sel = select_mask(_G["only"], res, win_mask, n_w, borda_mask)
    s = Summary(_G["m"])
    s.add_chunk(res, win_mask, n_w, borda_mask, int(sel.sum()))
    return s


def process_dataset(ds: Dataset, *, tiebreak: str | None, only: str | None, max_print: int, detail: bool,
                    csv_writer=None, csv_max_rows: int = DEFAULT_CSV_MAX_ROWS, quiet: bool = False,
                    workers: int = 1, out=None) -> Summary:
    """
    Обрабатывает все файлы набора. Пока нужно что-то выводить на экран или писать в CSV, идёт последовательная
    обработка; остальное (только подсчёт сводки) распараллеливается на workers процессов (0 = все ядра).
    """
    out = out or sys.stdout
    workers = (os.cpu_count() or 1) if workers == 0 else max(1, workers)
    m, n = ds.m, ds.n
    orders, labels, K = ds.orders, ds.meta["labels"], ds.meta["n_orders"]
    B, _ = _tables(orders, m)
    chunk = int(min(2_000_000, max(1000, CHUNK_BYTES // (n * m * m * 2))))

    tasks, total_rows = [], 0
    for shard in ds.shards:
        arr = np.load(shard, mmap_mode="r")
        if arr.ndim != 2 or arr.shape[1] != n:
            raise ProfileError(f"{shard.name}: ожидается матрица с {n} столбцами (избиратели), получено {arr.shape}.")
        total_rows += arr.shape[0]
        tasks += [(str(shard), st, min(st + chunk, arr.shape[0])) for st in range(0, arr.shape[0], chunk)]

    s = Summary(m)
    t0, last_print, done, num = time.time(), 0.0, 0, 0

    def progress(force=False):
        nonlocal last_print
        now = time.time()
        if quiet or not total_rows or (not force and now - last_print < 1.0):
            return
        last_print = now
        eta = (now - t0) * (total_rows - done) / max(done, 1)
        print(f"\r  обработано {100 * done / total_rows:5.1f}% ({fmt_int(done)} из {fmt_int(total_rows)}), "
              f"осталось ~{fmt_time(eta)}   ", end="", file=sys.stderr, flush=True)

    pos = 0
    while pos < len(tasks):
        want_print = s.printed < max_print
        want_csv = csv_writer is not None and (csv_max_rows == 0 or s.csv_rows < csv_max_rows)
        if workers > 1 and not (want_print or want_csv):
            break
        path, start, stop = tasks[pos]
        pos += 1
        idx = _load_idx(path, start, stop, K)
        res = analyze_chunk(idx, B)
        scores, borda = res["scores"], res["borda"]
        win_mask, n_w, borda_mask = winner_masks(res, tiebreak)
        sel = np.flatnonzero(select_mask(only, res, win_mask, n_w, borda_mask))
        s.add_chunk(res, win_mask, n_w, borda_mask, len(sel))
        for r in (sel if (want_print or want_csv) else []):
            if not want_print and not want_csv:
                break
            number = num + int(r) + 1
            label = profile_label(idx[r], labels, ds.ordered)
            winners = ",".join(LETTERS[a] for a in np.flatnonzero(win_mask[r]))
            cw = LETTERS[res["cw"][r]] if res["cw"][r] >= 0 else "нет"
            cl = LETTERS[res["cl"][r]] if res["cl"][r] >= 0 else "нет"
            if want_csv:
                csv_writer.writerow([number, label] + scores[r].tolist() + [f"{x:g}" for x in borda[r]]
                                    + [winners, cw, cl, "да" if res["cycle"][r] else "нет"])
                s.csv_rows += 1
                want_csv = csv_max_rows == 0 or s.csv_rows < csv_max_rows
            if want_print:
                s.printed += 1
                if detail:
                    ref = copeland(profile_rows(idx[r], orders, ds.ordered), tiebreak, check_limits=False)
                    print(f"\n{'=' * 78}\nВариант №{number}: {label}\n{'-' * 78}\n{format_report(ref)}", file=out)
                else:
                    sc = ", ".join(f"{LETTERS[a]}={scores[r][a]}" for a in range(m))
                    rk = group_ranking(scores[r], borda[r] if tiebreak == "borda" else None)
                    extra = "" if cw != "нет" else (" [цикл]" if res["cycle"][r] else "")
                    print(f"№{number}: {label}\n      очки: {sc} | победитель: {winners} | Кондорсе: {cw}{extra} | {rk}", file=out)
                want_print = s.printed < max_print
        num += len(idx)
        done += len(idx)
        progress()

    if pos < len(tasks):
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(orders, m, K, tiebreak, only)) as pool:
            for part in pool.imap_unordered(_worker, tasks[pos:], chunksize=2):
                s.merge(part)
                done += part.total
                progress()
    if not quiet and total_rows:
        print("\r" + " " * 90 + "\r", end="", file=sys.stderr)
    return s


def print_summary(s: Summary, m: int, only: str | None, csv_path, csv_max_rows: int, out=None) -> None:
    out = out or sys.stdout
    pct = lambda x: f"{100 * x / s.total:.1f}%"  # noqa: E731
    print(f"\n{'=' * 78}\nИТОГИ по {fmt_int(s.total)} профилям", file=out)
    if only:
        print(f"Фильтр --only {only} ({ONLY_HELP[only]}): подходит {fmt_int(s.selected)} ({pct(s.selected)}); "
              f"выведено в консоль {s.printed}.", file=out)
    elif s.total > s.printed:
        print(f"(в консоль выведено {s.printed}; полный список можно получить через --csv)", file=out)
    print("Число победителей по Копленду:", ", ".join(f"{k}: {fmt_int(v)} ({pct(v)})" for k, v in sorted(s.n_winners.items())), file=out)
    no_cw = s.total - s.with_cw
    print(f"Есть победитель Кондорсе: {fmt_int(s.with_cw)} ({pct(s.with_cw)}); нет: {fmt_int(no_cw)} ({pct(no_cw)})", file=out)
    print(f"Есть цикл в отношении «побеждает большинство»: {fmt_int(s.cycles)} ({pct(s.cycles)}) "
          "(цикл может быть среди остальных кандидатов, тогда победитель Кондорсе всё равно существует)", file=out)
    ok = "да" if s.cw_violations == 0 else f"НЕТ, нарушений: {s.cw_violations}"
    print(f"Проверка: Копленд выбирает единственным победителем победителя Кондорсе везде, где он есть: {ok}", file=out)
    print(f"Победитель(и) по Копленду совпадают с победителем(ями) по Борда: {fmt_int(s.borda_same)} ({pct(s.borda_same)})", file=out)
    print("Сколько раз кандидат побеждает единолично / в ничьей:", file=out)
    for a in range(m):
        print(f"  {LETTERS[a]}: {fmt_int(int(s.unique_wins[a]))} / {fmt_int(int(s.in_tie_wins[a]))}", file=out)
    t = pattern_table(m)["size"]
    seen = int((s.pattern_counts > 0).sum())
    print(f"Различных исходов попарных сравнений (кто кого побеждает в каждой паре) реализовано: {fmt_int(seen)} из {fmt_int(t)} возможных "
          f"(3^{m * (m - 1) // 2}); результат Копленда определяется только этим исходом.", file=out)
    if csv_path:
        cut = csv_max_rows and s.csv_rows >= csv_max_rows and (s.selected > s.csv_rows)
        print(f"CSV: записано {fmt_int(s.csv_rows)} строк в {csv_path}"
              + (f" (достигнут лимит --csv-max-rows {fmt_int(csv_max_rows)}; 0 = без лимита)" if cut else ""), file=out)


# --------------------------------------------------------------------------
# Командная строка
# --------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="папка набора, файлы part_*.npy / meta.json или один текстовый файл профиля")
    ap.add_argument("--tiebreak", choices=["borda"], default=None, help="разрешать ничьи по Копленду очками Борда")
    ap.add_argument("--only", choices=ONLY_CHOICES, help="показывать/сохранять только профили такого типа "
                    "(" + "; ".join(f"{k}: {v}" for k, v in ONLY_HELP.items()) + "); сводка считается по всем")
    ap.add_argument("--max-print", type=int, default=DEFAULT_MAX_PRINT, help="сколько вариантов выводить в консоль")
    ap.add_argument("--detail", action="store_true", help="для каждого выведенного варианта печатать полный отчёт")
    ap.add_argument("--csv", metavar="FILE", help="сохранить результаты по вариантам в CSV (разделитель ;)")
    ap.add_argument("--csv-max-rows", type=int, default=DEFAULT_CSV_MAX_ROWS,
                    help="лимит строк CSV (по умолчанию 2 млн; 0 = без лимита; CSV по миллиардам строк неподъёмен)")
    ap.add_argument("--json", metavar="FILE", dest="json_out", help="(текстовый профиль) сохранить результат в JSON")
    ap.add_argument("--workers", type=int, default=1,
                    help="число параллельных процессов для подсчёта сводки (0 = все ядра; по умолчанию 1)")
    ap.add_argument("--quiet", action="store_true", help="без индикатора прогресса")
    a = ap.parse_args(argv)

    try:
        if len(a.inputs) == 1 and Path(a.inputs[0]).suffix.lower() not in (".npy", ".json") and not Path(a.inputs[0]).is_dir():
            return run_text_profile(a)
        datasets = resolve_inputs(a.inputs)
        for ds in datasets:
            print(f"Набор: {ds.title}; файлов: {len(ds.shards)}")
            writer, fh, csv_path = None, None, None
            if a.csv:
                csv_path = a.csv if len(datasets) == 1 else str(Path(a.csv).with_name(
                    f"{Path(a.csv).stem}_{ds.m}c_{ds.n}v{Path(a.csv).suffix}"))
                fh = open(csv_path, "w", newline="", encoding="utf-8-sig")
                writer = csv.writer(fh, delimiter=";")
                writer.writerow(["номер", "профиль"] + [f"очки_{LETTERS[i]}" for i in range(ds.m)]
                                + [f"борда_{LETTERS[i]}" for i in range(ds.m)]
                                + ["победители", "победитель_Кондорсе", "проигравший_Кондорсе", "цикл_большинства"])
            try:
                summary = process_dataset(ds, tiebreak=a.tiebreak, only=a.only, max_print=a.max_print, detail=a.detail,
                                          csv_writer=writer, csv_max_rows=a.csv_max_rows, quiet=a.quiet,
                                          workers=a.workers)
            finally:
                if fh:
                    fh.close()
            print_summary(summary, ds.m, a.only, csv_path, a.csv_max_rows)
    except ProfileError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


def run_text_profile(a) -> int:
    path = a.inputs[0]
    if not Path(path).exists():
        print(f"Ошибка: не найден файл или папка '{path}'. Для набора профилей укажите папку, созданную "
              "generate_profiles.py, или файлы part_*.npy.", file=sys.stderr)
        return 1
    try:
        result = copeland(parse_profile(Path(path).read_text(encoding="utf-8")), tiebreak=a.tiebreak)
    except (ProfileError, OSError) as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    print(format_report(result))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nРезультат сохранён в {a.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())