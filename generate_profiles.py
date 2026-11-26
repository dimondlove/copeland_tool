#!/usr/bin/env python3
"""
Генератор ВСЕХ возможных профилей предпочтений в файлы (отдельный модуль).

Профиль = ранжирования всех избирателей; каждый избиратель выбирает любое ранжирование кандидатов,
в том числе со связями (a>b>c, ab>c, a>bc, abc). Результат записывается в папку:
    meta.json          описание набора (кандидаты, избиратели, список ранжирований, список файлов)
    part_0001.npy ...  файлы-шарды: строка = профиль, столбец = избиратель, значение = номер ранжирования
Далее файлы обрабатывает copeland.py.

    python generate_profiles.py --voters 4 --candidates 3 --out profiles_4v3c

По умолчанию избиратели неразличимы: профили, отличающиеся только перестановкой избирателей, считаются
одним (строка отсортирована). Для Копленда это не теряет ничего: результат зависит только от того, сколько
избирателей выбрало каждое ранжирование. Флаг --ordered строит все последовательности (избиратели различимы).

Перед запуском печатаются число профилей, размер на диске и ориентировочное время; генератор не запустится,
если не хватает места на диске.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np

from copeland_core import (MAX_ALTERNATIVES, MAX_EXPERTS, MIN_ALTERNATIVES, MIN_EXPERTS, ProfileError,
                           count_profiles, order_label, weak_orders)

META_NAME = "meta.json"
FORMAT_VERSION = 1
DEFAULT_SHARD_ROWS = 10_000_000
MAX_BLOCK_ROWS = 2_000_000          # размер блока, строящегося в памяти за один раз
CONFIRM_ROWS = 50_000_000           # выше этого (или 1 ГБ) нужно подтверждение
ASSUMED_ROWS_PER_SEC = 4_000_000    # консервативный ориентир скорости для оценки времени
MAX_ETA_DAYS = 30


# --------------------------------------------------------------------------
# Построение блоков
# --------------------------------------------------------------------------
def nondecreasing_block(r: int, K: int) -> np.ndarray:
    """Все неубывающие последовательности длины r над значениями 0..K-1 (в лексикографическом порядке)."""
    arr = np.arange(K, dtype=np.int64)[:, None]
    for _ in range(r - 1):
        last = arr[:, -1]
        lengths = K - last
        rep = np.repeat(np.arange(len(arr)), lengths)
        starts = np.cumsum(lengths) - lengths
        new_last = np.arange(int(lengths.sum())) - np.repeat(starts, lengths) + last[rep]
        arr = np.hstack([arr[rep], new_last[:, None]])
    return arr


def iter_block_specs(n: int, K: int, max_block: int):
    """Разбивает все неубывающие последовательности длины n на блоки (префикс, нижняя граница, остаток, число строк)."""
    def count(low: int, rem: int) -> int:
        return comb(K - low + rem - 1, rem)

    def rec(prefix: list[int], low: int, rem: int):
        if rem == 1 or count(low, rem) <= max_block:
            yield (tuple(prefix), low, rem, count(low, rem))
            return
        for v in range(low, K):
            yield from rec(prefix + [v], v, rem - 1)

    yield from rec([], 0, n)


def materialize(spec, K: int, dtype) -> np.ndarray:
    prefix, low, rem, cnt = spec
    base = nondecreasing_block(rem, K - low) + low
    out = np.empty((cnt, len(prefix) + rem), dtype=dtype)
    if prefix:
        out[:, :len(prefix)] = prefix
    out[:, len(prefix):] = base
    return out


def iter_block_specs_ordered(n: int, K: int, max_block: int):
    def rec(prefix: list[int], rem: int):
        if rem == 1 or K ** rem <= max_block:
            yield (tuple(prefix), rem, K ** rem)
            return
        for v in range(K):
            yield from rec(prefix + [v], rem - 1)

    yield from rec([], n)


def materialize_ordered(spec, K: int, dtype) -> np.ndarray:
    prefix, rem, cnt = spec
    grid = np.indices((K,) * rem).reshape(rem, -1).T
    out = np.empty((cnt, len(prefix) + rem), dtype=dtype)
    if prefix:
        out[:, :len(prefix)] = prefix
    out[:, len(prefix):] = grid
    return out


# --------------------------------------------------------------------------
# Оценка и проверки
# --------------------------------------------------------------------------
def human_bytes(x: float) -> str:
    if x >= 1e15:
        return f"около 10^{len(str(int(x))) - 1} байт (больше любого диска)"
    for unit, d in (("ТБ", 1e12), ("ГБ", 1e9), ("МБ", 1e6), ("КБ", 1e3)):
        if x >= d:
            return f"{x / d:,.1f} {unit}".replace(",", " ")
    return f"{x:.0f} Б"


def human_time(sec: float) -> str:
    if sec >= 1000 * 365 * 86400:
        return f"около 10^{len(str(int(sec / (365 * 86400)))) - 1} лет"
    if sec < 90:
        return f"{sec:.0f} с"
    if sec < 5400:
        return f"{sec / 60:.0f} мин"
    if sec < 172800:
        return f"{sec / 3600:.1f} ч"
    return f"{sec / 86400:.1f} сут"


def estimate(candidates: int, voters: int, strict: bool, ordered: bool, shard_rows: int = DEFAULT_SHARD_ROWS) -> dict:
    K = len(weak_orders(candidates, strict))
    rows = count_profiles(K, voters, ordered)
    itemsize = 1 if K <= 256 else 2
    size = rows * voters * itemsize
    return {"orders": K, "rows": rows, "itemsize": itemsize, "bytes": size,
            "shards": -(-rows // shard_rows), "seconds": rows / ASSUMED_ROWS_PER_SEC}


def check_limits(candidates: int, voters: int) -> None:
    if not MIN_ALTERNATIVES <= candidates <= MAX_ALTERNATIVES:
        raise ProfileError(f"Число кандидатов должно быть от {MIN_ALTERNATIVES} до {MAX_ALTERNATIVES}.")
    if not MIN_EXPERTS <= voters <= MAX_EXPERTS:
        raise ProfileError(f"Число избирателей должно быть от {MIN_EXPERTS} до {MAX_EXPERTS}.")


def files_word(n: int) -> str:
    """1 файл, 2-4 файла, 5+ файлов."""
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} файл"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} файла"
    return f"{n} файлов"


def fmt_rows(x: int) -> str:
    return f"{x:,}".replace(",", " ") if x < 10 ** 15 else f"около 10^{len(str(x)) - 1}"


# --------------------------------------------------------------------------
# Генерация
# --------------------------------------------------------------------------
def generate(candidates: int, voters: int, out_dir, *, strict: bool = False, ordered: bool = False,
             shard_rows: int = DEFAULT_SHARD_ROWS, max_block: int = MAX_BLOCK_ROWS, yes: bool = False,
             dry_run: bool = False, overwrite: bool = False, quiet: bool = False, log=None) -> dict:
    log = log or sys.stdout
    check_limits(candidates, voters)
    est = estimate(candidates, voters, strict, ordered, shard_rows)
    out_dir = Path(out_dir)
    kind = "последовательности (избиратели различимы)" if ordered else "сочетания (избиратели неразличимы)"
    print(f"Кандидатов: {candidates}, избирателей: {voters}. Ранжирований одного избирателя: {est['orders']}"
          f"{' (только строгие)' if strict else ' (со связями)'}.", file=log)
    print(f"Профилей, {kind}: {fmt_rows(est['rows'])}", file=log)
    files = f" (около {files_word(est['shards'])})" if est["shards"] < 10 ** 6 else ""
    print(f"Размер на диске: {human_bytes(est['bytes'])}{files}, ориентировочное время: {human_time(est['seconds'])}", file=log)
    if dry_run:
        return est

    if est["seconds"] > MAX_ETA_DAYS * 86400:
        raise ProfileError(
            f"Полный перебор нереален: {fmt_rows(est['rows'])} профилей, размер {human_bytes(est['bytes'])}, "
            f"время: {human_time(est['seconds'])}. Уменьшите число избирателей или кандидатов, "
            "добавьте --strict (только строгие ранжирования) или см. README: таблица реальных границ.")
    out_dir.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if est["bytes"] * 1.05 > free:
        raise ProfileError(f"Недостаточно места на диске: нужно {human_bytes(est['bytes'])}, свободно {human_bytes(free)}. "
                           "Уменьшите параметры, добавьте --strict или выберите другой диск (--out).")
    if (out_dir / META_NAME).exists() and not overwrite:
        raise ProfileError(f"В {out_dir} уже есть набор профилей. Укажите другую папку или добавьте --overwrite.")
    if (est["rows"] > CONFIRM_ROWS or est["bytes"] > 1e9) and not yes:
        if not sys.stdin.isatty():
            raise ProfileError("Набор большой: для запуска без подтверждения добавьте --yes.")
        if input("Продолжить? [y/N]: ").strip().lower() not in ("y", "yes", "д", "да"):
            raise ProfileError("Отменено пользователем.")
    for old in out_dir.glob("part_*.npy"):
        old.unlink()

    orders = weak_orders(candidates, strict)
    K = len(orders)
    dtype = np.uint8 if K <= 256 else np.uint16
    specs = (iter_block_specs_ordered(voters, K, max_block) if ordered else iter_block_specs(voters, K, max_block))
    shards: list[dict] = []
    buffer: list[np.ndarray] = []
    buffered = 0
    written = 0
    t0 = time.time()
    last_print = 0.0

    def flush():
        nonlocal buffer, buffered, written
        if not buffered:
            return
        arr = np.concatenate(buffer) if len(buffer) > 1 else buffer[0]
        name = f"part_{len(shards) + 1:04d}.npy"
        np.save(out_dir / name, arr)
        shards.append({"file": name, "rows": int(len(arr))})
        written += len(arr)
        buffer, buffered = [], 0

    for spec in specs:
        block = materialize_ordered(spec, K, dtype) if ordered else materialize(spec, K, dtype)
        buffer.append(block)
        buffered += len(block)
        if buffered >= shard_rows:
            flush()
        now = time.time()
        if not quiet and now - last_print > 2.0:
            last_print = now
            done = written + buffered
            eta = (now - t0) * (est["rows"] - done) / max(done, 1)
            print(f"\r  готово {100 * done / est['rows']:5.1f}% ({fmt_rows(done)} из {fmt_rows(est['rows'])}), "
                  f"осталось около {human_time(eta)}      ", end="", file=sys.stderr, flush=True)
    flush()
    if not quiet:
        print(file=sys.stderr)
    if written != est["rows"]:
        raise RuntimeError(f"Внутренняя ошибка: записано {written} строк вместо {est['rows']}.")

    meta = {"format": FORMAT_VERSION, "candidates": candidates, "voters": voters, "strict": strict,
            "ordered": ordered, "n_orders": K, "dtype": np.dtype(dtype).name,
            "orders": [[list(block) for block in o] for o in orders],
            "labels": [order_label(o) for o in orders], "total_rows": written, "shards": shards,
            "created": datetime.now().isoformat(timespec="seconds"),
            "note": "строка = профиль; значение = номер ранжирования из списка orders; "
                    + ("избиратели различимы" if ordered else "строки отсортированы: избиратели неразличимы")}
    (out_dir / META_NAME).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"Готово: {fmt_rows(written)} профилей, {files_word(len(shards))}, {human_bytes(est['bytes'])}, "
          f"{human_time(time.time() - t0)}. Папка: {out_dir}", file=log)
    return meta


def ask_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        raw = input(f"{prompt} ({lo}-{hi}): ").strip()
        if raw.isdigit() and lo <= int(raw) <= hi:
            return int(raw)
        print(f"  Введите целое число от {lo} до {hi}.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--voters", type=int, help=f"число избирателей ({MIN_EXPERTS}-{MAX_EXPERTS})")
    ap.add_argument("-m", "--candidates", type=int, help=f"число кандидатов ({MIN_ALTERNATIVES}-{MAX_ALTERNATIVES})")
    ap.add_argument("-o", "--out", help="папка для результата (по умолчанию profiles_<m>c_<n>v[_strict][_ordered])")
    ap.add_argument("--strict", action="store_true", help="только строгие ранжирования (без связей)")
    ap.add_argument("--ordered", action="store_true", help="избиратели различимы (все последовательности)")
    ap.add_argument("--shard-rows", type=int, default=DEFAULT_SHARD_ROWS, help="строк в одном файле (по умолчанию 10 млн)")
    ap.add_argument("--yes", action="store_true", help="не спрашивать подтверждение для больших наборов")
    ap.add_argument("--dry-run", action="store_true", help="только показать число профилей, размер и время")
    ap.add_argument("--overwrite", action="store_true", help="перезаписать существующий набор в папке")
    ap.add_argument("--quiet", action="store_true", help="без индикатора прогресса")
    a = ap.parse_args(argv)

    m, n = a.candidates, a.voters
    if (m is None or n is None) and sys.stdin.isatty():
        m = m or ask_int("Число кандидатов", MIN_ALTERNATIVES, MAX_ALTERNATIVES)
        n = n or ask_int("Число избирателей", MIN_EXPERTS, MAX_EXPERTS)
    if m is None or n is None:
        ap.error("укажите --voters и --candidates")
    out = a.out or f"profiles_{m}c_{n}v{'_strict' if a.strict else ''}{'_ordered' if a.ordered else ''}"
    try:
        generate(m, n, out, strict=a.strict, ordered=a.ordered, shard_rows=a.shard_rows, yes=a.yes,
                 dry_run=a.dry_run, overwrite=a.overwrite, quiet=a.quiet)
    except ProfileError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())