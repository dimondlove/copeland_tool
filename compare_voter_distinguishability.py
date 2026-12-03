#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сравнение различимых и неразличимых избирателей для процедуры Коупленда.

Поместите файл в ту же папку, где находится copeland_core.py.
Зависимость: numpy (указана в requirements.txt).

Запуск:
    python compare_voter_distinguishability.py

Результаты:
    results_distinguishability/profile_counts.csv
    results_distinguishability/experiment_results.csv
    results_distinguishability/report.txt

Скрипт исчерпывающе перебирает выбранные ниже наборы параметров.
Для каждого неупорядоченного профиля он перебирает все уникальные
перестановки избирателей и сравнивает попарные матрицы, очки Коупленда,
очки Борда и множество победителей.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from copeland_core import count_profiles, weak_orders, order_label, _tables, analyze_chunk


# Наборы для исчерпывающей проверки.
# Формат: (число альтернатив m, число избирателей n, только строгие ранжирования).
SCENARIOS = [
    (3, 3, False),
    (3, 4, False),
    (3, 5, False),
    (3, 3, True),
    (3, 4, True),
    (3, 5, True),
    (3, 6, True),
    (4, 3, False),
    (4, 3, True),
    (4, 4, True),
    (5, 3, True),
]

DEFAULT_BATCH_SIZE = 8192
DEFAULT_MAX_ORDERED = 2_000_000


def unique_permutations(values):
    """Генерирует каждую различную перестановку мультимножества ровно один раз."""
    counts = Counter(values)
    keys = sorted(counts)
    n = len(values)
    prefix = [0] * n

    def rec(pos):
        if pos == n:
            yield tuple(prefix)
            return
        for value in keys:
            if counts[value]:
                counts[value] -= 1
                prefix[pos] = value
                yield from rec(pos + 1)
                counts[value] += 1

    yield from rec(0)


def winner_mask(scores):
    """Булева маска всех альтернатив с максимальным счётом Коупленда."""
    return scores == scores.max(axis=1, keepdims=True)


def evaluate_scenario(m, n, strict, batch_size):
    orders = weak_orders(m, strict=strict)
    k = len(orders)
    B, _ = _tables(orders, m)

    unordered_total = count_profiles(k, n, ordered=False)
    ordered_total = count_profiles(k, n, ordered=True)

    counters = {
        "unordered_profiles": 0,
        "ordered_profiles_checked": 0,
        "pairwise_mismatches": 0,
        "copeland_score_mismatches": 0,
        "borda_score_mismatches": 0,
        "winner_set_mismatches": 0,
        "any_mismatches": 0,
    }

    batch = []
    batch_pairwise = []
    batch_scores = []
    batch_borda = []
    batch_winners = []

    def flush():
        nonlocal batch, batch_pairwise, batch_scores, batch_borda, batch_winners
        if not batch:
            return

        idx = np.asarray(batch, dtype=np.intp)
        result = analyze_chunk(idx, B)

        expected_pairwise = np.asarray(batch_pairwise)
        expected_scores = np.asarray(batch_scores)
        expected_borda = np.asarray(batch_borda)
        expected_winners = np.asarray(batch_winners)

        pair_bad = np.any(result["pairwise"] != expected_pairwise, axis=(1, 2))
        score_bad = np.any(result["scores"] != expected_scores, axis=1)
        borda_bad = np.any(
            ~np.isclose(result["borda"], expected_borda, rtol=0.0, atol=1e-12),
            axis=1,
        )
        winners_bad = np.any(winner_mask(result["scores"]) != expected_winners, axis=1)

        any_bad = pair_bad | score_bad | borda_bad | winners_bad

        counters["ordered_profiles_checked"] += len(idx)
        counters["pairwise_mismatches"] += int(pair_bad.sum())
        counters["copeland_score_mismatches"] += int(score_bad.sum())
        counters["borda_score_mismatches"] += int(borda_bad.sum())
        counters["winner_set_mismatches"] += int(winners_bad.sum())
        counters["any_mismatches"] += int(any_bad.sum())

        batch = []
        batch_pairwise = []
        batch_scores = []
        batch_borda = []
        batch_winners = []

    started = time.perf_counter()

    for multiset_profile in itertools.combinations_with_replacement(range(k), n):
        base = analyze_chunk(np.asarray([multiset_profile], dtype=np.intp), B)

        base_pairwise = base["pairwise"][0]
        base_scores = base["scores"][0]
        base_borda = base["borda"][0]
        base_winners = winner_mask(base["scores"])[0]

        counters["unordered_profiles"] += 1

        for ordered_profile in unique_permutations(multiset_profile):
            batch.append(ordered_profile)
            batch_pairwise.append(base_pairwise)
            batch_scores.append(base_scores)
            batch_borda.append(base_borda)
            batch_winners.append(base_winners)
            if len(batch) >= batch_size:
                flush()

    flush()
    elapsed = time.perf_counter() - started

    if counters["unordered_profiles"] != unordered_total:
        raise RuntimeError(
            f"Неверное число неупорядоченных профилей: "
            f"{counters['unordered_profiles']} вместо {unordered_total}"
        )
    if counters["ordered_profiles_checked"] != ordered_total:
        raise RuntimeError(
            f"Проверено {counters['ordered_profiles_checked']} упорядоченных профилей, "
            f"ожидалось {ordered_total}"
        )

    return {
        "m": m,
        "n": n,
        "preference_type": "strict" if strict else "weak",
        "K": k,
        "unordered_profiles_theory": unordered_total,
        "ordered_profiles_theory": ordered_total,
        **counters,
        "all_equal": counters["any_mismatches"] == 0,
        "seconds": round(elapsed, 3),
    }


def write_profile_count_table(out_dir):
    path = out_dir / "profile_counts.csv"
    fields = [
        "alternatives_m", "voters_n", "preference_type", "orders_per_voter_K",
        "distinguishable_profiles_K_pow_n",
        "indistinguishable_profiles_binomial",
        "ratio_distinguishable_to_indistinguishable",
    ]

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()

        for m in (3, 4, 5):
            for strict in (True, False):
                k = len(weak_orders(m, strict=strict))
                kind = "strict" if strict else "weak"
                for n in range(3, 21):
                    ordered = count_profiles(k, n, ordered=True)
                    unordered = count_profiles(k, n, ordered=False)
                    writer.writerow({
                        "alternatives_m": m,
                        "voters_n": n,
                        "preference_type": kind,
                        "orders_per_voter_K": k,
                        "distinguishable_profiles_K_pow_n": ordered,
                        "indistinguishable_profiles_binomial": unordered,
                        "ratio_distinguishable_to_indistinguishable":
                            f"{ordered / unordered:.8f}",
                    })
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="results_distinguishability",
                        help="папка для результатов")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="размер пакета вычислений (по умолчанию 8192)")
    parser.add_argument("--max-ordered", type=int, default=DEFAULT_MAX_ORDERED,
                        help="максимальное K^n для одного опыта; более крупные опыты пропускаются")
    args = parser.parse_args()

    if args.batch_size < 1 or args.max_ordered < 1:
        parser.error("--batch-size и --max-ordered должны быть положительными")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    counts_path = write_profile_count_table(out_dir)
    print(f"Таблица теоретического числа профилей: {counts_path}")
    print("\nИсчерпывающая проверка перестановок избирателей")
    print("m  n  тип       K       неразличимых       различимых       несовпадений   время")

    results = []
    skipped = []

    for m, n, strict in SCENARIOS:
        k = len(weak_orders(m, strict=strict))
        ordered_count = count_profiles(k, n, ordered=True)
        kind = "strict" if strict else "weak"

        if ordered_count > args.max_ordered:
            skipped.append((m, n, kind, ordered_count))
            print(f"{m:1d}  {n:2d}  {kind:6s}  {k:4d}  ПРОПУСК: "
                  f"{ordered_count:,} упорядоченных профилей (лимит {args.max_ordered:,})")
            continue

        print(f"{m:1d}  {n:2d}  {kind:6s}  {k:4d}  запуск...", flush=True)
        row = evaluate_scenario(m, n, strict, args.batch_size)
        results.append(row)

        print(
            f"{m:1d}  {n:2d}  {kind:6s}  {k:4d}  "
            f"{row['unordered_profiles_theory']:16,}  "
            f"{row['ordered_profiles_theory']:14,}  "
            f"{row['any_mismatches']:12,}  "
            f"{row['seconds']:7.2f} с"
        )

    result_path = out_dir / "experiment_results.csv"
    fields = [
        "m", "n", "preference_type", "K",
        "unordered_profiles_theory", "ordered_profiles_theory",
        "unordered_profiles", "ordered_profiles_checked",
        "pairwise_mismatches", "copeland_score_mismatches",
        "borda_score_mismatches", "winner_set_mismatches",
        "any_mismatches", "all_equal", "seconds",
    ]
    with result_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(results)

    report_path = out_dir / "report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("СРАВНЕНИЕ РАЗЛИЧИМЫХ И НЕРАЗЛИЧИМЫХ ИЗБИРАТЕЛЕЙ\n")
        f.write("=" * 62 + "\n\n")
        f.write("Формулы количества профилей:\n")
        f.write("Различимые: N_ordered = K^n\n")
        f.write("Неразличимые: N_unordered = C(K+n-1, n)\n\n")
        f.write("Критерии сравнения для каждой перестановки избирателей:\n")
        f.write("- матрица попарных сравнений;\n")
        f.write("- оценки Коупленда;\n")
        f.write("- очки Борда (дополнительная проверка инвариантности);\n")
        f.write("- множество победителей по Коупленду.\n\n")

        if results:
            f.write("Результаты исчерпывающих опытов:\n")
            for r in results:
                f.write(
                    f"\nm={r['m']}, n={r['n']}, тип={r['preference_type']}, K={r['K']}\n"
                    f"  Неразличимых профилей: {r['unordered_profiles']:,}\n"
                    f"  Различимых профилей проверено: {r['ordered_profiles_checked']:,}\n"
                    f"  Несовпадений матриц: {r['pairwise_mismatches']}\n"
                    f"  Несовпадений оценок Коупленда: {r['copeland_score_mismatches']}\n"
                    f"  Несовпадений очков Борда: {r['borda_score_mismatches']}\n"
                    f"  Несовпадений множеств победителей: {r['winner_set_mismatches']}\n"
                    f"  Всего профилей с любым несовпадением: {r['any_mismatches']}\n"
                    f"  Время: {r['seconds']:.3f} с\n"
                )

        if skipped:
            f.write("\nПропущенные опыты из-за ограничения --max-ordered:\n")
            for m, n, kind, count in skipped:
                f.write(f"  m={m}, n={n}, тип={kind}: {count:,} профилей\n")

        f.write("\nCSV с теоретическими количествами профилей: profile_counts.csv\n")
        f.write("CSV с экспериментальными результатами: experiment_results.csv\n")

    print("\nГотово.")
    print(f"Таблица количеств: {counts_path}")
    print(f"Результаты опытов: {result_path}")
    print(f"Текстовый отчёт: {report_path}")

    if skipped:
        print("\nНекоторые опыты пропущены из-за лимита. Для их запуска увеличьте --max-ordered.")


if __name__ == "__main__":
    main()
