"""
Ядро инструмента анализа коллективного выбора по Копленду (общий код для генератора и обработки).

* Один профиль: чтение, проверка, эталонный расчёт (copeland), отчёт.
* Все ранжирования одного избирателя (weak_orders), таблицы и пакетный векторный расчёт (analyze_chunk).

Соглашения:
  * Связь в ранжировании избирателя (ab>c: a и b равнозначны) = отсутствие предпочтения между ними:
    в этой паре избиратель не голосует ни за кого.
  * Копленд: в дуэли побеждает тот, кого строго предпочитает больше избирателей; при равенстве ничья.
    Очки Копленда = победы - поражения. Борда со связями: строго худшая даёт 1 очко, равная 0,5 очка.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from itertools import combinations, permutations
from math import comb

import numpy as np

MIN_ALTERNATIVES, MAX_ALTERNATIVES = 3, 5
MIN_EXPERTS, MAX_EXPERTS = 3, 20
LETTERS = "abcde"

Row = tuple[int, list[list[str]]]    # (число избирателей, уровни: список блоков равнозначных альтернатив)


class ProfileError(ValueError):
    """Ошибка во входных данных (формат или ограничения)."""


# --------------------------------------------------------------------------
# 1. Один профиль: чтение, проверка, вычисление (эталонная реализация)
# --------------------------------------------------------------------------
def parse_profile(text: str) -> list[Row]:
    """
    Одна строка = ранжирование одного избирателя от лучшей альтернативы к худшей.
    '>' или ',' - строгое предпочтение, '=' - равнозначные альтернативы (связь): a>b=c>d.
    Необязательный префикс 'N:' означает, что такое ранжирование дали N избирателей.
    Пустые строки и строки, начинающиеся с '#', игнорируются.
    """
    rows: list[Row] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        count = 1
        m = re.match(r"^(\d+)\s*:\s*(.+)$", line)
        if m:
            count, line = int(m.group(1)), m.group(2)
            if count < 1:
                raise ProfileError(f"Строка {lineno}: число избирателей должно быть >= 1.")
        levels = [[a.strip() for a in lvl.split("=") if a.strip()] for lvl in re.split(r"[>,]", line)]
        levels = [lvl for lvl in levels if lvl]
        if not levels:
            raise ProfileError(f"Строка {lineno}: не найдено ни одной альтернативы.")
        rows.append((count, levels))
    return rows


def validate_profile(rows: list[Row]) -> tuple[list[str], int]:
    """Проверяет профиль. Возвращает (список альтернатив, число избирателей)."""
    if not rows:
        raise ProfileError("Профиль пуст: нет ни одного ранжирования.")
    alternatives = [a for lvl in rows[0][1] for a in lvl]
    alt_set = set(alternatives)
    if len(alternatives) != len(alt_set):
        raise ProfileError("В первом ранжировании есть повторяющиеся альтернативы.")
    if not MIN_ALTERNATIVES <= len(alternatives) <= MAX_ALTERNATIVES:
        raise ProfileError(f"Число альтернатив должно быть от {MIN_ALTERNATIVES} до {MAX_ALTERNATIVES}, "
                           f"получено {len(alternatives)}.")
    for i, (_, levels) in enumerate(rows, start=1):
        flat = [a for lvl in levels for a in lvl]
        if len(flat) != len(set(flat)):
            raise ProfileError(f"Ранжирование №{i}: альтернативы повторяются.")
        if set(flat) != alt_set:
            missing, extra = alt_set - set(flat), set(flat) - alt_set
            detail = []
            if missing:
                detail.append(f"отсутствуют: {', '.join(sorted(missing))}")
            if extra:
                detail.append(f"лишние: {', '.join(sorted(extra))}")
            raise ProfileError(f"Ранжирование №{i}: набор альтернатив не совпадает с первым ({'; '.join(detail)}). "
                               "Каждый избиратель должен упорядочить все альтернативы.")
    n_experts = sum(count for count, _ in rows)
    if not MIN_EXPERTS <= n_experts <= MAX_EXPERTS:
        raise ProfileError(f"Число избирателей должно быть от {MIN_EXPERTS} до {MAX_EXPERTS}, получено {n_experts}.")
    return alternatives, n_experts


@dataclass
class CopelandResult:
    alternatives: list[str]
    n_experts: int
    pairwise: dict[str, dict[str, int]]  # pairwise[a][b] = число избирателей, строго предпочитающих a над b
    wins: dict[str, int]
    ties: dict[str, int]
    losses: dict[str, int]
    scores: dict[str, int]               # очки Копленда = победы - поражения
    borda: dict[str, float]              # очки Борда (со связями; для справки и разрешения ничьих)
    ranking: list[list[str]]             # группы равных альтернатив от лучшей к худшей
    winners: list[str]
    condorcet_winner: str | None
    condorcet_loser: str | None
    tiebreak: str | None

    def to_dict(self) -> dict:
        return {"alternatives": self.alternatives, "n_experts": self.n_experts, "pairwise": self.pairwise,
                "wins": self.wins, "ties": self.ties, "losses": self.losses, "copeland_scores": self.scores,
                "borda_scores": self.borda, "ranking": self.ranking, "winners": self.winners,
                "condorcet_winner": self.condorcet_winner, "condorcet_loser": self.condorcet_loser,
                "tiebreak": self.tiebreak}


def copeland(rows: list[Row], tiebreak: str | None = None, check_limits: bool = True) -> CopelandResult:
    """Результат по Копленду для одного профиля (tiebreak: None или 'borda')."""
    if tiebreak not in (None, "borda"):
        raise ValueError("tiebreak должен быть None или 'borda'.")
    if check_limits:
        alternatives, n_experts = validate_profile(rows)
    else:
        alternatives = [a for lvl in rows[0][1] for a in lvl]
        n_experts = sum(c for c, _ in rows)
    m = len(alternatives)

    pairwise = {a: {b: 0 for b in alternatives if b != a} for a in alternatives}
    borda = {a: 0.0 for a in alternatives}
    for count, levels in rows:
        lv = {alt: i for i, block in enumerate(levels) for alt in block}
        for a in alternatives:
            below = sum(1 for b in alternatives if b != a and lv[b] > lv[a])
            tied = sum(1 for b in alternatives if b != a and lv[b] == lv[a])
            borda[a] += count * (below + 0.5 * tied)
        for a, b in combinations(alternatives, 2):
            if lv[a] < lv[b]:
                pairwise[a][b] += count
            elif lv[b] < lv[a]:
                pairwise[b][a] += count

    wins = {a: 0 for a in alternatives}
    ties = {a: 0 for a in alternatives}
    losses = {a: 0 for a in alternatives}
    for a, b in combinations(alternatives, 2):
        if pairwise[a][b] > pairwise[b][a]:
            wins[a] += 1
            losses[b] += 1
        elif pairwise[a][b] < pairwise[b][a]:
            wins[b] += 1
            losses[a] += 1
        else:
            ties[a] += 1
            ties[b] += 1
    scores = {a: wins[a] - losses[a] for a in alternatives}

    def key(a: str):
        return (scores[a], borda[a]) if tiebreak == "borda" else (scores[a],)

    ranking: list[list[str]] = []
    for alt in sorted(alternatives, key=key, reverse=True):
        if ranking and key(ranking[-1][0]) == key(alt):
            ranking[-1].append(alt)
        else:
            ranking.append([alt])
    return CopelandResult(
        alternatives=alternatives, n_experts=n_experts, pairwise=pairwise, wins=wins, ties=ties, losses=losses,
        scores=scores, borda=borda, ranking=ranking, winners=ranking[0],
        condorcet_winner=next((a for a in alternatives if wins[a] == m - 1), None),
        condorcet_loser=next((a for a in alternatives if losses[a] == m - 1), None), tiebreak=tiebreak)


def format_report(res: CopelandResult) -> str:
    alts = res.alternatives
    w = max(len(a) for a in alts) + 2
    nw = max(w, 16)
    out: list[str] = [f"Избирателей: {res.n_experts}, альтернатив: {len(alts)}", "",
                      "Матрица попарных сравнений (строка предпочтена столбцу, число избирателей):",
                      "".ljust(w) + "".join(b.ljust(w) for b in alts)]
    for a in alts:
        cells = ["-" if a == b else str(res.pairwise[a][b]) for b in alts]
        out.append(a.ljust(w) + "".join(c.ljust(w) for c in cells))
    out += ["", "Попарные дуэли:"]
    for a, b in combinations(alts, 2):
        x, y = res.pairwise[a][b], res.pairwise[b][a]
        out.append(f"  {a} vs {b}: {x}:{y} -> {a if x > y else b if y > x else 'ничья'}")
    out += ["", "Очки Копленда:".ljust(nw) + "".join(h.ljust(10) for h in ["Победы", "Ничьи", "Поражения", "Очки", "Борда"])]
    for group in res.ranking:
        for a in group:
            vals = [res.wins[a], res.ties[a], res.losses[a], res.scores[a], f"{res.borda[a]:g}"]
            out.append(a.ljust(nw) + "".join(str(v).ljust(10) for v in vals))
    out += ["", "Итоговое ранжирование (лучшая альтернатива первая):"]
    for place, group in enumerate(res.ranking, start=1):
        out.append(f"  {place}. " + " ~ ".join(group) + ("  (равны)" if len(group) > 1 else ""))
    out.append("")
    if len(res.winners) == 1:
        out.append(f"Победитель по Копленду: {res.winners[0]}")
    else:
        out.append("Победители по Копленду (ничья): " + ", ".join(res.winners))
        if res.tiebreak is None:
            out.append("  Подсказка: запустите с --tiebreak borda, чтобы разрешить ничью по Борда.")
    out.append("Победитель Кондорсе: " + (res.condorcet_winner or "нет (возможен цикл предпочтений)"))
    out.append("Проигравший Кондорсе: " + (res.condorcet_loser or "нет"))
    return "\n".join(out)


# --------------------------------------------------------------------------
# 2. Все ранжирования одного избирателя и пакетный расчёт
# --------------------------------------------------------------------------
def weak_orders(m: int, strict: bool = False) -> list[tuple[tuple[int, ...], ...]]:
    """Все ранжирования m кандидатов: упорядоченные разбиения на блоки равнозначных (13 / 75 / 541 при m = 3 / 4 / 5);
    при strict=True только строгие порядки (m! штук)."""
    if strict:
        return [tuple((i,) for i in p) for p in permutations(range(m))]

    def rec(items: list[int]):
        if not items:
            yield ()
            return
        n = len(items)
        for mask in range(1, 1 << n):
            block = tuple(items[i] for i in range(n) if mask >> i & 1)
            rest = [items[i] for i in range(n) if not mask >> i & 1]
            for tail in rec(rest):
                yield (block,) + tail

    return list(rec(list(range(m))))


def order_label(order: tuple[tuple[int, ...], ...]) -> str:
    """Запись ранжирования: a>b>c, ab>c (a и b равнозначны), abc (все равнозначны)."""
    return ">".join("".join(LETTERS[i] for i in block) for block in order)


def count_profiles(n_orders: int, voters: int, ordered: bool) -> int:
    """Число профилей: последовательности (избиратели различимы) или сочетания (неразличимы)."""
    return n_orders ** voters if ordered else comb(n_orders + voters - 1, voters)


def _tables(orders, m: int):
    """B[k, a, b] = 1, если в k-м ранжировании a строго предпочтено b; pts[k, a] = очки Борда со связями."""
    K = len(orders)
    B = np.zeros((K, m, m), dtype=np.int16)
    pts = np.zeros((K, m))
    for k, order in enumerate(orders):
        level = {a: i for i, block in enumerate(order) for a in block}
        for a in range(m):
            for b in range(m):
                if a != b and level[a] < level[b]:
                    B[k, a, b] = 1
            pts[k, a] = sum(1 for b in range(m) if b != a and level[b] > level[a]) \
                + 0.5 * sum(1 for b in range(m) if b != a and level[b] == level[a])
    return B, pts


_PATTERN_CACHE: dict[int, dict] = {}


def pattern_table(m: int) -> dict:
    """
    Таблица всех 3^C(m,2) «паттернов» попарных сравнений: для каждой пары a<b исход 0 (побеждает b),
    1 (ничья) или 2 (побеждает a). Результат Копленда (очки, победитель Кондорсе, цикл) целиком определяется
    паттерном, поэтому считается один раз на всю таблицу (27 / 729 / 59 049 записей при m = 3 / 4 / 5).
    """
    if m in _PATTERN_CACHE:
        return _PATTERN_CACHE[m]
    pairs = list(combinations(range(m), 2))
    C = len(pairs)
    T = 3 ** C
    digits = np.empty((T, C), dtype=np.int8)
    tmp = np.arange(T)
    for e in range(C):
        digits[:, e] = tmp % 3
        tmp //= 3
    W = np.zeros((T, m, m), dtype=bool)                       # W[t, a, b]: в паттерне t большинство предпочитает a над b
    for e, (a, b) in enumerate(pairs):
        W[:, a, b] = digits[:, e] == 2
        W[:, b, a] = digits[:, e] == 0
    wins, losses = W.sum(axis=2, dtype=np.int8), W.sum(axis=1, dtype=np.int8)
    R = W.copy()
    for k in range(m):
        R |= R[:, :, k][:, :, None] & R[:, k, :][:, None, :]
    full_w, full_l = wins == m - 1, losses == m - 1
    table = {
        "pairs_a": np.array([a for a, _ in pairs]), "pairs_b": np.array([b for _, b in pairs]),
        "pow3": 3 ** np.arange(C, dtype=np.int32), "size": T,
        "scores": (wins - losses).astype(np.int8), "wins": wins, "losses": losses,
        "cycle": R[:, np.arange(m), np.arange(m)].any(axis=1),
        "cw": np.where(full_w.any(axis=1), full_w.argmax(axis=1), -1).astype(np.int8),
        "cl": np.where(full_l.any(axis=1), full_l.argmax(axis=1), -1).astype(np.int8),
    }
    _PATTERN_CACHE[m] = table
    return table


_SWAR_CACHE: dict = {}
SWAR_MAX_M = 4                 # для 5 кандидатов упаковка не даёт выигрыша
SWAR_MAX_ENTRIES = 100_000     # предельный размер таблицы сочетаний ранжирований


def _swar_tables(B: np.ndarray) -> dict:
    """
    Упакованные счётчики: значения P[a,b] (a != b) для каждого ранжирования лежат в 8-битных ячейках
    64-битных слов, поэтому складываются обычным сложением без переноса (значение <= 20 < 256).
    Таблицы сочетаний по g избирателей позволяют добавлять сразу g избирателей одним обращением.
    """
    key = (B.shape, hash(B.tobytes()))
    if key in _SWAR_CACHE:
        return _SWAR_CACHE[key]
    K, m, _ = B.shape
    a_idx = np.array([a for a in range(m) for b in range(m) if a != b])
    b_idx = np.array([b for a in range(m) for b in range(m) if a != b])
    L = len(a_idx)
    words = -(-L // 8)
    base = np.zeros((K, words * 8), dtype=np.uint8)
    base[:, :L] = B[:, a_idx, b_idx]
    t1 = np.ascontiguousarray(base).view(np.uint64).reshape(K, words)
    tables, g = {1: t1}, 1
    while g < 4 and K ** (g + 1) <= SWAR_MAX_ENTRIES:
        tables[g + 1] = (tables[g][:, None, :] + t1[None, :, :]).reshape(K ** (g + 1), words)
        g += 1
    _SWAR_CACHE[key] = {"tables": tables, "g": g, "words": words, "L": L, "a": a_idx, "b": b_idx, "K": K}
    return _SWAR_CACHE[key]


def accumulate_pairwise_swar(idx: np.ndarray, B: np.ndarray) -> np.ndarray:
    c, n = idx.shape
    m = B.shape[1]
    sw = _swar_tables(B)
    K, g, words = sw["K"], sw["g"], sw["words"]
    acc = np.zeros((c, words), dtype=np.uint64)
    j = 0
    while j < n:
        take = min(g, n - j)
        code = idx[:, j]
        for t in range(1, take):
            code = code * K + idx[:, j + t]
        acc += np.take(sw["tables"][take], code, axis=0)
        j += take
    lanes = acc.view(np.uint8).reshape(c, words * 8)[:, :sw["L"]]
    P = np.zeros((c, m, m), dtype=np.int8)
    P[:, sw["a"], sw["b"]] = lanes
    return P


def accumulate_pairwise_plain(idx: np.ndarray, B: np.ndarray) -> np.ndarray:
    c, n = idx.shape
    K, m, _ = B.shape
    Bf = B.reshape(K, m * m).astype(np.int8)
    Pf = Bf[idx[:, 0]].copy()
    for j in range(1, n):
        Pf += Bf[idx[:, j]]
    return Pf.reshape(c, m, m)


def analyze_chunk(idx: np.ndarray, B: np.ndarray, pts: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """
    Копленд для пакета профилей. idx: (пакет, избиратели) - номера ранжирований (целые, intp).
    1) P[a,b] (число избирателей, строго предпочитающих a над b) накапливается в 8-битных ячейках
       (избирателей <= 20, значения <= 20): упакованными счётчиками при m <= 4, обычным способом при m = 5;
    2) код паттерна по знакам P[a,b]-P[b,a] даёт по таблице очки, победителя Кондорсе и цикл;
    3) очки Борда со связями: 2*Борда(a) = (m-1)*n + сумма_b (P[a,b] - P[b,a]).
    Параметр pts оставлен для совместимости и не используется.
    """
    c, n = idx.shape
    K, m, _ = B.shape
    t = pattern_table(m)
    P = accumulate_pairwise_swar(idx, B) if m <= SWAR_MAX_M else accumulate_pairwise_plain(idx, B)
    pa, pb = t["pairs_a"], t["pairs_b"]
    d = P[:, pa, pb] - P[:, pb, pa]                          # (c, C): исход каждой пары a<b
    code = (np.sign(d).astype(np.int32) + 1) @ t["pow3"]
    borda2 = (m - 1) * n + (P - P.transpose(0, 2, 1)).sum(axis=2, dtype=np.int16)
    return {"scores": t["scores"][code].astype(np.int64), "borda": borda2 / 2.0, "cw": t["cw"][code].astype(np.int64),
            "cl": t["cl"][code].astype(np.int64), "cycle": t["cycle"][code], "wins": t["wins"][code],
            "losses": t["losses"][code], "pairwise": P, "code": code}


def profile_label(row_idx, labels: list[str], ordered: bool) -> str:
    if ordered:
        return " | ".join(labels[k] for k in row_idx)
    counts: dict[int, int] = {}
    for k in row_idx:
        counts[int(k)] = counts.get(int(k), 0) + 1
    return " | ".join(f"{c}*({labels[k]})" if c > 1 else labels[k] for k, c in sorted(counts.items()))


def profile_rows(row_idx, orders, ordered: bool) -> list[Row]:
    """Профиль в виде строк для эталонной функции copeland()."""
    counts: dict[int, int] = {}
    for k in row_idx:
        counts[int(k)] = counts.get(int(k), 0) + 1
    names = lambda order: [[LETTERS[i] for i in block] for block in order]  # noqa: E731
    return [(c, names(orders[k])) for k, c in sorted(counts.items())]


def group_ranking(scores: np.ndarray, borda: np.ndarray | None) -> str:
    m = len(scores)
    key = (lambda a: (scores[a], borda[a])) if borda is not None else (lambda a: (scores[a],))
    groups: list[list[int]] = []
    for a in sorted(range(m), key=key, reverse=True):
        if groups and key(groups[-1][0]) == key(a):
            groups[-1].append(a)
        else:
            groups.append([a])
    return " > ".join("~".join(LETTERS[a] for a in g) for g in groups)