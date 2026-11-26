"""Тесты: python -m unittest -v   (из папки с copeland.py)"""
import contextlib
import csv
import io
import itertools
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import copeland as cp
import copeland_core as c
import generate_profiles as gp


def run(text, **kw):
    return c.copeland(c.parse_profile(text), **kw)


class Workdir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make(self, m, n, name=None, **kw):
        out = os.path.join(self.tmp, name or f"p_{m}_{n}_{len(os.listdir(self.tmp))}")
        gp.generate(m, n, out, yes=True, quiet=True, log=io.StringIO(), **kw)
        return out

    def summary(self, path, **kw):
        ds = cp.resolve_inputs([path] if isinstance(path, str) else path)[0]
        opts = dict(tiebreak=None, only=None, max_print=0, detail=False, quiet=True, out=io.StringIO())
        opts.update(kw)
        return cp.process_dataset(ds, **opts)


class OneProfileTests(unittest.TestCase):
    def test_condorcet_winner(self):
        res = run("4: A > B > C > D\n3: B > C > D > A\n2: C > B > A > D")
        self.assertEqual(res.winners, ["B"])
        self.assertEqual((res.condorcet_winner, res.condorcet_loser), ("B", "D"))
        self.assertEqual(res.scores, {"A": -1, "B": 3, "C": 1, "D": -3})

    def test_cycle_and_ties(self):
        res = run("A>B>C\nB>C>A\nC>A>B")
        self.assertEqual(sorted(res.winners), ["A", "B", "C"])
        self.assertIsNone(res.condorcet_winner)
        res = run("2: a=b>c\nb>a>c")
        self.assertEqual((res.pairwise["a"]["b"], res.pairwise["b"]["a"]), (0, 1))
        self.assertEqual(res.winners, ["b"])
        self.assertEqual(res.borda["a"], 2 * 1.5 + 1)

    def test_tiebreak_borda(self):
        text = "4: A>B>C\n3: B>C>A\n3: C>A>B"
        self.assertEqual(run(text, tiebreak="borda").ranking, [["A"], ["B"], ["C"]])

    def test_limits_and_consistency(self):
        for bad in ("A>B\nB>A\nA>B", "A>B>C>D>E>F\n" * 3, "A>B>C\nA>B>C", "21: A>B>C",
                    "A>B>C\nA>B>D\nA>B>C", "A>B>B\nA>B>C\nA>B>C"):
            with self.assertRaises(c.ProfileError):
                run(bad)
        self.assertEqual(run("20: A>B>C").winners, ["A"])


class OrdersTests(unittest.TestCase):
    def test_counts_and_labels(self):
        self.assertEqual([len(c.weak_orders(m)) for m in (3, 4, 5)], [13, 75, 541])
        self.assertEqual([len(c.weak_orders(m, strict=True)) for m in (3, 4, 5)], [6, 24, 120])
        labels = {c.order_label(o) for o in c.weak_orders(3)}
        self.assertEqual(len(labels), 13)
        for expected in ("a>b>c", "ab>c", "a>bc", "abc", "c>ab", "ac>b"):
            self.assertIn(expected, labels)
        for m in (3, 4):
            orders = c.weak_orders(m)
            self.assertEqual(len(set(orders)), len(orders))

    def test_profile_counts(self):
        self.assertEqual(c.count_profiles(13, 4, False), 1820)
        self.assertEqual(c.count_profiles(13, 4, True), 28561)
        self.assertEqual(c.count_profiles(6, 3, False), 56)

    def test_pattern_table_sizes(self):
        self.assertEqual([c.pattern_table(m)["size"] for m in (3, 4, 5)], [27, 729, 59049])


class AccumulationTests(unittest.TestCase):
    def test_packed_equals_plain(self):
        rng = np.random.default_rng(0)
        for m in (3, 4):
            orders = c.weak_orders(m)
            B, _ = c._tables(orders, m)
            for n in (3, 4, 5, 7, 11, 20):
                idx = np.sort(rng.integers(0, len(orders), size=(2000, n)), axis=1).astype(np.intp)
                np.testing.assert_array_equal(c.accumulate_pairwise_swar(idx, B), c.accumulate_pairwise_plain(idx, B))

    def test_no_lane_overflow_at_maximum_voters(self):
        for m in (3, 4):
            orders = c.weak_orders(m, strict=True)
            B, _ = c._tables(orders, m)
            idx = np.zeros((len(orders), 20), dtype=np.intp) + np.arange(len(orders))[:, None]     # все 20 избирателей одинаковы
            P = c.accumulate_pairwise_swar(idx, B)
            np.testing.assert_array_equal(P, c.accumulate_pairwise_plain(idx, B))
            self.assertEqual(int(P.max()), 20)


class GeneratorBlockTests(unittest.TestCase):
    def test_blocks_equal_itertools(self):
        for K, n, mb in [(5, 3, 7), (13, 4, 20), (6, 5, 50), (13, 3, 10 ** 6)]:
            ref = {tuple(t) for t in itertools.combinations_with_replacement(range(K), n)}
            rows = np.vstack([gp.materialize(sp, K, np.uint8) for sp in gp.iter_block_specs(n, K, mb)])
            as_set = {tuple(r) for r in rows.tolist()}
            self.assertEqual(len(rows), len(ref))
            self.assertEqual(as_set, ref)
            self.assertEqual(sum(sp[3] for sp in gp.iter_block_specs(n, K, mb)), len(ref))

    def test_ordered_blocks_equal_product(self):
        K, n = 6, 3
        ref = {tuple(t) for t in itertools.product(range(K), repeat=n)}
        rows = np.vstack([gp.materialize_ordered(sp, K, np.uint8) for sp in gp.iter_block_specs_ordered(n, K, 20)])
        self.assertEqual(len(rows), len(ref))
        self.assertEqual({tuple(r) for r in rows.tolist()}, ref)


class GeneratorTests(Workdir):
    def test_files_meta_and_counts(self):
        out = self.make(3, 4, shard_rows=500, max_block=100)
        meta = json.loads(Path(out, "meta.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["candidates"], meta["voters"], meta["total_rows"]), (3, 4, 1820))
        self.assertEqual(sum(s["rows"] for s in meta["shards"]), 1820)
        self.assertGreater(len(meta["shards"]), 2)
        self.assertEqual(len(meta["orders"]), 13)
        rows = np.vstack([np.load(Path(out, s["file"])) for s in meta["shards"]])
        self.assertEqual(rows.shape, (1820, 4))
        self.assertTrue((np.diff(rows.astype(int), axis=1) >= 0).all())       # строки неубывающие
        self.assertEqual(len({tuple(r) for r in rows.tolist()}), 1820)

    def test_strict_and_ordered_sizes(self):
        self.assertEqual(json.loads(Path(self.make(3, 4, strict=True), "meta.json").read_text())["total_rows"], 126)
        self.assertEqual(json.loads(Path(self.make(3, 3, ordered=True), "meta.json").read_text())["total_rows"], 13 ** 3)

    def test_dry_run_writes_nothing(self):
        out = os.path.join(self.tmp, "dry")
        est = gp.generate(4, 5, out, dry_run=True, log=io.StringIO())
        self.assertEqual(est["rows"], 22537515)
        self.assertFalse(os.path.exists(out))

    def test_input_limits(self):
        for m, n in [(2, 4), (6, 4), (4, 2), (4, 21)]:
            with self.assertRaises(c.ProfileError):
                gp.generate(m, n, os.path.join(self.tmp, "x"), yes=True, quiet=True, log=io.StringIO())

    def test_impossible_sizes_are_refused_without_writing(self):
        for m, n in [(5, 20), (4, 20), (5, 10)]:
            out = os.path.join(self.tmp, f"big_{m}_{n}")
            with self.assertRaises(c.ProfileError) as cm:
                gp.generate(m, n, out, yes=True, quiet=True, log=io.StringIO())
            self.assertIn("нереален", str(cm.exception))
            self.assertNotIn("0000000", str(cm.exception))             # без абсурдно длинных чисел
            self.assertFalse(os.path.exists(out))

    def test_not_enough_disk(self):
        fake = shutil.disk_usage(self.tmp)._replace(free=10)
        with mock.patch("generate_profiles.shutil.disk_usage", return_value=fake):
            with self.assertRaises(c.ProfileError) as cm:
                gp.generate(3, 6, os.path.join(self.tmp, "d"), yes=True, quiet=True, log=io.StringIO())
        self.assertIn("Недостаточно места", str(cm.exception))

    def test_confirmation_and_overwrite(self):
        with mock.patch.object(gp, "CONFIRM_ROWS", 10), mock.patch("sys.stdin.isatty", return_value=False):
            with self.assertRaises(c.ProfileError) as cm:
                gp.generate(3, 4, os.path.join(self.tmp, "c"), quiet=True, log=io.StringIO())
        self.assertIn("--yes", str(cm.exception))
        out = self.make(3, 3, name="ow")
        with self.assertRaises(c.ProfileError):
            gp.generate(3, 3, out, yes=True, quiet=True, log=io.StringIO())
        gp.generate(3, 3, out, yes=True, quiet=True, log=io.StringIO(), overwrite=True)


class ProcessingTests(Workdir):
    def test_known_counts_three_strict_voters(self):
        s = self.summary(self.make(3, 3, strict=True))
        self.assertEqual((s.total, s.cycles, s.n_winners), (56, 2, {1: 54, 3: 2}))

    def test_vectorized_matches_reference_on_every_profile(self):
        for (m, n, strict, ordered) in [(3, 3, False, False), (4, 3, True, False), (3, 4, True, True)]:
            out = self.make(m, n, strict=strict, ordered=ordered)
            ds = cp.resolve_inputs([out])[0]
            orders = ds.orders
            B, pts = c._tables(orders, m)
            letters = c.LETTERS[:m]
            checked = 0
            for shard in ds.shards:
                idx_all = np.load(shard).astype(np.intp)
                res = c.analyze_chunk(idx_all, B, pts)
                for r in range(len(idx_all)):
                    ref = c.copeland(c.profile_rows(idx_all[r], orders, ordered), check_limits=False)
                    self.assertEqual([ref.scores[a] for a in letters], res["scores"][r].tolist())
                    self.assertEqual([ref.borda[a] for a in letters], res["borda"][r].tolist())
                    self.assertEqual(ref.condorcet_winner, letters[res["cw"][r]] if res["cw"][r] >= 0 else None)
                    self.assertEqual(ref.condorcet_loser, letters[res["cl"][r]] if res["cl"][r] >= 0 else None)
                    for i, a in enumerate(letters):
                        for j, b in enumerate(letters):
                            if a != b:
                                self.assertEqual(ref.pairwise[a][b], res["pairwise"][r][i][j])
                    checked += 1
            self.assertEqual(checked, c.count_profiles(len(orders), n, ordered))

    def test_cycle_detected_in_table(self):
        orders = c.weak_orders(3, strict=True)
        B, pts = c._tables(orders, 3)
        lab = {c.order_label(o): k for k, o in enumerate(orders)}
        idx = np.array([[lab["a>b>c"], lab["b>c>a"], lab["c>a>b"]]])
        res = c.analyze_chunk(idx, B, pts)
        self.assertTrue(res["cycle"][0])
        self.assertEqual((res["cw"][0], res["scores"][0].tolist()), (-1, [0, 0, 0]))

    def test_neutrality_and_condorcet_consistency(self):
        for (m, n, strict) in [(3, 3, False), (3, 5, False), (4, 3, True), (4, 3, False)]:
            s = self.summary(self.make(m, n, strict=strict))
            self.assertEqual(len(set(s.unique_wins.tolist())), 1, (m, n))
            self.assertEqual(len(set(s.in_tie_wins.tolist())), 1, (m, n))
            self.assertEqual(s.cw_violations, 0, (m, n))
            self.assertGreater(s.with_cw, 0)

    def test_pattern_coverage(self):
        s = self.summary(self.make(3, 4))
        self.assertEqual(int(s.pattern_counts.sum()), 1820)
        self.assertEqual(int((s.pattern_counts > 0).sum()), 27)         # при 4 избирателях реализуются все 27 исходов

    def test_multiple_files_equal_whole(self):
        out = self.make(3, 6, shard_rows=3000, max_block=500)
        ds = cp.resolve_inputs([out])[0]
        self.assertGreater(len(ds.shards), 2)
        whole = self.summary(out)
        parts = self.summary([str(p) for p in ds.shards])
        self.assertEqual((whole.total, whole.n_winners, whole.cycles), (parts.total, parts.n_winners, parts.cycles))
        self.assertTrue((whole.pattern_counts == parts.pattern_counts).all())
        half = self.summary([str(ds.shards[0])])
        self.assertLess(half.total, whole.total)
        twice = self.summary([str(ds.shards[0]), str(ds.shards[0])])        # дубликат обрабатывается один раз
        self.assertEqual(twice.total, half.total)

    def test_parallel_equals_sequential(self):
        out = self.make(3, 8, shard_rows=40000, max_block=2000)
        for only in (None, "tie"):
            seq = self.summary(out, workers=1, only=only)
            par = self.summary(out, workers=2, only=only)
            self.assertEqual((seq.total, seq.n_winners, seq.cycles, seq.with_cw, seq.borda_same, seq.selected),
                             (par.total, par.n_winners, par.cycles, par.with_cw, par.borda_same, par.selected))
            self.assertTrue((seq.pattern_counts == par.pattern_counts).all())
            self.assertTrue((seq.unique_wins == par.unique_wins).all())

    def test_only_filters(self):
        out = self.make(4, 3)
        base = self.summary(out)
        self.assertEqual(self.summary(out, only="cycle").selected, base.cycles)
        self.assertEqual(self.summary(out, only="condorcet").selected, base.with_cw)
        self.assertEqual(self.summary(out, only="no-condorcet").selected, base.total - base.with_cw)
        self.assertEqual(self.summary(out, only="unique").selected, base.n_winners[1])
        self.assertEqual(self.summary(out, only="tie").selected, base.total - base.n_winners[1])
        self.assertEqual(self.summary(out, only="borda-differs").selected, base.total - base.borda_same)

    def test_printing_only_selected_and_detail(self):
        out = self.make(3, 3, strict=True)
        buf = io.StringIO()
        s = self.summary(out, only="cycle", max_print=10, out=buf)
        self.assertEqual(s.printed, 2)
        self.assertEqual(buf.getvalue().count("[цикл]"), 2)
        buf = io.StringIO()
        self.summary(out, max_print=2, detail=True, out=buf)
        self.assertIn("Матрица попарных сравнений", buf.getvalue())

    def test_csv_rows_limit_and_header(self):
        out = self.make(3, 4)
        ds = cp.resolve_inputs([out])[0]
        path = os.path.join(self.tmp, "r.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh, delimiter=";")
            cp.process_dataset(ds, tiebreak=None, only=None, max_print=0, detail=False, csv_writer=w,
                               csv_max_rows=0, quiet=True, out=io.StringIO())
        with open(path, encoding="utf-8-sig") as fh:
            lines = fh.read().splitlines()
        self.assertEqual(len(lines), 1820)                     # заголовок пишет main(), здесь только строки
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            s = cp.process_dataset(ds, tiebreak=None, only=None, max_print=0, detail=False,
                                   csv_writer=csv.writer(fh, delimiter=";"), csv_max_rows=100, quiet=True, out=io.StringIO())
        self.assertEqual(s.csv_rows, 100)
        self.assertEqual(s.total, 1820)                        # сводка считается по всем

    def test_tiebreak_borda_never_adds_winners(self):
        out = self.make(3, 3, strict=True)
        a, b = self.summary(out), self.summary(out, tiebreak="borda")
        self.assertEqual(sum(a.n_winners.values()), sum(b.n_winners.values()))
        self.assertGreaterEqual(b.n_winners.get(1, 0), a.n_winners.get(1, 0))


class ErrorTests(Workdir):
    def test_input_errors(self):
        out = self.make(3, 3)
        with self.assertRaises(c.ProfileError):
            cp.resolve_inputs([os.path.join(self.tmp, "нет")])
        with self.assertRaises(c.ProfileError):
            cp.resolve_inputs([str(Path(out, "meta.json").with_suffix(".bin"))])
        lone = os.path.join(self.tmp, "lone"); os.makedirs(lone)
        np.save(os.path.join(lone, "part_0001.npy"), np.zeros((2, 3), dtype=np.uint8))
        with self.assertRaises(c.ProfileError) as cm:
            cp.resolve_inputs([os.path.join(lone, "part_0001.npy")])
        self.assertIn("meta.json", str(cm.exception))

    def test_corrupt_or_foreign_files(self):
        out = self.make(3, 3)
        np.save(os.path.join(out, "part_0001.npy"), np.full((5, 3), 200, dtype=np.uint8))     # номера вне 0..12
        with self.assertRaises(c.ProfileError):
            self.summary(out)
        np.save(os.path.join(out, "part_0001.npy"), np.zeros((5, 4), dtype=np.uint8))          # не то число избирателей
        with self.assertRaises(c.ProfileError):
            self.summary(out)


class CliTests(Workdir):
    def cli(self, mod, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = mod.main(list(argv))
        return code, buf.getvalue()

    def test_generate_then_process(self):
        out = os.path.join(self.tmp, "g")
        code, text = self.cli(gp, "-n", "3", "-m", "3", "-o", out, "--quiet")
        self.assertEqual(code, 0)
        self.assertIn("Профилей", text)
        csv_path = os.path.join(self.tmp, "r.csv")
        code, text = self.cli(cp, out, "--max-print", "3", "--csv", csv_path, "--quiet")
        self.assertEqual(code, 0)
        self.assertIn("ИТОГИ по 455 профилям", text)
        self.assertIn("реализовано", text)
        with open(csv_path, encoding="utf-8-sig") as fh:
            lines = fh.read().splitlines()
        self.assertEqual(len(lines), 1 + 455)
        self.assertIn("победители", lines[0])

    def test_dry_run_and_errors(self):
        code, text = self.cli(gp, "-n", "20", "-m", "3", "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("225 792 840", text)
        self.assertEqual(self.cli(gp, "-n", "20", "-m", "5", "-o", os.path.join(self.tmp, "z"), "--yes")[0], 1)
        self.assertEqual(self.cli(cp, os.path.join(self.tmp, "нет_такой"))[0], 1)

    def test_text_profile_mode(self):
        path = os.path.join(self.tmp, "p.txt")
        Path(path).write_text("4: A > B > C > D\n3: B > C > D > A\n2: C > B > A > D\n", encoding="utf-8")
        code, text = self.cli(cp, path)
        self.assertEqual(code, 0)
        self.assertIn("Победитель по Копленду: B", text)


if __name__ == "__main__":
    unittest.main()