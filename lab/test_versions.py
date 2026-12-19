"""Checks of the version names in `lab/versions.py`.

python3 -m unittest lab.test_versions
"""

import contextlib
import io
import unittest
from unittest import mock

from lab.versions import EXACT_COMMIT, commit, main, name, spec

NOW = "2026-12-12T10:00:00"


class NameTest(unittest.TestCase):
    def test_mako_names_only_the_released_policy(self):
        raw = "move:path=lab/nn/mako-v1.pt,weights=current"
        self.assertEqual(spec("mako-v1"), raw)
        self.assertEqual(name(raw, NOW), "mako-v1")
        self.assertEqual(name(raw, NOW, exact=True), "mako-v1")
        for other in (
            "move:path=lab/nn/mako-v1.pt",
            "move:path=lab/nn/mako-v1.pt,weights=ema",
            "move:path=/tmp/mako-v1.pt,weights=current",
        ):
            self.assertIsNone(name(other, NOW), other)
        with self.assertRaises(ValueError):
            spec("mako-v1-exact")

    def test_examples(self):
        nn = "rs:iterations=20000,c=2.0,leaf=nn,nn=lab/nn/"
        cases = {
            "greedy": "greedy",
            "random": "random",
            nn + "leaf-v1-128.bin": "nn1-20k-c2",
            nn + "leaf-v1-64.bin": "nn1-64-20k-c2",
            nn + "leaf-v1-256.bin": "nn1-256-20k-c2",
            nn + "leaf-v2-search.bin": "nn2-search-20k-c2",
            nn + "leaf-v0.bin": "nn0-20k-c2",
            "rs:iterations=125": "fit-125-c1",
            "rs:iterations=500,c=1.5": "fit-500-c1.5",
            "rs:": "fit-1k-c1",
            "rs:iterations=200000,c=4.0,leaf=heuristic": "heur-200k-c4",
            "rs:iterations=2000,c=1.0,mo=1,rollout_plies=0": "fit-2k-c1-mo-plies0",
            "rs:iterations=50000,mast_eps=0.1,resample_every=1,cheat=1": (
                "fit-50k-c1-cheat-resample1-mast0.1"
            ),
            "rs:iterations=2000,rollout_plies=10,eval_scale=5": "fit-2k-c1-eval_scale5",
            nn + "leaf-v4-search.bin,mast_island=1": "nn4-search-20k-c2-island",
            nn + "leaf-v4-search.bin,nst=4": "nn4-search-20k-c2-nst4",
            nn + "leaf-v4-search.bin,nst=4,mast_island=1": "nn4-search-20k-c2-island-nst4",
            "rs:iterations=2000,mast_island=0,nst=0": "fit-2k-c1",
        }
        for s, n in cases.items():
            self.assertEqual(name(s, NOW), n, s)

    def test_heuristic_default_before_fit(self):
        self.assertEqual(name("rs:iterations=2000", "2026-12-11T14:50:00"), "heur-2k-c1")
        self.assertEqual(name("rs:iterations=2000", "2026-12-11T14:55:01"), "fit-2k-c1")

    def test_exact_sampler_by_flag(self):
        s = spec("nn4-search-20k-c2-mast0.25-nst4")
        self.assertEqual(name(s, NOW), "nn4-search-20k-c2-mast0.25-nst4")
        self.assertEqual(name(s, NOW, exact=True), "nn4-search-20k-c2-mast0.25-nst4-exact")
        # `cheat` searches the true state and never samples.
        self.assertEqual(name("rs:iterations=2000,cheat=1", NOW, exact=True), "fit-2k-c1-cheat")

    def test_leaf_bin_eras(self):
        s = "rs:iterations=20000,c=2.0,leaf=nn"
        self.assertEqual(name(s, "2026-12-11T18:00:00"), "nn0-20k-c2")
        self.assertEqual(name(s, "2026-12-11T19:31:00"), "nn1-20k-c2")
        self.assertEqual(name(s, "2026-12-11T23:58:00"), "nn2-search-20k-c2")
        self.assertEqual(name(s + ",nn=lab/nn/leaf.bin", "2026-12-11T20:00:00"), "nn1-20k-c2")

    def test_other_net_files_unnamed(self):
        # Callers keep the raw spec; a path-based name would not parse back.
        nn = "rs:iterations=20000,c=2.0,leaf=nn,nn="
        for path in ("/tmp/leaf.bin", "/tmp/leaf-v2-search.bin", "lab/nn/leaf-v9.bin"):
            self.assertIsNone(name(nn + path, NOW), path)
        self.assertEqual(name(nn + "./lab/nn/leaf-v0.bin", NOW), "nn0-20k-c2")

    def test_unrated(self):
        for s in ("rs:iterations=100000,seconds=0.25", "ismcts:iterations=200", "rules:keep2"):
            self.assertIsNone(name(s, NOW), s)

    def test_build_seat_named_by_canonical_spec_only(self):
        # A build fills in omitted settings with its own defaults and files.
        self.assertEqual(name(spec("nn2-search-20k-c2") + "@dc12b4f", NOW), "nn2-search-20k-c2")
        self.assertEqual(name("greedy@dc12b4f", NOW), "greedy")
        for raw in (
            "rs:iterations=20,leaf=nn@c53c9dc",
            "rs:iterations=1000@dc12b4f",
            "rs:iterations=8,c=0.00001,leaf=fit@dc12b4f",  # named c1e-05, which does not parse
        ):
            self.assertIsNone(name(raw, NOW), raw)


class SpecTest(unittest.TestCase):
    def test_examples(self):
        cases = {
            "nn2-search-20k-c2": "rs:iterations=20000,c=2.0,leaf=nn,nn=lab/nn/leaf-v2-search.bin",
            "heur-2k-c1": "rs:iterations=2000,c=1.0,leaf=heuristic",
            "fit-20k-c2-mo": "rs:iterations=20000,c=2.0,leaf=fit,mo=1",
            "nn0-500-c1.5": "rs:iterations=500,c=1.5,leaf=nn,nn=lab/nn/leaf-v0.bin",
            "nn4-search-20k-c2-island": (
                "rs:iterations=20000,c=2.0,leaf=nn,nn=lab/nn/leaf-v4-search.bin,mast_island=1"
            ),
            "nn4-search-20k-c2-nst4": (
                "rs:iterations=20000,c=2.0,leaf=nn,nn=lab/nn/leaf-v4-search.bin,nst=4"
            ),
        }
        for n, s in cases.items():
            self.assertEqual(spec(n), s)

    def test_round_trip(self):
        for n in (
            "nn1-64-20k-c2",
            "nn1-256-200k-c4-cheat",
            "nn2-result-2k-c1-plies0",
            "heur-125-c0.5-mo-resample1-mast0.1",
            "fit-50k-c3-eval_scale5-margin_weight0.5",
            "nn4-search-20k-c2-island",
            "nn4-search-20k-c2-nst4",
            "nn4-search-20k-c2-mast0.25-island-nst4",
            "nn4-search-20k-c2-mo-ov0.5-mast0.25-nst4",
            "nn4-search-20k-c2-policy1-mast0.25-nst4",
            "nn4-search-20k-c2-policy1-rolloutpolicy",
            "nn4-search-512-c2-policy1-rolloutroot_mean",
            "nn4-search-512-c2-policy1-rolloutroot_visits",
            "nn4-search-4096-c2-policy2-rolloutpolicy",
            "nn4-search-4096-c2-policy3-rolloutroot_mean",
        ):
            self.assertEqual(name(spec(n), NOW), n)
            self.assertEqual(name(spec(n), "2026-12-11T12:00:00"), n)
            if "cheat" not in n:  # never samples, so never `-exact`
                self.assertEqual(spec(n + "-exact"), spec(n))
                self.assertEqual(name(spec(n + "-exact"), NOW, exact=True), n + "-exact")

    def test_bad_names(self):
        for n in ("nn9-20k-c2", "fit-2k", "fit-2k-c1-bogus3", "fit-x-c1"):
            with self.assertRaises(ValueError, msg=n):
                spec(n)

    def test_cheat_takes_no_exact(self):
        version = "fit-2k-c1-cheat-exact"
        with mock.patch("sys.argv", ["versions", version]):
            for refuse in (spec, commit, lambda _: main()):
                with self.subTest(refuse=refuse):
                    self.assertRaisesRegex(ValueError, "never samples", refuse, version)

    def test_commit(self):
        with self.assertRaisesRegex(ValueError, "unknown opponent policy"):
            commit("fit-512-c2-policy999")
        cases = {
            "heur-2k-c1": "3b8cd13",
            "fit-2k-c1": "e5d8a59",
            "heur-2k-c1-mo": "b6555eb",
            "fit-2k-c1-cheat-mo": "b0b6559",
            "nn1-64-20k-c2-mo": "c53c9dc",
            "nn1-256-20k-c2": "42f93f3",
            "nn2-search-20k-c2-cheat": "d3b5c81",
            "fit-2k-c1-plies0": "e5d8a59",
            "nn4-search-20k-c2-island": "a0e7e6d",
            "heur-2k-c1-nst4": "a0e7e6d",
            "fit-2k-c1-mo-island-nst2": "a0e7e6d",
            "nn4-search-20k-c2-island-exact": "fad95a6",
            "nn4-search-20k-c2-mo-ov0.25-mast0.25-nst4-exact": "2f43ab5",
            "nn4-search-20k-c2-policy1-mast0.25-nst4-exact": "991a424",
            "nn4-search-20k-c2-policy1-rolloutpolicy-exact": "176adc2",
            "nn4-search-512-c2-policy1-rolloutroot_mean-exact": "164e4eb",
            "nn4-search-512-c2-policy1-rolloutroot_visits-exact": "164e4eb",
            "nn4-search-4096-c2-policy2-rolloutpolicy-exact": "0c7bc91",
            "nn4-search-4096-c2-policy3-rolloutroot_mean-exact": "ec0f9e1",
        }
        for n, c in cases.items():
            self.assertEqual(commit(n), c, n)


class MainTest(unittest.TestCase):
    def test_mako_runs_the_raw_spec_with_project_dependencies(self):
        out = io.StringIO()
        with mock.patch("sys.argv", ["versions", "mako-v1"]), contextlib.redirect_stdout(out):
            main()
        self.assertIn(commit("mako-v1"), out.getvalue())
        self.assertIn(f"lab.tournament '{spec('mako-v1')}' greedy", out.getvalue())
        self.assertNotIn("--no-project", out.getvalue())

    def test_baselines(self):
        out = io.StringIO()
        with (
            mock.patch("sys.argv", ["versions", "greedy", "random"]),
            contextlib.redirect_stdout(out),
        ):
            main()
        self.assertIn("lab.tournament random greedy", out.getvalue())

    def test_sampler_side(self):
        cases = {
            "fit-2k-c1": "means the old sampler, which rs seats run at commits before 0af4e09",
            "fit-2k-c1-exact": f"runs from {EXACT_COMMIT} on",
            "fit-2k-c1-cheat": "on either side of the sampler change",
        }
        for version, text in cases.items():
            out = io.StringIO()
            with (
                self.subTest(version=version),
                mock.patch("sys.argv", ["versions", version]),
                contextlib.redirect_stdout(out),
            ):
                main()
                self.assertIn(text, out.getvalue())


if __name__ == "__main__":
    unittest.main()
