"""Short names for the Kahuna agents, their canonical specs and commits.

    python -m lab.versions NAME...   # spec, commit and how to run each

`greedy` and `random` keep their names. `mako-v1` samples the released
move policy with its current weights and takes no sampler suffix.
An `rs:` spec is named
`<leaf>-<iterations>-c<c>` plus its non-default options in a fixed order, e.g.
`nn2-search-20k-c2` or `fit-2k-c1-mo`; flags (`mo`, `cheat`, `island` for
`mast_island`) are bare tokens. Leaf `heur`, `fit` or the tag of a net file
in `NETS` (`nn1`, `nn1-64`, `nn2-search`); a spec with any other net file
gets no name. Defaults are those of `RSAgent` when the run started. An
`rs:` seat that samples exactly (from `EXACT_COMMIT` on, by its kahuna_rs
wheel's `SAMPLER`) gets `-exact` unless its spec skips sampling
(`cheat`), so older names keep meaning the old sampler, and `lab.tournament`
rejects a name whose sampler its seat lacks. Time budgets (`seconds=`),
`rules:` and `llm:` specs get no name, nor do `ismcts:` specs, a retired
Python agent that old result rows still contain. `spec(name)` is the
inverse, with every setting explicit, and `commit(name)` the first commit
that runs it.
"""

import os
import re
import sys
from pathlib import Path

from lab.builds import HOST_BUILD, WHEEL, split_build

MAKO_V1 = "move:path=lab/nn/mako-v1.pt,weights=current"

# `RSAgent` defaults (lab/rs_agent.py), in the order options appear in names,
# with their name tags.
DEFAULTS = {
    "mo": 0,
    "cheat": 0,
    "ov": 0,
    "policy": 0,
    "rollout_plies": 10,
    "resample_every": 16,
    "mast_eps": 0.5,
    "mast_island": 0,
    "nst": 0,
    "rollout": "trunc",
    "eval_scale": 10,
    "margin_weight": 0,
}
TAGS = {
    "rollout_plies": "plies",
    "resample_every": "resample",
    "mast_eps": "mast",
    "mast_island": "island",
}
# 0/1 options, named by their bare tag.
FLAGS = {"mo", "cheat", "mast_island"}

# Commit e5d8a59 (14:55:22) changed the default leaf from heuristic to fit; the
# run started at 14:55:01 already used fit (lab/NOTES.md, phase 3 table).
FIT_DEFAULT_SINCE = "2026-12-11T14:55:00"
# `rs:` seats run the exact sampler from 0af4e09 on, under the old names at
# 0af4e09 itself. 57531e2 through 4f78409 name a run `-exact` by its start
# time (`EXACT_SINCE`, 0af4e09's commit time) whatever its build samples;
# a3bea6d onward names by the code's flag and records it in
# `a_exact`/`b_exact`. 9122fde has the current sampler (cap 1 << 20), but
# its wheel reports only `EXACT_SAMPLER`, like the interim wheels capped at
# 4,096 states, so `lab.tournament` rejects it, as it rejects a wheel with
# neither (0af4e09 up to 4138cbb sample exactly without reporting it).
# EXACT_COMMIT, fad95a6, is the first commit whose wheel reports the current
# sampler (`SAMPLER` 1).
# A name without `-exact` means the old sampler, which runs at commits
# before 0af4e09.
EXACT_COMMIT = "fad95a6"
# What `lab/nn/leaf.bin` held, by commit time. Add an entry whenever leaf.bin
# changes; runs should pass `nn=` explicitly so they do not depend on this table.
LEAF_BIN = [
    ("2026-12-11T19:30:53", "nn0"),
    ("2026-12-11T23:57:05", "nn1"),
    ("2026-12-12T01:57:20", "nn2-search"),
    ("2026-12-12T03:59:18", "nn3-search"),
    (None, "nn4-search"),
]
# The first commit each part runs at, as an index into COMMITS (history order).
# A new net, leaf or option needs an entry here.
COMMITS = [
    "3b8cd13",
    "e5d8a59",
    "b6555eb",
    "b0b6559",
    "c53c9dc",
    "42f93f3",
    "d3b5c81",
    "00d88ab",
    "53901f5",
    "5921182",
    "a0e7e6d",
    "fad95a6",
    "2f43ab5",
    "991a424",
    "176adc2",
    "164e4eb",
    "0c7bc91",
    "ec0f9e1",
]
NETS = {
    "nn0": ("leaf-v0.bin", "c53c9dc"),
    "nn1": ("leaf-v1-128.bin", "c53c9dc"),
    "nn1-64": ("leaf-v1-64.bin", "c53c9dc"),
    "nn1-256": ("leaf-v1-256.bin", "42f93f3"),
    "nn2-mix": ("leaf-v2-mix.bin", "d3b5c81"),
    "nn2-result": ("leaf-v2-result.bin", "d3b5c81"),
    "nn2-search": ("leaf-v2-search.bin", "d3b5c81"),
    "nn3-search": ("leaf-v3-search.bin", "00d88ab"),
    "nn4-search": ("leaf-v4-search.bin", "53901f5"),
    "nn4-search-256": ("leaf-v4-search-256.bin", "5921182"),
}
LEAF_COMMITS = {"heur": "3b8cd13", "fit": "e5d8a59"}
POLICY_COMMITS = {1: "991a424", 2: "0c7bc91", 3: "ec0f9e1"}
OPTION_COMMITS = {
    "mo": "b6555eb",
    "ov": "2f43ab5",
    "cheat": "b0b6559",
    "mast_island": "a0e7e6d",
    "nst": "a0e7e6d",
}  # others: 3b8cd13

# Relative `nn=` paths are relative to the repo root, where lab commands run.
ROOT = Path(__file__).resolve().parent.parent


def _num(value: str):
    for kind in (int, float):
        try:
            return kind(value)
        except ValueError:
            pass
    return value


def _fmt(value) -> str:
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _net_tag(path: str | None, start: str) -> str | None:
    # Only the registered files carry a version's tag: another file with the
    # same name holds other weights. A path-based tag could not be parsed
    # back by `spec`, so other files get None.
    rel = "lab/nn/leaf.bin" if path is None else os.path.relpath(ROOT / path, ROOT)
    if rel == "lab/nn/leaf.bin":
        return next(tag for until, tag in LEAF_BIN if until is None or start < until)
    return next((tag for tag, (file, _) in NETS.items() if rel == f"lab/nn/{file}"), None)


def name(agent: str, start: str, exact: bool = False) -> str | None:
    """Short name for spec `agent` from a run started at `start` (ISO) by code
    with the exact sampler if `exact`, or None if not rated. An `X@C` seat
    (`lab.builds`) gets the name of X only if X is that name's canonical spec:
    C's build fills in omitted settings with its own defaults and files, which
    `start` does not date."""
    inner, build = split_build(agent)
    if build is not None:
        got = name(inner, start, exact)
        try:
            canonical = None if got is None else spec(got)
        except ValueError:  # c=0.00001 names as c1e-05, which does not parse back
            canonical = None
        return got if canonical == inner else None
    if agent in ("greedy", "random"):
        return agent
    if agent == MAKO_V1:
        return "mako-v1"
    kind, _, args = agent.partition(":")
    if kind != "rs":
        return None
    opts = {k: _num(v) for k, v in (item.split("=") for item in filter(None, args.split(",")))}
    if "seconds" in opts:
        return None
    leaf = opts.pop("leaf", "fit" if start >= FIT_DEFAULT_SINCE else "heuristic")
    net = opts.pop("nn", None)
    tag = {"heuristic": "heur", "fit": "fit"}.get(leaf) or _net_tag(net, start)
    if tag is None:
        return None
    its = opts.pop("iterations", 1000)
    parts = [tag, f"{its // 1000}k" if its % 1000 == 0 else str(its)]
    parts.append("c" + _fmt(float(opts.pop("c", 1.0))))
    for k in [k for k in DEFAULTS if k in opts] + sorted(set(opts) - set(DEFAULTS)):
        if opts[k] != DEFAULTS.get(k):
            parts.append(TAGS.get(k, k) + ("" if k in FLAGS else _fmt(opts[k])))
    if exact and not opts.get("cheat"):  # `cheat` searches the true state
        parts.append("exact")
    return "-".join(parts)


def _parse(version: str) -> tuple[str, int, float, dict]:
    """Leaf tag, iterations, c and non-default options of a version name."""
    tokens = version.removesuffix("-exact").split("-")
    at = next((i for i in range(2, len(tokens)) if re.fullmatch(r"c[\d.]+", tokens[i])), None)
    if at is None:
        raise ValueError(f"not a version name: {version!r}")
    leaf, its = "-".join(tokens[: at - 1]), tokens[at - 1]
    if leaf not in LEAF_COMMITS and leaf not in NETS:
        raise ValueError(f"unknown leaf {leaf!r} in {version!r}")
    m = re.fullmatch(r"(\d+)(k?)", its)
    if not m:
        raise ValueError(f"bad iterations {its!r} in {version!r}")
    opts = {}
    tags = {TAGS.get(k, k): k for k in DEFAULTS}
    for token in tokens[at + 1 :]:
        if tags.get(token) in FLAGS:
            opts[tags[token]] = 1
            continue
        tag = max((t for t in tags if token.startswith(t)), key=len, default=None)
        if tag is None or token == tag:
            raise ValueError(f"unknown option {token!r} in {version!r}")
        opts[tags[tag]] = _num(token[len(tag) :])
    if opts.get("cheat") and version.endswith("-exact"):
        raise ValueError(f"cheat never samples, so {version!r} takes no -exact")
    return leaf, int(m[1]) * (1000 if m[2] else 1), float(tokens[at][1:]), opts


def spec(version: str) -> str:
    """The canonical spec of a version name, every setting explicit."""
    if version in ("greedy", "random"):
        return version
    if version == "mako-v1":
        return MAKO_V1
    leaf, its, c, opts = _parse(version)
    parts = [f"iterations={its}", f"c={c!r}"]
    if leaf in NETS:
        parts += ["leaf=nn", f"nn=lab/nn/{NETS[leaf][0]}"]
    else:
        parts.append("leaf=" + {"heur": "heuristic"}.get(leaf, leaf))
    parts += [f"{k}={v}" for k, v in opts.items()]
    return "rs:" + ",".join(parts)


def commit(version: str) -> str:
    """The first commit that runs the canonical spec of `version`."""
    if version == "mako-v1":
        return "c07f16f"
    leaf, _, _, opts = _parse(version)
    need = [NETS[leaf][1] if leaf in NETS else LEAF_COMMITS[leaf]]
    need += [OPTION_COMMITS.get(k, COMMITS[0]) for k in opts]
    if policy := opts.get("policy"):
        if policy not in POLICY_COMMITS:
            raise ValueError(f"unknown opponent policy {policy!r}")
        need.append(POLICY_COMMITS[policy])
    if opts.get("rollout") == "policy":
        need.append("176adc2")
    if opts.get("rollout") in ("root_mean", "root_visits"):
        need.append("164e4eb")
    if version.endswith("-exact"):
        need.append(EXACT_COMMIT)
    return max(need, key=COMMITS.index)


def main():
    for version in sys.argv[1:]:
        if version in ("greedy", "random"):
            # Python baselines: no commit to pin and no wheel to build.
            print(f"{version}\n  run:    python3 -m lab.tournament {version} greedy --games 100\n")
            continue
        s, c = spec(version), commit(version)
        if s.startswith("move:"):
            print(f"""{version}
  spec:   {s}
  commit: {c}
  Build the kahuna_rs wheel from this checkout (lab/kahuna_rs/README.md).
  run:
    uv run --reinstall-package kahuna-rs --with lab/kahuna_rs/wheels/{WHEEL} \\
        python -m lab.tournament '{s}' greedy --games 100
""")
            continue
        if _parse(version)[3].get("cheat"):
            runs = "later commits also run it, on either side of the sampler change"
        elif version.endswith("-exact"):
            runs = f"later commits also run it: a name with -exact runs from {EXACT_COMMIT} on"
        else:
            runs = (
                "a sampling name without -exact means the old sampler, which rs seats run"
                " at commits before 0af4e09; this is one"
            )
        print(f"""{version}
  spec:   {s}
  commit: {c} ({runs})
  pair:   two names play each other in one checkout only when both end in
          -exact or neither does (cheat names fit either), at the newer one's
          commit; otherwise build this one (`python3 -m lab.builds prepare {c}`)
          and pass '{version}@{c}' to a checkout that runs the other
  run:
    git worktree add /tmp/kahuna-{c} {c}
    cd /tmp/kahuna-{c}/lab/kahuna_rs
    export PATH=$HOME/.cargo/bin:$PATH
    {" ".join(HOST_BUILD)}
    cd ../..
    uv run --no-project --python 3.14 --reinstall-package kahuna-rs \\
        --with lab/kahuna_rs/wheels/{WHEEL} \\
        python -m lab.tournament '{s}' greedy --games 100
  The result line lands in the worktree's lab/results/; copy it back.
""")


if __name__ == "__main__":
    main()
