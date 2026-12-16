"""Builds of older commits, so their agents can play today's in `lab.tournament`.

    python3 -m lab.builds prepare COMMIT [--target TRIPLE]...

`prepare` extracts the commit's tree (`git archive`) into the gitignored
`lab/builds/<short commit>/`, builds there a kahuna_rs wheel for this machine
and one for each other Rust target triple given with `--target`,
cross-compiled with zig (lab/kahuna_rs/README.md, Build), removes Cargo's
`target/`, checks that this machine's wheel imports, and writes `BUILD.json`
with the full commit. The agent spec `X@<short commit>` then plays X from that
build: `BuildAgent` starts this file as a script in a uv environment with the
build's wheel for this machine, with cwd and sys.path at the build's tree, and
asks it for moves over JSON lines. As a script this file imports only the
stdlib and the build's own `lab.tournament` and engine, so it serves trees
older than itself, as long as the engine's actions and `make_agent(spec)` keep
their meaning. `sampler(C)` reports the `SAMPLER` and `EXACT_SAMPLER` of the
build's wheel, which `lab.tournament` reads to name the side;
`lab.versions.name` names X only if X is a canonical spec. `prepare` refuses
commits that contain 0af4e09 but not fad95a6: their wheels sample exactly and
report `EXACT_SAMPLER` alone or no marker, so no agent of theirs can be named.
To play a build on a machine with another target triple, prepare it with that
triple as `--target` and copy `lab/builds/` there along with today's wheels.
"""

import argparse
import json
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILDS = ROOT / "lab" / "builds"
# The wheel for this machine: maturin's platform tag names the OS (macosx,
# manylinux or musllinux, win) and ends with the CPU.
_OS = {"darwin": "macosx", "win32": "win"}.get(sys.platform, sys.platform)
WHEEL = f"*{_OS}*_{platform.machine().lower()}.whl"
MATURIN = ["maturin", "build", "--release", "-o", "wheels"]
# The wheel for this machine, from lab/kahuna_rs/ (README.md, Build): on
# macOS, chained fixups work around the Xcode linker.
HOST_BUILD = ["uvx", *MATURIN]
if sys.platform == "darwin":
    HOST_BUILD += ["--", "-C", "link-arg=-Wl,-fixup_chains"]

# The first exact-sampler commit, and the first whose wheel reports `SAMPLER`
# (`lab.versions.EXACT_COMMIT`; not imported, since a script imports only the stdlib).
FIRST_EXACT, FIRST_SAMPLER = "0af4e09", "fad95a6"


def split_build(spec: str) -> tuple[str, str | None]:
    """`(X, C)` for a spec `X@C` with C a commit, else `(spec, None)`; so
    `rules:...@BASE` keeps its base."""
    m = re.fullmatch(r"(.+)@([0-9a-f]{7,40})", spec)
    return (m[1], m[2]) if m else (spec, None)


class Driver:
    """A process serving agents from one build, reused across games."""

    def __init__(self, commit: str):
        tree = BUILDS / commit
        if not (tree / "BUILD.json").exists():
            raise FileNotFoundError(f"no build at {tree}: run lab.builds prepare {commit}")
        wheels = sorted((tree / "lab" / "kahuna_rs" / "wheels").glob(WHEEL))
        if len(wheels) != 1:
            hint = " (prepare it with --target for this machine)" if not wheels else ""
            raise FileNotFoundError(f"want one {WHEEL} wheel in {tree}, found {len(wheels)}{hint}")
        cmd = _python(wheels[0]) + ["--with", "numpy", "python", "-I", __file__, "serve", str(tree)]
        self.proc = subprocess.Popen(
            cmd, cwd=tree, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )

    def ask(self, msg: dict) -> dict:
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"build driver exited with {self.proc.wait()}")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError("build driver failed:\n" + reply["error"])
        return reply


_drivers: dict[tuple[int, str], Driver] = {}


def driver(commit: str) -> Driver:
    """This process's driver for the build of `commit`, started on first use.
    Keyed by process too: a forked pool worker inherits the cache, and must
    not share its parent's driver."""
    key = (os.getpid(), commit)
    if key not in _drivers:
        _drivers[key] = Driver(commit)
    return _drivers[key]


def sampler(commit: str) -> tuple[int | None, bool]:
    """The `SAMPLER` (None where missing) and `EXACT_SAMPLER` (False where
    missing) of the kahuna_rs wheel of the build of `commit`."""
    reply = driver(commit).ask({"sampler": None})
    return reply["sampler"], reply["exact"]


class BuildAgent:
    """Agent `spec` from the build of `commit`. It keeps its own
    `random.Random(seed)` in the build's process, seeded as the tournament
    seeds an in-process agent, so it plays as it would in that build. Both
    seats of a game can come from one build: the driver keeps an agent per
    seat."""

    def __init__(self, spec: str, commit: str):
        self.spec, self.driver = spec, driver(commit)
        self.seat: int | None = None
        self.last_value: float | None = None
        # The log record of the last search, from the build's `_root_stats`,
        # when the game is logged.
        self.last_record: dict | None = None

    def start(self, seat: int, seed: str, log: bool) -> None:
        self.seat = seat
        self.driver.ask({"seat": seat, "spec": self.spec, "seed": seed, "log": log})

    def move(self, state, actions: list[int]) -> int:
        """The action at `state`, reached by `actions` from the initial state."""
        msg = {"seat": self.seat, "actions": actions, "legal": state.legal_actions()}
        reply = self.driver.ask(msg)
        self.last_value, self.last_record = reply["value"], reply["record"]
        return reply["action"]


def serve(tree: str) -> None:
    """Answer `BuildAgent` from the build at `tree`: one reply line per request."""
    os.chdir(tree)
    sys.path.insert(0, tree)
    from lab import tournament
    from meeple.games.kahuna.engine import KahunaGame

    out, sys.stdout = sys.stdout, sys.stderr  # agents' prints must not reach the replies
    seats: dict[int, dict] = {}  # per seat: agent, rng, state, seen, log
    for line in sys.stdin:
        msg = json.loads(line)
        try:
            if "sampler" in msg:
                import kahuna_rs  # the build's wheel

                reply = {
                    "sampler": getattr(kahuna_rs, "SAMPLER", None),
                    "exact": bool(getattr(kahuna_rs, "EXACT_SAMPLER", False)),
                }
            elif "spec" in msg:
                seats[msg["seat"]] = {
                    "agent": tournament.make_agent(msg["spec"]),
                    "rng": random.Random(msg["seed"]),
                    "state": KahunaGame().new_initial_state(),
                    "seen": [],
                    "log": msg["log"],
                }
                reply = {}
            else:
                game = seats[msg["seat"]]
                agent, seen, state = game["agent"], game["seen"], game["state"]
                actions = msg["actions"]
                if actions[: len(seen)] != seen:
                    raise ValueError("the history does not extend the game so far")
                for a in actions[len(seen) :]:
                    if state.current_player() < 0:
                        legal = [o for o, _ in state.chance_outcomes()]
                    else:
                        legal = state.legal_actions()
                    if a not in legal:
                        raise ValueError(f"action {a} at ply {len(seen)} is illegal in this build")
                    state = state.apply_action(a)
                    seen.append(a)
                game["state"] = state
                if state.legal_actions() != msg["legal"]:
                    raise ValueError(f"legal actions differ at ply {len(seen)}")
                # Builds log a search by `last_root` (before 41d28b0) or
                # `last_stats`, and an agent may keep the last one's.
                searched = [a for a in ("last_root", "last_stats") if hasattr(agent, a)]
                for a in searched:
                    setattr(agent, a, None)
                action = agent.select_action(state, game["rng"])
                record = None
                if game["log"] and any(getattr(agent, a) is not None for a in searched):
                    record = tournament._root_stats(state, agent, len(seen))
                reply = {"action": action, "value": getattr(agent, "last_value", None)}
                reply["record"] = record
        except Exception:
            reply = {"error": traceback.format_exc()}
        out.write(json.dumps(reply) + "\n")
        out.flush()


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


def _python(wheel: Path) -> list[str]:
    """The start of a `uv run` command for Python 3.14 with `wheel`. The wheel
    has the same file name in every build, so uv must not reuse another
    build's install of it."""
    uv = ["uv", "run", "-q", "--no-project", "--python", "3.14"]
    return [*uv, "--reinstall-package", "kahuna-rs", "--with", str(wheel)]


def _contains(commit: str, ancestor: str) -> bool:
    code = subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, commit], cwd=ROOT)
    if code.returncode not in (0, 1):  # for example, `ancestor` is not in this clone
        raise SystemExit(f"cannot tell whether {commit} contains {ancestor}")
    return code.returncode == 0


def prepare(rev: str, targets: Sequence[str] = ()) -> Path:
    """Extract `rev` into `lab/builds/<short>/` and build there its wheel for
    this machine and one for each Rust target triple in `targets`."""
    full = _git("rev-parse", "--verify", rev + "^{commit}")
    if _contains(full, FIRST_EXACT) and not _contains(full, FIRST_SAMPLER):
        raise SystemExit(
            f"{rev} samples exactly, but its wheel does not report SAMPLER;"
            f" build a commit before {FIRST_EXACT}, or {FIRST_SAMPLER} or later"
        )
    tree = BUILDS / _git("rev-parse", "--short", full)
    if tree.exists():
        raise SystemExit(f"{tree} exists; remove it to rebuild")
    tree.mkdir(parents=True)
    archive = subprocess.Popen(["git", "archive", full], cwd=ROOT, stdout=subprocess.PIPE)
    subprocess.run(["tar", "-x", "-C", str(tree)], stdin=archive.stdout, check=True)
    if archive.wait():
        raise SystemExit(f"git archive {full} failed")
    rs = tree / "lab" / "kahuna_rs"
    env = dict(os.environ, PATH=f"{Path.home()}/.cargo/bin:{os.environ['PATH']}")
    # The host build covers this machine's own triple; building it again would
    # leave two wheels for this machine.
    rustc = subprocess.run(["rustc", "-vV"], env=env, capture_output=True, text=True, check=True)
    host = re.search(r"^host: (\S+)$", rustc.stdout, re.M)[1]
    cross = [
        ["uvx", "--with", "ziglang", *MATURIN, "--zig", "--target", t] for t in targets if t != host
    ]
    for cmd in [HOST_BUILD, *cross]:
        subprocess.run(cmd, cwd=rs, env=env, check=True)
    shutil.rmtree(rs / "target")  # Cargo's artifacts, most of the tree's size
    # The macOS linker workaround does not hold for every tree (3b8cd13's
    # wheel fails with a misaligned LINKEDIT string pool), so try the import.
    (wheel,) = (rs / "wheels").glob(WHEEL)
    if subprocess.run([*_python(wheel), "python", "-I", "-c", "import kahuna_rs"]).returncode:
        raise SystemExit(f"{wheel.name} of {rev} does not import (above); {tree} is not a build")
    # Written last: a build without it is incomplete.
    (tree / "BUILD.json").write_text(json.dumps({"commit": full}) + "\n")
    return tree


def main():
    if sys.argv[1:2] == ["serve"]:
        serve(sys.argv[2])
        return
    parser = argparse.ArgumentParser(prog="python3 -m lab.builds", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("commit")
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        metavar="TRIPLE",
        help="also cross-compile a wheel for this Rust target, e.g. x86_64-unknown-linux-gnu",
    )
    args = parser.parse_args()
    tree = prepare(args.commit, args.target)
    print(f"built {tree}; play its agents as X@{tree.name}")


if __name__ == "__main__":
    main()
