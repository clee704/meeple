"""Play Kahuna in the browser against a lab agent.

    uv run --with "$WHEEL" \\
      python -m lab.play [--agent NAME_OR_SPEC ...] [--port 8000] [--host 127.0.0.1]

Set WHEEL to the wheel built as in `lab/kahuna_rs/README.md`. The default
lobby includes `mako-v1` when PyTorch and the wheel's move encoder are available.

Serves meeple's web UI from `frontend/dist`. The lobby offers the given agents
(`lab.versions` names or `lab.tournament` specs; repeat `--agent`, the first is
the default) as Kahuna opponents, and every Kahuna match created there gets
the chosen one in the other seat, named in the lobby and the match screen by
its version name (or the raw spec when it has none) and its Elo from `lab.elo`
at startup.
The agent searches in a worker thread on the immutable state, and its move is
applied back on the event loop, so all store mutations stay on one thread as
meeple/web/app.py requires.
"""

import argparse
import asyncio
import random
import secrets
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

import uvicorn

from lab import (
    _env,  # noqa: F401
    builds,
    tournament,
)
from lab.tournament import make_agent
from meeple.ai.base import Agent
from meeple.web.app import create_app
from meeple.web.matches import MatchStore

# The `rs:` versions run as `-exact`, so they need a kahuna_rs wheel with the
# exact sampler (`lab.tournament.seat` rejects them otherwise).
DEFAULT_AGENTS = [
    "nn4-search-20k-c2-mast0.25-nst4-exact",
    "mako-v1",
    "nn4-search-20k-c2-exact",
    "nn3-search-20k-c2-exact",
    "nn2-search-20k-c2-exact",
    "nn1-20k-c2-exact",
    "fit-20k-c2-exact",
    "fit-2k-c1-exact",
    "greedy",
]


# The lab agents read Kahuna state, so other games get no bot opponents.
GAME_ID = "kahuna"


def _can_play_move_policy() -> bool:
    try:
        import kahuna_rs
        import torch
    except ImportError:
        return False
    # lab._env supplies a torch stub for search-only installations.
    return (
        hasattr(torch, "nn")
        and hasattr(kahuna_rs, "MOVE_SHAPE")
        and hasattr(kahuna_rs, "move_input")
    )


@dataclass
class BotStore(MatchStore):
    # opponent name (shown to the human and offered in the lobby) -> spec
    specs: dict[str, str] = field(default_factory=dict)
    # match_id -> (agent's seat, agent, rng)
    bots: dict[str, tuple[int, Agent, random.Random]] = field(default_factory=dict)

    def opponents(self, game_id):
        return list(self.specs) if game_id == GAME_ID else []

    def create(self, game_id, seed=None, creator_seat=0, opponent=None):
        match, token = super().create(game_id, seed, creator_seat, opponent)
        if game_id != GAME_ID:
            return match, token  # a plain match another human joins by code
        name = opponent or self.opponents(game_id)[0]
        _, seat, _ = self.join(match.join_code, name=name)
        self.bots[match.match_id] = (
            seat,
            make_agent(self.specs[name]),
            random.Random(secrets.randbits(64)),
        )
        return match, token


async def _play_bots(store: BotStore) -> None:
    loop = asyncio.get_running_loop()
    while True:
        await asyncio.sleep(0.2)
        for match_id, (seat, agent, rng) in list(store.bots.items()):
            match = store._matches.get(match_id)
            if match is None or match.status != "in_progress":
                del store.bots[match_id]  # release the agent with its match
                continue
            if match.state.current_player() != seat:
                continue
            version = match.version
            try:
                action = await loop.run_in_executor(None, agent.select_action, match.state, rng)
            except Exception:
                # A random legal move keeps the human's match going.
                traceback.print_exc()
                action = rng.choice(match.state.legal_actions())
            # The human may have left while the agent was thinking.
            if match.version == version:
                match.apply(seat, action)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--agent",
        action="append",
        help="opponent offered in the lobby (repeatable; first is the default)",
    )
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    import meeple.games  # noqa: F401  registers Kahuna and its web view
    from lab import elo

    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    ratings = elo.fit(elo.load(sorted(elo.RESULTS.glob("*.jsonl")))[0])
    specs = {}
    for agent in args.agent or DEFAULT_AGENTS:
        if builds.split_build(agent)[1]:  # `BuildAgent` has no `select_action`
            raise SystemExit(f"{agent}: an X@C seat plays only in lab.tournament")
        spec, name, _ = tournament.seat(agent, started)
        if spec.startswith("move:") and not _can_play_move_policy():
            if args.agent:
                raise SystemExit(f"{agent} requires PyTorch and a kahuna_rs wheel with move_input")
            continue
        name = name or agent
        make_agent(agent)  # before serving
        if name in ratings:
            name = f"{name} (Elo {ratings[name][0]:.0f})"
        specs[name] = agent
    store = BotStore(specs=specs)
    app = create_app(store)

    @asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(_play_bots(store))
        yield
        task.cancel()

    app.router.lifespan_context = lifespan
    shown = ", ".join(n if n.startswith(s) else f"{n} ({s})" for n, s in specs.items())
    print(f"Opponents {shown}; open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
