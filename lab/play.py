"""Play Kahuna in the browser against a lab agent.

    uv run --no-project --python 3.14 --with fastapi --with uvicorn \\
      python -m lab.play [--agent SPEC] [--port 8000] [--host 127.0.0.1]

Serves meeple's web UI from `frontend/dist`. Every match created in the lobby
gets the agent (a `lab.tournament` spec, default ISMCTS at 2 s per decision)
in the other seat, named in the match screen by its `lab.versions` name (or
the raw spec when it has none). The agent searches in a worker thread on the
immutable state, and its move is applied back on the event loop, so all store
mutations stay on one thread as meeple/web/app.py requires.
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
    versions,
)
from lab.tournament import make_agent
from meeple.ai.base import Agent
from meeple.web.app import create_app
from meeple.web.matches import MatchStore


@dataclass
class BotStore(MatchStore):
    spec: str = ""
    name: str = ""  # shown to the human as their opponent
    # match_id -> (agent's seat, agent, rng)
    bots: dict[str, tuple[int, Agent, random.Random]] = field(default_factory=dict)

    def create(self, game_id, seed=None, creator_seat=0):
        match, token = super().create(game_id, seed, creator_seat)
        _, seat, _ = self.join(match.join_code, name=self.name)
        self.bots[match.match_id] = (
            seat,
            make_agent(self.spec),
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
                continue
            if match.state.current_player() != seat:
                continue
            version = match.version
            try:
                action = await loop.run_in_executor(None, agent.select_action, match.state, rng)
            except Exception:
                traceback.print_exc()
                del store.bots[match_id]  # stop retrying a failing match
                continue
            # The human may have left while the agent was thinking.
            if match.version == version:
                match.apply(seat, action)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--agent", default="ismcts:iterations=1000000,seconds=2")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    import meeple.games  # noqa: F401  registers Kahuna and its web view

    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    name = versions.name(args.agent, started) or args.agent
    store = BotStore(spec=args.agent, name=name)
    make_agent(args.agent)  # fail on a bad spec before serving
    app = create_app(store)

    @asynccontextmanager
    async def lifespan(_app):
        task = asyncio.create_task(_play_bots(store))
        yield
        task.cancel()

    app.router.lifespan_context = lifespan
    shown = name if name == args.agent else f"{name} ({args.agent})"
    print(f"Agent {shown}; open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
