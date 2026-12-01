import argparse
import asyncio
import logging

from poke_env import AccountConfiguration, ServerConfiguration
from poke_env.ps_client.server_configuration import ShowdownServerConfiguration

from bot.advisor import make_advisor
from bot.heuristic_player import HeuristicPlayer
from bot.hybrid_player import HybridPlayer, LLMHybridPlayer
from bot.search_player import SearchPlayer

PLAYERS = {"hybrid": HybridPlayer, "llm": LLMHybridPlayer, "heuristic": HeuristicPlayer, "search": SearchPlayer}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True)
    parser.add_argument("--password", default=None)
    parser.add_argument("--format", default="gen9randombattle")
    parser.add_argument("--mode", choices=["ladder", "accept", "advise"], default="accept")
    parser.add_argument("--player", choices=list(PLAYERS), default="hybrid")
    parser.add_argument("--n-battles", type=int, default=1)
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--port", type=int, default=8000, help="local server port (with --local)")
    args = parser.parse_args()

    if args.local:
        server = ServerConfiguration(f"ws://localhost:{args.port}/showdown/websocket", None)
    else:
        server = ShowdownServerConfiguration

    player_cls = PLAYERS[args.player]
    if args.mode == "advise":
        player_cls = make_advisor(player_cls)

    player = player_cls(
        account_configuration=AccountConfiguration(args.username, args.password),
        server_configuration=server,
        battle_format=args.format,
        max_concurrent_battles=10 if args.mode == "advise" else 1,
        log_level=logging.WARNING if args.mode == "advise" else None,
    )

    if args.mode == "advise":
        for _ in range(300):
            if player.ps_client.logged_in.is_set():
                break
            await asyncio.sleep(0.1)
        else:
            raise SystemExit(f"Could not log in as {args.username}. Wrong password?")
        print(f"Logged in as {args.username}. Advisor is watching for {args.format} battles.")
        print("Play in your browser on this same account; advice prints here each turn. Ctrl+C to quit.")
        await asyncio.Event().wait()
    elif args.mode == "ladder":
        await player.ladder(args.n_battles)
    else:
        await player.accept_challenges(None, args.n_battles)

    print(f"Won {player.n_won_battles} / {player.n_finished_battles}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
