import argparse
import asyncio
import csv
import logging
import math
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_env import LocalhostServerConfiguration
from poke_env.player import MaxBasePowerPlayer, RandomPlayer, SimpleHeuristicsPlayer, cross_evaluate

from bot.heuristic_player import HeuristicPlayer
from bot.hybrid_player import HybridPlayer

logging.basicConfig(level=logging.WARNING)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_RESULTS = RESULTS_DIR / "hybrid_vs_simpleheuristics.csv"
ABLATION_RESULTS = RESULTS_DIR / "hybrid_novaluemodel_vs_simpleheuristics.csv"
CSV_FIELDS = ["battle_index", "winner", "turns", "timestamp"]

HYBRID = "hybrid"
OPPONENT = "SimpleHeuristicsPlayer"
TIE = "tie"


class ResultWriter:
    """Appends one row per finished battle and flushes immediately.

    Called from poke-env's listener coroutine, so writes are lock-guarded.
    """

    def __init__(self, path: Path, wins: int, losses: int, ties: int):
        self._path = path
        self._lock = threading.Lock()
        self.wins = wins
        self.losses = losses
        self.ties = ties

    @property
    def total(self) -> int:
        return self.wins + self.losses + self.ties

    def record(self, battle) -> None:
        with self._lock:
            index = self.total  # before the tally below, so indices stay 0-based and gapless
            if battle.won is None:
                winner = TIE
                self.ties += 1
            elif battle.won:
                winner = HYBRID
                self.wins += 1
            else:
                winner = OPPONENT
                self.losses += 1
            row = {
                "battle_index": index,
                "winner": winner,
                "turns": battle.turn,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            with self._path.open("a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writerow(row)
                f.flush()
            decided = self.wins + self.losses
            rate = self.wins / decided if decided else 0.0
            print(
                f"[{self.total}] {winner:<22} {battle.turn:>3} turns   "
                f"running: {self.wins}/{decided} ({rate:.1%})",
                flush=True,
            )


class RecordingHybridPlayer(HybridPlayer):
    """HybridPlayer with a result-recording hook. Decision logic is untouched."""

    def __init__(self, *args, recorder: ResultWriter, use_value_model: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self._recorder = recorder
        if not use_value_model:
            # ablation arm: _matchup_score already falls back to the pure heuristic
            # when value_model is None, so this needs no change to hybrid_player.py
            self.value_model = None

    def _battle_finished_callback(self, battle):
        super()._battle_finished_callback(battle)
        self._recorder.record(battle)


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def load_existing(path: Path) -> tuple[int, int, int]:
    """Return (wins, losses, ties) from a prior run, skipping malformed rows."""
    if not path.exists():
        return (0, 0, 0)
    wins = losses = ties = 0
    skipped = 0
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            winner = (row.get("winner") or "").strip()
            if winner == HYBRID:
                wins += 1
            elif winner == OPPONENT:
                losses += 1
            elif winner == TIE:
                ties += 1
            else:
                skipped += 1
    if skipped:
        print(f"Skipped {skipped} malformed row(s) in {path}")
    return (wins, losses, ties)


def summarize(wins: int, losses: int, ties: int) -> None:
    decided = wins + losses
    print("\n" + "=" * 52)
    print(f"{HYBRID} vs {OPPONENT}")
    print(f"  battles recorded : {wins + losses + ties}")
    print(f"  wins / losses    : {wins} / {losses}")
    if ties:
        print(f"  ties (excluded)  : {ties}")
    if decided == 0:
        print("  no decided battles; nothing to report")
        print("=" * 52)
        return
    rate = wins / decided
    lo, hi = wilson_interval(wins, decided)
    print(f"  win rate         : {rate:.1%}  ({wins}/{decided})")
    print(f"  95% Wilson CI    : [{lo:.1%}, {hi:.1%}]")
    print("=" * 52)


async def run_matchup(n_battles: int, concurrency: int, results_path: Path, use_value_model: bool = True) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    wins, losses, ties = load_existing(results_path)
    completed = wins + losses + ties
    if completed:
        print(f"Resuming from {results_path}: {completed} battle(s) already recorded")
    if not results_path.exists() or results_path.stat().st_size == 0:
        with results_path.open("w", newline="") as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()

    remaining = n_battles - completed
    if remaining <= 0:
        print(f"Target of {n_battles} battle(s) already met; nothing to run")
        summarize(wins, losses, ties)
        return

    arm = "hybrid" if use_value_model else "hybrid (value model disabled)"
    print(f"Running {remaining} battle(s) at concurrency {concurrency} as {arm}\n")
    recorder = ResultWriter(results_path, wins, losses, ties)
    hybrid = RecordingHybridPlayer(
        server_configuration=LocalhostServerConfiguration,
        max_concurrent_battles=concurrency,
        recorder=recorder,
        use_value_model=use_value_model,
    )
    opponent = SimpleHeuristicsPlayer(
        server_configuration=LocalhostServerConfiguration,
        max_concurrent_battles=concurrency,
    )
    await hybrid.battle_against(opponent, n_battles=remaining)
    summarize(recorder.wins, recorder.losses, recorder.ties)


async def run_cross(n_battles: int, concurrency: int) -> None:
    players = [
        HeuristicPlayer(server_configuration=LocalhostServerConfiguration, max_concurrent_battles=concurrency),
        RandomPlayer(server_configuration=LocalhostServerConfiguration, max_concurrent_battles=concurrency),
        MaxBasePowerPlayer(server_configuration=LocalhostServerConfiguration, max_concurrent_battles=concurrency),
        SimpleHeuristicsPlayer(server_configuration=LocalhostServerConfiguration, max_concurrent_battles=concurrency),
    ]
    results = await cross_evaluate(players, n_challenges=n_battles)

    names = list(results.keys())
    width = max(len(n) for n in names) + 2
    print("".ljust(width), *(n.ljust(width) for n in names))
    for p1 in names:
        row = [f"{results[p1][p2]:.2f}".ljust(width) if results[p1][p2] is not None else "-".ljust(width) for p2 in names]
        print(p1.ljust(width), *row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation harness for the showdown bot")
    parser.add_argument("--n-battles", type=int, default=30, help="target number of battles (default: 30)")
    parser.add_argument("--concurrency", type=int, default=4, help="concurrent battles (default: 4)")
    parser.add_argument(
        "--mode",
        choices=("hybrid", "cross"),
        default="hybrid",
        help="hybrid: streaming hybrid vs SimpleHeuristics; cross: round-robin vs baselines",
    )
    parser.add_argument("--results", type=Path, default=None, help="CSV to append to and resume from")
    parser.add_argument("--fresh", action="store_true", help="ignore any existing CSV and start over")
    parser.add_argument(
        "--no-value-model",
        action="store_true",
        help="ablation arm: run the hybrid player with the learned value model disabled",
    )
    args = parser.parse_args()

    # separate default files per arm so an ablation never pollutes the baseline CSV
    if args.results is None:
        args.results = ABLATION_RESULTS if args.no_value_model else DEFAULT_RESULTS

    if args.n_battles < 1:
        parser.error("--n-battles must be at least 1")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")

    if args.mode == "cross":
        asyncio.run(run_cross(args.n_battles, args.concurrency))
        return

    if args.fresh and args.results.exists():
        args.results.unlink()
        print(f"Removed {args.results}")
    asyncio.run(run_matchup(args.n_battles, args.concurrency, args.results, not args.no_value_model))


if __name__ == "__main__":
    main()
