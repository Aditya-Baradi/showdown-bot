import asyncio
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from poke_env import LocalhostServerConfiguration
from poke_env.player import MaxBasePowerPlayer, SimpleHeuristicsPlayer

from bot.features import battle_to_state, state_features
from bot.heuristic_player import HeuristicPlayer
from bot.hybrid_player import HybridPlayer

logging.basicConfig(level=logging.CRITICAL)

DATA_FILE = Path(__file__).resolve().parent.parent / "models" / "selfplay_data.jsonl"
MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "value_model.joblib"


class LoggingPlayer(HybridPlayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.trajectories: dict = {}
        self.value_model = None

    def choose_move(self, battle):
        state = battle_to_state(battle)
        if state is not None:
            self.trajectories.setdefault(battle.battle_tag, []).append(
                (battle.turn, state_features(state, battle))
            )
        return super().choose_move(battle)

    def flush(self) -> list:
        rows = []
        for tag, battle in self.battles.items():
            if not battle.finished or tag not in self.trajectories:
                continue
            if battle.won is None:  # ties carry no outcome signal
                continue
            label = 1 if battle.won else 0
            final_turn = battle.turn
            for turn, feats in self.trajectories[tag]:
                # battle_tag groups states so CV folds never split a single battle
                rows.append({"x": feats, "y": label, "battle": tag, "turn": turn, "final_turn": final_turn})
        self.trajectories.clear()
        return rows


async def generate(n_per_opponent: int = 30) -> None:
    DATA_FILE.parent.mkdir(exist_ok=True)
    logger_player = LoggingPlayer(server_configuration=LocalhostServerConfiguration, max_concurrent_battles=3)
    opponents = [
        SimpleHeuristicsPlayer(server_configuration=LocalhostServerConfiguration, max_concurrent_battles=3),
        HeuristicPlayer(server_configuration=LocalhostServerConfiguration, max_concurrent_battles=3),
        MaxBasePowerPlayer(server_configuration=LocalhostServerConfiguration, max_concurrent_battles=3),
    ]
    with DATA_FILE.open("a") as f:
        for opp in opponents:
            await logger_player.battle_against(opp, n_battles=n_per_opponent)
            for row in logger_player.flush():
                f.write(json.dumps(row) + "\n")
            print(f"vs {opp.__class__.__name__}: {logger_player.n_won_battles}/{logger_player.n_finished_battles} cumulative")


DISCOUNT = 0.97


def train() -> None:
    import joblib
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from bot.features import FEATURE_NAMES

    rows = [json.loads(line) for line in DATA_FILE.read_text().splitlines() if line.strip()]
    X = np.array([r["x"] for r in rows])
    y = np.array([r["y"] for r in rows])

    # Rows written before grouping/discounting existed fall back to one group each
    # (no leakage protection possible) and uniform weight.
    groups = np.array([r.get("battle", f"legacy-{i}") for i, r in enumerate(rows)])
    weights = np.array(
        [DISCOUNT ** max(r.get("final_turn", r.get("turn", 0)) - r.get("turn", 0), 0) for r in rows]
    )
    legacy = sum(1 for r in rows if "battle" not in r)
    if legacy:
        print(f"WARNING: {legacy} legacy row(s) without battle ids; regenerate for valid CV")

    n_groups = len(set(groups))
    print(f"Training on {len(X)} states from {n_groups} battles ({y.mean():.2%} wins)")

    def build():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))

    n_splits = min(5, n_groups)
    if n_splits < 2:
        print("Not enough battles for grouped CV; skipping validation")
    else:
        scores = []
        for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
            if len(set(y[te])) < 2:  # a fold of all-wins or all-losses has no AUC
                continue
            m = build()
            m.fit(X[tr], y[tr], logisticregression__sample_weight=weights[tr])
            scores.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        if scores:
            arr = np.array(scores)
            print(f"Grouped {len(scores)}-fold ROC-AUC: {arr.mean():.3f} +/- {arr.std():.3f}")
            print("(grouped by battle: strictly lower and more honest than ungrouped CV)")
        else:
            print("No usable CV folds (every fold was single-class)")

    model = build()
    model.fit(X, y, logisticregression__sample_weight=weights)
    print("\nStandardized coefficients:")
    for name, coef in sorted(
        zip(FEATURE_NAMES, model.named_steps["logisticregression"].coef_[0]), key=lambda t: -abs(t[1])
    ):
        print(f"  {name:<16} {coef:+.3f}")

    joblib.dump(model, MODEL_FILE)
    print(f"\nSaved to {MODEL_FILE}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    if cmd in ("generate", "all"):
        asyncio.run(generate(n))
    if cmd in ("train", "all"):
        train()
