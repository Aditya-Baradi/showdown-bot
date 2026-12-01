import logging
import random
from pathlib import Path

from poke_env.battle import Battle, Move, MoveCategory, Pokemon
from poke_env.player import Player

from .belief import BeliefState, RandbatsStatsService, SampledSet
from .damage import expected_damage_fraction, stat_of
from .data_service import RandbatsDataService
from .heuristic_player import _norm
from .sim import SideState, SimState, damage_with_boosts, simulate_turn

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "value_model.joblib"


class SearchPlayer(Player):
    def __init__(self, *args, battle_format: str = "gen9randombattle", n_samples: int = 4, value_blend: float = 0.5, **kwargs):
        super().__init__(*args, battle_format=battle_format, **kwargs)
        self.data_service = RandbatsDataService(battle_format)
        self.stats_service = RandbatsStatsService(battle_format)
        self.belief = BeliefState(self.stats_service)
        self.n_samples = n_samples
        self.rng = random.Random(0)
        self.value_blend = value_blend
        self.value_model = self._load_value_model()

    def _load_value_model(self):
        try:
            import joblib

            if MODEL_PATH.exists():
                model = joblib.load(MODEL_PATH)
                logger.info("Loaded value model from %s", MODEL_PATH)
                return model
        except Exception as exc:
            logger.warning("No value model loaded: %s", exc)
        return None

    def choose_move(self, battle: Battle):
        try:
            return self._choose_move_inner(battle)
        except Exception as exc:
            logger.warning("Search failed on turn %s (%s); falling back", battle.turn, exc)
            return self.choose_random_move(battle)

    def _choose_move_inner(self, battle: Battle):
        me = battle.active_pokemon
        opp = battle.opponent_active_pokemon
        if battle.force_switch or not battle.available_moves:
            switch = self._best_switch(battle)
            return switch or self.choose_random_move(battle)
        if me is None or opp is None:
            return self.choose_random_move(battle)

        opp_sets = self.belief.sample_sets(opp, k=self.n_samples, rng=self.rng)
        my_actions = self._my_actions(battle)
        if not my_actions:
            return self.choose_random_move(battle)

        best_action, best_value = None, float("-inf")
        for action in my_actions:
            total = 0.0
            for sampled in opp_sets:
                total += self._value_vs_set(battle, me, opp, action, sampled)
            avg = total / len(opp_sets)
            if avg > best_value:
                best_action, best_value = action, avg

        kind, payload = best_action
        if kind == "move":
            return self.create_order(payload)
        if kind == "tera":
            return self.create_order(payload, terastallize=True)
        return self.create_order(payload)

    def _my_actions(self, battle: Battle) -> list:
        actions = [("move", m) for m in battle.available_moves]
        if battle.can_tera:
            for m in battle.available_moves:
                if m.category != MoveCategory.STATUS:
                    actions.append(("tera", m))
        if not battle.trapped:
            for c in battle.available_switches:
                actions.append(("switch", c))
        return actions

    def _opp_moves(self, battle: Battle, sampled: SampledSet) -> list:
        moves = []
        for name in sampled.moves:
            try:
                move = Move(_norm(name), gen=battle.gen)
                _ = move.base_power, move.priority, move.category
                moves.append(move)
            except Exception:
                continue
        return moves or [None]

    def _value_vs_set(self, battle: Battle, me: Pokemon, opp: Pokemon, action, sampled: SampledSet) -> float:
        opp_moves = self._opp_moves(battle, sampled)
        kind, payload = action

        base_state = SimState(
            me=SideState(
                mon=me,
                hp=me.current_hp_fraction,
                boosts={},
                tera=me.is_terastallized,
                tera_type=me.tera_type,
                alive_reserves=sum(1 for p in battle.team.values() if not p.fainted) - 1,
            ),
            opp=SideState(
                mon=opp,
                hp=opp.current_hp_fraction,
                boosts={},
                tera=opp.is_terastallized,
                tera_type=opp.tera_type,
                alive_reserves=max(5 - sum(1 for p in battle.opponent_team.values() if p.fainted), 0),
                item=sampled.item,
                ability=sampled.ability,
            ),
        )

        if kind == "switch":
            incoming: Pokemon = payload
            values = []
            for om in opp_moves:
                s = base_state.clone()
                s.me = SideState(
                    mon=incoming,
                    hp=incoming.current_hp_fraction,
                    boosts={},
                    alive_reserves=s.me.alive_reserves,
                )
                s = simulate_turn(s, None, om, battle)
                values.append(self._evaluate(battle, s, sampled))
            return self._pessimistic(values) - 0.12

        my_move: Move = payload
        values = []
        for om in opp_moves:
            s = simulate_turn(base_state, my_move, om, battle, my_tera=(kind == "tera"))
            values.append(self._evaluate(battle, s, sampled))
        return self._pessimistic(values)

    @staticmethod
    def _pessimistic(values: list) -> float:
        if not values:
            return 0.0
        return 0.65 * min(values) + 0.35 * (sum(values) / len(values))

    def _evaluate(self, battle: Battle, s: SimState, sampled: SampledSet) -> float:
        my_alive = (1 if s.me.hp > 0 else 0) + s.me.alive_reserves
        opp_alive = (1 if s.opp.hp > 0 else 0) + s.opp.alive_reserves
        score = (s.me.hp + s.me.alive_reserves * 0.85) - (s.opp.hp + s.opp.alive_reserves * 0.85)
        score += 0.35 * (my_alive - opp_alive)

        if s.me.hp > 0 and s.opp.hp > 0:
            my_best = max(
                (damage_with_boosts(s.me, s.opp, m, battle) for m in s.me.mon.moves.values()),
                default=0.0,
            )
            opp_best = max(
                (damage_with_boosts(s.opp, s.me, m, battle) for m in self._opp_moves(battle, sampled) if m),
                default=0.0,
            )
            i_faster = (stat_of(s.me.mon, "spe") >= stat_of(s.opp.mon, "spe"))
            if my_best >= s.opp.hp and (i_faster or my_best > 0):
                score += 0.3 if i_faster else 0.15
            if opp_best >= s.me.hp:
                score -= 0.3 if not i_faster else 0.15
            score += 0.2 * (my_best - opp_best)

        if self.value_model is not None:
            try:
                from .features import state_features

                p_win = self.value_model.predict_proba([state_features(s, battle)])[0][1]
                return (1 - self.value_blend) * score + self.value_blend * (2 * p_win - 1) * 3.0
            except Exception:
                pass
        return score

    def _best_switch(self, battle: Battle):
        if not battle.available_switches:
            return None
        opp = battle.opponent_active_pokemon
        if opp is None:
            return self.create_order(battle.available_switches[0])

        opp_sets = self.belief.sample_sets(opp, k=2, rng=self.rng)

        def score(candidate: Pokemon) -> float:
            offense = max(
                (expected_damage_fraction(candidate, opp, m, battle) for m in candidate.moves.values()),
                default=0.0,
            )
            incoming = 0.0
            for sampled in opp_sets:
                for om in self._opp_moves(battle, sampled):
                    if om is not None:
                        incoming = max(incoming, expected_damage_fraction(opp, candidate, om, battle))
            return offense - incoming + 0.1 * candidate.current_hp_fraction

        best = max(battle.available_switches, key=score)
        return self.create_order(best)
