import logging
import math
import random
from pathlib import Path

from poke_env.battle import Battle, Move, MoveCategory, Pokemon

from .belief import BeliefState, RandbatsStatsService
from .damage import expected_damage_fraction, stat_of
from .heuristic_player import HeuristicPlayer, _norm

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "value_model.joblib"


class HybridPlayer(HeuristicPlayer):
    def __init__(self, *args, battle_format: str = "gen9randombattle", **kwargs):
        super().__init__(*args, battle_format=battle_format, **kwargs)
        self.stats_service = RandbatsStatsService(battle_format)
        self.belief = BeliefState(self.stats_service)
        self.rng = random.Random(0)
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
            order = super().choose_move(battle)
        except Exception as exc:
            logger.warning("Hybrid choice failed on turn %s (%s); falling back", battle.turn, exc)
            return self.choose_random_move(battle)
        return self._maybe_tera(battle, order)

    def _maybe_tera(self, battle: Battle, order):
        if not battle.can_tera or getattr(order, "terastallize", False):
            return order
        move = getattr(order, "order", None)
        if not isinstance(move, Move) or move.category == MoveCategory.STATUS:
            return order
        me = battle.active_pokemon
        opp = battle.opponent_active_pokemon
        if me is None or opp is None or me.tera_type is None:
            return order

        plain = expected_damage_fraction(me, opp, move, battle, battle.opponent_side_conditions)
        boosted = plain
        if move.type == me.tera_type:
            boosted = plain * (2.0 / 1.5 if move.type in me.types else 1.5)

        opp_hp = opp.current_hp_fraction
        converts_ko = plain < opp_hp <= boosted
        endgame = sum(1 for p in battle.team.values() if not p.fainted) <= 2
        if converts_ko or (endgame and boosted > plain * 1.3):
            return self.create_order(move, terastallize=True)
        return order

    def _matchup_score(self, battle: Battle, candidate: Pokemon, opp: Pokemon) -> float:
        score = super()._matchup_score(battle, candidate, opp)
        if self.value_model is None:
            return score
        try:
            from .features import state_features
            from .sim import SideState, SimState

            state = SimState(
                me=SideState(
                    mon=candidate,
                    hp=candidate.current_hp_fraction,
                    boosts={},
                    alive_reserves=sum(1 for p in battle.team.values() if not p.fainted) - 1,
                ),
                opp=SideState(
                    mon=opp,
                    hp=opp.current_hp_fraction,
                    boosts={},
                    alive_reserves=max(5 - sum(1 for p in battle.opponent_team.values() if p.fainted), 0),
                ),
            )
            p_win = self.value_model.predict_proba([state_features(state, battle)])[0][1]
            return score + 0.6 * (2 * p_win - 1)
        except Exception:
            return score

    def _incoming_threat(self, battle: Battle, me: Pokemon, opp: Pokemon) -> float:
        probs = self.belief.move_probabilities(opp)
        if not probs:
            return super()._incoming_threat(battle, me, opp)
        threat = 0.0
        for name, prob in probs.items():
            if prob < 0.05:
                continue
            try:
                move = Move(_norm(name), gen=battle.gen)
                _ = move.base_power, move.priority, move.category
            except Exception:
                continue
            dmg = expected_damage_fraction(opp, me, move, battle, battle.side_conditions)
            threat = max(threat, dmg * min(1.0, math.sqrt(prob) + 0.3))
        return threat


class LLMHybridPlayer(HybridPlayer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .llm_strategist import LLMHybridMixin, LLMStrategist

        self.strategist = LLMStrategist()
        self._llm_override = LLMHybridMixin._llm_override.__get__(self)

    def choose_move(self, battle):
        order = super().choose_move(battle)
        me = battle.active_pokemon
        opp = battle.opponent_active_pokemon
        if me is None or opp is None or not self.strategist.enabled:
            return order
        try:
            threat = self._incoming_threat(battle, me, opp)
            return self._llm_override(battle, threat, order)
        except Exception:
            return order

    def _battle_finished_callback(self, battle):
        super()._battle_finished_callback(battle)
        if self.strategist.enabled:
            report = self.strategist.post_battle_report(battle)
            if report:
                logger.info("Post-battle analysis for %s:\n%s", battle.battle_tag, report)
