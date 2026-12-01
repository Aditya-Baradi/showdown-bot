import logging

from poke_env.battle import Battle, Move, MoveCategory, Pokemon
from poke_env.player import Player

from .damage import expected_damage_fraction, stat_of
from .data_service import RandbatsDataService
from .knowledge import OpponentKnowledge

logger = logging.getLogger(__name__)

KO_BONUS = 0.5
PRIORITY_KO_BONUS = 0.35
# A voluntary switch costs a free turn, so the replacement has to be meaningfully
# better than staying in. The bar rises if we just switched, to stop ping-ponging.
SWITCH_MARGIN = 0.2
RECENT_SWITCH_MARGIN = 0.45
RECENT_SWITCH_WINDOW = 2
RECOVERY_MOVES = {"recover", "roost", "slackoff", "softboiled", "moonlight", "morningsun", "synthesis", "strengthsap"}
HAZARD_MOVES = {"stealthrock", "spikes", "toxicspikes", "stickyweb"}
SETUP_MOVES = {"swordsdance", "nastyplot", "calmmind", "dragondance", "quiverdance", "bulkup", "irondefense", "agility", "shellsmash", "curse"}


def _norm(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


class HeuristicPlayer(Player):
    def __init__(self, *args, battle_format: str = "gen9randombattle", **kwargs):
        super().__init__(*args, battle_format=battle_format, **kwargs)
        self.data_service = RandbatsDataService(battle_format)
        self.knowledge = OpponentKnowledge(self.data_service)
        # keyed by battle tag so concurrent battles never share switch history
        self._last_switch_turn: dict[str, int] = {}

    def _battle_finished_callback(self, battle: Battle):
        super()._battle_finished_callback(battle)
        self._last_switch_turn.pop(battle.battle_tag, None)

    def choose_move(self, battle: Battle):
        if battle.force_switch or not battle.available_moves:
            return self._best_switch(battle) or self.choose_random_move(battle)

        me = battle.active_pokemon
        opp = battle.opponent_active_pokemon
        if me is None or opp is None:
            return self.choose_random_move(battle)

        threat = self._incoming_threat(battle, me, opp)
        i_am_faster = stat_of(me, "spe") > stat_of(opp, "spe")

        best_move, best_score = None, float("-inf")
        for move in battle.available_moves:
            score = self._score_move(battle, me, opp, move, threat, i_am_faster)
            if score > best_score:
                best_move, best_score = move, score

        my_hp = me.current_hp_fraction
        should_flee = (
            threat >= my_hp
            and not i_am_faster
            and best_score < KO_BONUS
            and battle.available_switches
            and not battle.trapped
        )
        if should_flee:
            switch = self._best_switch(battle, incumbent=me)
            if switch is not None:
                return switch

        if best_move is not None:
            return self.create_order(best_move)
        return self.choose_random_move(battle)

    def _score_move(
        self,
        battle: Battle,
        me: Pokemon,
        opp: Pokemon,
        move: Move,
        threat: float,
        i_am_faster: bool,
    ) -> float:
        opp_hp = opp.current_hp_fraction
        my_hp = me.current_hp_fraction
        move_id = _norm(move.id)

        if move.category == MoveCategory.STATUS:
            safe = threat < 0.25
            if move_id in RECOVERY_MOVES and my_hp < 0.55 and threat < my_hp:
                return 0.45 + (0.55 - my_hp)
            if move_id in HAZARD_MOVES and battle.turn <= 4 and move_id not in {
                _norm(c.name) for c in battle.opponent_side_conditions
            }:
                return 0.4 if safe else 0.15
            if move_id in SETUP_MOVES and safe and opp_hp > 0.4:
                return 0.42
            if move.status is not None and opp.status is None and safe:
                return 0.3
            return 0.05

        dmg = expected_damage_fraction(me, opp, move, battle, battle.opponent_side_conditions)
        score = dmg
        if dmg >= opp_hp:
            score += KO_BONUS
            if move.priority > 0:
                score += PRIORITY_KO_BONUS
            elif i_am_faster:
                score += 0.2
        if move.self_destruct and dmg < opp_hp:
            score -= 1.0
        if move.recoil:
            score -= dmg * move.recoil * 0.3
        return score

    def _incoming_threat(self, battle: Battle, me: Pokemon, opp: Pokemon) -> float:
        profile = self.knowledge.profile(opp)
        move_names = profile.possible_moves or {m.entry.get("name", mid) for mid, m in opp.moves.items()}
        worst = 0.0
        for name in move_names:
            try:
                move = Move(_norm(name), gen=battle.gen)
            except Exception:
                continue
            dmg = expected_damage_fraction(opp, me, move, battle, battle.side_conditions)
            worst = max(worst, dmg)
        return worst

    def _matchup_score(self, battle: Battle, candidate: Pokemon, opp: Pokemon) -> float:
        offense = 0.0
        for move in candidate.moves.values():
            offense = max(offense, expected_damage_fraction(candidate, opp, move, battle))
        incoming = self._incoming_threat(battle, candidate, opp)
        return offense - incoming + 0.1 * candidate.current_hp_fraction

    def _switch_margin(self, battle: Battle) -> float:
        last = self._last_switch_turn.get(battle.battle_tag)
        if last is not None and battle.turn - last <= RECENT_SWITCH_WINDOW:
            return RECENT_SWITCH_MARGIN
        return SWITCH_MARGIN

    def _commit_switch(self, battle: Battle, mon: Pokemon):
        self._last_switch_turn[battle.battle_tag] = battle.turn
        return self.create_order(mon)

    def _best_switch(self, battle: Battle, incumbent: Pokemon | None = None):
        """Pick a switch-in. With an incumbent, only switch if it clearly beats staying.

        Forced switches pass incumbent=None: there is nothing to stay in as, so the
        best available candidate is taken unconditionally.
        """
        if not battle.available_switches:
            return None
        opp = battle.opponent_active_pokemon
        if opp is None:
            return self._commit_switch(battle, battle.available_switches[0])
        best = max(battle.available_switches, key=lambda c: self._matchup_score(battle, c, opp))
        if incumbent is not None:
            stay = self._matchup_score(battle, incumbent, opp)
            if self._matchup_score(battle, best, opp) <= stay + self._switch_margin(battle):
                return None
        return self._commit_switch(battle, best)
