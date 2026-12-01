from poke_env.battle import Battle

from .damage import stat_of
from .sim import SideState, SimState, damage_with_boosts

FEATURE_NAMES = [
    "my_hp",
    "opp_hp",
    "my_alive",
    "opp_alive",
    "hp_total_diff",
    "my_best_dmg",
    "opp_best_dmg",
    "i_am_faster",
    "my_off_boosts",
    "opp_off_boosts",
    "my_ko_threat",
    "opp_ko_threat",
]


OFFENSIVE_BOOSTS = ("atk", "spa", "spe")


def _offensive_boosts(side: SideState) -> int:
    """Live boosts on the mon plus any hypothetical delta the simulator has applied.

    SideState.boosts is a delta layer: damage_with_boosts applies it on top of
    expected_damage_fraction, which already reads mon.boosts. Summing both here
    matches that convention without double-counting anything.
    """
    return sum(side.mon.boosts.get(k, 0) + side.boosts.get(k, 0) for k in OFFENSIVE_BOOSTS)


def state_features(s: SimState, battle: Battle, opp_moves=None) -> list:
    my_alive = (1 if s.me.hp > 0 else 0) + s.me.alive_reserves
    opp_alive = (1 if s.opp.hp > 0 else 0) + s.opp.alive_reserves

    my_best = 0.0
    opp_best = 0.0
    if s.me.hp > 0 and s.opp.hp > 0:
        my_best = max(
            (damage_with_boosts(s.me, s.opp, m, battle) for m in s.me.mon.moves.values()),
            default=0.0,
        )
        pool = opp_moves if opp_moves is not None else list(s.opp.mon.moves.values())
        opp_best = max(
            (damage_with_boosts(s.opp, s.me, m, battle) for m in pool if m is not None),
            default=0.0,
        )

    # strictly faster: a speed tie is a coin flip, not an advantage (matches HeuristicPlayer)
    i_faster = 1.0 if stat_of(s.me.mon, "spe") > stat_of(s.opp.mon, "spe") else 0.0
    my_off = _offensive_boosts(s.me)
    opp_off = _offensive_boosts(s.opp)

    return [
        s.me.hp,
        s.opp.hp,
        my_alive / 6.0,
        opp_alive / 6.0,
        (s.me.hp + s.me.alive_reserves) - (s.opp.hp + s.opp.alive_reserves),
        my_best,
        opp_best,
        i_faster,
        my_off / 6.0,
        opp_off / 6.0,
        1.0 if my_best >= s.opp.hp > 0 else 0.0,
        1.0 if opp_best >= s.me.hp > 0 else 0.0,
    ]


def battle_to_state(battle: Battle) -> SimState | None:
    me = battle.active_pokemon
    opp = battle.opponent_active_pokemon
    if me is None or opp is None:
        return None
    return SimState(
        me=SideState(
            mon=me,
            hp=me.current_hp_fraction,
            boosts={},
            tera=me.is_terastallized,
            tera_type=me.tera_type,
            alive_reserves=sum(1 for p in battle.team.values() if not p.fainted) - (0 if me.fainted else 1),
        ),
        opp=SideState(
            mon=opp,
            hp=opp.current_hp_fraction,
            boosts={},
            tera=opp.is_terastallized,
            tera_type=opp.tera_type,
            alive_reserves=max(5 - sum(1 for p in battle.opponent_team.values() if p.fainted), 0),
        ),
    )
