from dataclasses import dataclass, field, replace

from poke_env.battle import Move, MoveCategory, Pokemon, Status

from .damage import expected_damage_fraction, max_hp_of, stat_of
from .heuristic_player import HAZARD_MOVES, RECOVERY_MOVES, SETUP_MOVES, _norm

SETUP_BOOSTS = {
    "swordsdance": {"atk": 2},
    "nastyplot": {"spa": 2},
    "calmmind": {"spa": 1, "spd": 1},
    "dragondance": {"atk": 1, "spe": 1},
    "quiverdance": {"spa": 1, "spd": 1, "spe": 1},
    "bulkup": {"atk": 1, "def": 1},
    "shellsmash": {"atk": 2, "spa": 2, "spe": 2, "def": -1, "spd": -1},
    "irondefense": {"def": 2},
    "agility": {"spe": 2},
    "curse": {"atk": 1, "def": 1, "spe": -1},
}


@dataclass
class SideState:
    mon: Pokemon
    hp: float
    boosts: dict = field(default_factory=dict)
    tera: bool = False
    tera_type: object = None
    alive_reserves: int = 0
    reserve_hp: float = 0.0
    hazard_chip: float = 0.0
    status_applied: bool = False
    item: str | None = None
    ability: str | None = None


@dataclass
class SimState:
    me: SideState
    opp: SideState

    def clone(self) -> "SimState":
        return SimState(
            me=replace(self.me, boosts=dict(self.me.boosts)),
            opp=replace(self.opp, boosts=dict(self.opp.boosts)),
        )


def effective_speed(side: SideState) -> float:
    spe = stat_of(side.mon, "spe")
    extra = side.boosts.get("spe", 0)
    if extra > 0:
        spe *= (2 + extra) / 2
    elif extra < 0:
        spe *= 2 / (2 - extra)
    return spe


ITEM_MODS_PHYSICAL = {"choiceband": 1.5, "lifeorb": 1.3, "expertbelt": 1.0}
ITEM_MODS_SPECIAL = {"choicespecs": 1.5, "lifeorb": 1.3, "expertbelt": 1.0}


def _norm_id(value) -> str:
    return "".join(c for c in str(value).lower() if c.isalnum()) if value else ""


def damage_with_boosts(attacker: SideState, defender: SideState, move: Move, battle=None) -> float:
    dmg = expected_damage_fraction(attacker.mon, defender.mon, move, battle)
    if move.category == MoveCategory.PHYSICAL:
        atk_b, def_b = attacker.boosts.get("atk", 0), defender.boosts.get("def", 0)
    elif move.category == MoveCategory.SPECIAL:
        atk_b, def_b = attacker.boosts.get("spa", 0), defender.boosts.get("spd", 0)
    else:
        return 0.0
    if atk_b > 0:
        dmg *= (2 + atk_b) / 2
    elif atk_b < 0:
        dmg *= 2 / (2 - atk_b)
    if def_b > 0:
        dmg *= 2 / (2 + def_b)
    elif def_b < 0:
        dmg *= (2 - def_b) / 2

    item = _norm_id(attacker.item or attacker.mon.item)
    if move.category == MoveCategory.PHYSICAL:
        dmg *= ITEM_MODS_PHYSICAL.get(item, 1.0)
    else:
        dmg *= ITEM_MODS_SPECIAL.get(item, 1.0)

    ability = _norm_id(attacker.ability or attacker.mon.ability)
    if ability in ("hugepower", "purepower") and move.category == MoveCategory.PHYSICAL:
        dmg *= 2.0
    elif ability == "adaptability" and move.type in attacker.mon.types:
        dmg *= 4 / 3
    elif ability == "technician" and move.base_power <= 60:
        dmg *= 1.5

    def_item = _norm_id(defender.item or defender.mon.item)
    def_ability = _norm_id(defender.ability or defender.mon.ability)
    if def_item == "assaultvest" and move.category == MoveCategory.SPECIAL:
        dmg *= 2 / 3
    if def_ability in ("icescales",) and move.category == MoveCategory.SPECIAL:
        dmg *= 0.5
    if def_ability in ("multiscale", "shadowshield") and defender.hp >= 0.99:
        dmg *= 0.5

    if attacker.tera and attacker.tera_type is not None and move.type == attacker.tera_type:
        if move.type in attacker.mon.types:
            dmg *= 2.0 / 1.5
        else:
            dmg *= 1.5
    return min(dmg, 1.0)


def apply_move(actor: SideState, target: SideState, move: Move, battle=None) -> None:
    mid = _norm(move.id)
    if move.category == MoveCategory.STATUS:
        if mid in SETUP_BOOSTS:
            for stat, amt in SETUP_BOOSTS[mid].items():
                actor.boosts[stat] = max(-6, min(6, actor.boosts.get(stat, 0) + amt))
        elif mid in RECOVERY_MOVES:
            actor.hp = min(1.0, actor.hp + 0.5)
        elif mid in HAZARD_MOVES:
            target.hazard_chip = min(0.25, target.hazard_chip + 0.125)
        elif move.status is not None and target.mon.status is None and not target.status_applied:
            target.status_applied = True
            target.hp = max(0.0, target.hp - 0.12)
            if _norm(str(move.status.name)) == "brn":
                target.boosts["atk"] = max(-6, target.boosts.get("atk", 0) - 1)
            elif _norm(str(move.status.name)) == "par":
                target.boosts["spe"] = max(-6, target.boosts.get("spe", 0) - 2)
        return
    dmg = damage_with_boosts(actor, target, move, battle)
    target.hp = max(0.0, target.hp - dmg)
    if move.recoil:
        actor.hp = max(0.0, actor.hp - dmg * move.recoil)
    if move.self_destruct:
        actor.hp = 0.0
    heal = getattr(move, "drain", 0) or 0
    if heal:
        actor.hp = min(1.0, actor.hp + dmg * heal)


def simulate_turn(state: SimState, my_move: Move | None, opp_move: Move | None, battle=None, my_tera: bool = False) -> SimState:
    s = state.clone()
    if my_tera:
        s.me.tera = True
    my_prio = my_move.priority if my_move else -7
    opp_prio = opp_move.priority if opp_move else -7
    if my_prio != opp_prio:
        i_first = my_prio > opp_prio
    else:
        i_first = effective_speed(s.me) >= effective_speed(s.opp)

    order = [("me", my_move), ("opp", opp_move)] if i_first else [("opp", opp_move), ("me", my_move)]
    for side_name, move in order:
        actor = s.me if side_name == "me" else s.opp
        target = s.opp if side_name == "me" else s.me
        if move is None or actor.hp <= 0:
            continue
        apply_move(actor, target, move, battle)
    return s
