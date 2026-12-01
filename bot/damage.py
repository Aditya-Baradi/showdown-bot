from poke_env.battle import Battle, Move, MoveCategory, Pokemon, SideCondition, Status, Weather

RANDBATS_IV = 31
RANDBATS_EV = 85


def estimated_stat(base: int, level: int, is_hp: bool = False) -> int:
    core = (2 * base + RANDBATS_IV + RANDBATS_EV // 4) * level // 100
    if is_hp:
        return core + level + 10
    return core + 5


def stat_of(mon: Pokemon, stat: str) -> float:
    if mon.stats and mon.stats.get(stat):
        value = mon.stats[stat]
    else:
        value = estimated_stat(mon.base_stats[stat], mon.level or 80, is_hp=(stat == "hp"))
    boost = mon.boosts.get(stat, 0) if stat != "hp" else 0
    if boost > 0:
        value *= (2 + boost) / 2
    elif boost < 0:
        value *= 2 / (2 - boost)
    return value


def max_hp_of(mon: Pokemon) -> int:
    if mon.max_hp and mon.max_hp > 100:
        return mon.max_hp
    return estimated_stat(mon.base_stats["hp"], mon.level or 80, is_hp=True)


def expected_damage_fraction(
    attacker: Pokemon,
    defender: Pokemon,
    move: Move,
    battle: Battle | None = None,
    defender_side_conditions: set | None = None,
) -> float:
    if move.category == MoveCategory.STATUS or move.base_power == 0:
        return 0.0

    type_mult = defender.damage_multiplier(move)
    if type_mult == 0:
        return 0.0

    if move.category == MoveCategory.PHYSICAL:
        atk = stat_of(attacker, "atk")
        dfn = stat_of(defender, "def")
    else:
        atk = stat_of(attacker, "spa")
        dfn = stat_of(defender, "spd")

    level = attacker.level or 80
    base = ((2 * level / 5 + 2) * move.base_power * atk / dfn) / 50 + 2

    modifier = type_mult
    if move.type in attacker.types:
        modifier *= 2.0 if (attacker.is_terastallized and attacker.tera_type == move.type) else 1.5

    if attacker.status == Status.BRN and move.category == MoveCategory.PHYSICAL:
        modifier *= 0.5

    if battle is not None:
        weather = set(battle.weather.keys())
        if Weather.SUNNYDAY in weather:
            if move.type.name == "FIRE":
                modifier *= 1.5
            elif move.type.name == "WATER":
                modifier *= 0.5
        if Weather.RAINDANCE in weather:
            if move.type.name == "WATER":
                modifier *= 1.5
            elif move.type.name == "FIRE":
                modifier *= 0.5

    conditions = defender_side_conditions or set()
    if move.category == MoveCategory.PHYSICAL and (
        SideCondition.REFLECT in conditions or SideCondition.AURORA_VEIL in conditions
    ):
        modifier *= 0.5
    if move.category == MoveCategory.SPECIAL and (
        SideCondition.LIGHT_SCREEN in conditions or SideCondition.AURORA_VEIL in conditions
    ):
        modifier *= 0.5

    hits = move.expected_hits or 1
    accuracy = move.accuracy if isinstance(move.accuracy, (int, float)) and move.accuracy <= 1 else 1.0
    if isinstance(move.accuracy, (int, float)) and move.accuracy > 1:
        accuracy = move.accuracy / 100

    damage = base * modifier * 0.925 * hits * accuracy
    return min(damage / max_hp_of(defender), 1.0)
