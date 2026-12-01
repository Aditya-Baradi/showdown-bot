from dataclasses import dataclass, field

from poke_env.battle import Pokemon

from .data_service import RandbatsDataService


def _norm(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


@dataclass
class OpponentProfile:
    species: str
    level: int = 100
    candidate_roles: dict = field(default_factory=dict)
    possible_moves: set = field(default_factory=set)
    possible_items: set = field(default_factory=set)
    possible_tera: set = field(default_factory=set)


class OpponentKnowledge:
    def __init__(self, data_service: RandbatsDataService):
        self.data = data_service

    def profile(self, mon: Pokemon) -> OpponentProfile:
        entry = self.data.sets_for(mon.species) or self.data.sets_for(mon.base_species)
        if entry is None:
            return OpponentProfile(species=mon.species, level=mon.level or 100)

        revealed_moves = {_norm(m.entry.get("name", mid)) for mid, m in mon.moves.items()}
        revealed_item = _norm(mon.item) if mon.item and mon.item not in ("unknown_item",) else None
        revealed_ability = _norm(mon.ability) if mon.ability else None

        roles = entry.get("roles", {})
        surviving = {}
        for role_name, role in roles.items():
            role_moves = {_norm(m) for m in role.get("moves", [])}
            role_items = {_norm(i) for i in role.get("items", entry.get("items", []))}
            role_abilities = {_norm(a) for a in role.get("abilities", entry.get("abilities", []))}
            if revealed_moves and not revealed_moves.issubset(role_moves):
                continue
            if revealed_item and role_items and revealed_item not in role_items:
                continue
            if revealed_ability and role_abilities and revealed_ability not in role_abilities:
                continue
            surviving[role_name] = role
        if not surviving:
            surviving = roles

        prof = OpponentProfile(
            species=mon.species,
            level=entry.get("level", mon.level or 100),
            candidate_roles=surviving,
        )
        for role in surviving.values():
            prof.possible_moves.update(role.get("moves", []))
            prof.possible_items.update(role.get("items", entry.get("items", [])))
            prof.possible_tera.update(role.get("teraTypes", []))
        return prof
