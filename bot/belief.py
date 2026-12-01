import json
import logging
import random
import time
import urllib.request
from pathlib import Path
from threading import Lock

from poke_env.battle import Pokemon

logger = logging.getLogger(__name__)

PRIMARY_URL = "https://data.pkmn.cc/randbats/stats/{format}.json"
FALLBACK_URL = "https://raw.githubusercontent.com/pkmn/randbats/main/data/stats/{format}.json"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
REFRESH_SECONDS = 3600


def _norm(name: str) -> str:
    return "".join(c for c in name.lower() if c.isalnum())


class RandbatsStatsService:
    def __init__(self, battle_format: str = "gen9randombattle"):
        self.battle_format = battle_format
        self._data: dict = {}
        self._fetched_at: float = 0.0
        self._lock = Lock()
        CACHE_DIR.mkdir(exist_ok=True)
        self._cache_file = CACHE_DIR / f"{battle_format}.stats.json"

    def get(self) -> dict:
        with self._lock:
            if not self._data or time.time() - self._fetched_at > REFRESH_SECONDS:
                self._refresh()
            return self._data

    def entry_for(self, species: str) -> dict | None:
        data = self.get()
        if species in data:
            return data[species]
        base = species.split("-")[0]
        for name, entry in data.items():
            if name == base or name.startswith(species) or species.startswith(name):
                return entry
        return None

    def _refresh(self) -> None:
        for url_template in (PRIMARY_URL, FALLBACK_URL):
            url = url_template.format(format=self.battle_format)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "showdown-bot/0.2"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    self._data = json.loads(resp.read().decode())
                self._fetched_at = time.time()
                self._cache_file.write_text(json.dumps(self._data))
                logger.info("Loaded frequency stats for %d species from %s", len(self._data), url)
                return
            except Exception as exc:
                logger.warning("Stats fetch failed from %s: %s", url, exc)
        if self._cache_file.exists():
            self._data = json.loads(self._cache_file.read_text())
            self._fetched_at = time.time()
        elif not self._data:
            raise RuntimeError("No randbats stats available from network or cache")


class SampledSet:
    __slots__ = ("moves", "item", "ability", "tera_type", "level", "role")

    def __init__(self, moves, item, ability, tera_type, level, role):
        self.moves = moves
        self.item = item
        self.ability = ability
        self.tera_type = tera_type
        self.level = level
        self.role = role


class BeliefState:
    def __init__(self, stats_service: RandbatsStatsService):
        self.stats = stats_service

    def role_posterior(self, mon: Pokemon) -> dict:
        entry = self.stats.entry_for(mon.species) or self.stats.entry_for(mon.base_species)
        if not entry or "roles" not in entry:
            return {}

        revealed_moves = {_norm(m.entry.get("name", mid)) for mid, m in mon.moves.items()}
        revealed_item = _norm(mon.item) if mon.item and mon.item != "unknown_item" else None
        revealed_ability = _norm(mon.ability) if mon.ability else None
        revealed_tera = mon.tera_type if mon.is_terastallized else None

        posterior = {}
        for role_name, role in entry["roles"].items():
            p = role.get("weight", 1.0)
            move_freqs = {_norm(k): v for k, v in role.get("moves", {}).items()}
            item_freqs = {_norm(k): v for k, v in role.get("items", {}).items()}
            ability_freqs = {_norm(k): v for k, v in role.get("abilities", {}).items()}
            tera_freqs = role.get("teraTypes", {})

            for mv in revealed_moves:
                p *= move_freqs.get(mv, 0.0)
            if revealed_item and item_freqs:
                p *= item_freqs.get(revealed_item, 0.0)
            if revealed_ability and ability_freqs:
                p *= ability_freqs.get(revealed_ability, 0.0)
            if revealed_tera is not None and tera_freqs:
                p *= max(
                    (v for k, v in tera_freqs.items() if _norm(k) == _norm(revealed_tera.name.title())),
                    default=0.0,
                )
            if p > 0:
                posterior[role_name] = p

        total = sum(posterior.values())
        if total == 0:
            weights = {r: role.get("weight", 1.0) for r, role in entry["roles"].items()}
            total = sum(weights.values())
            return {r: w / total for r, w in weights.items()}
        return {r: p / total for r, p in posterior.items()}

    def move_probabilities(self, mon: Pokemon) -> dict:
        entry = self.stats.entry_for(mon.species) or self.stats.entry_for(mon.base_species)
        if not entry:
            return {}
        posterior = self.role_posterior(mon)
        revealed = {_norm(m.entry.get("name", mid)) for mid, m in mon.moves.items()}
        probs: dict = {}
        for role_name, p_role in posterior.items():
            role = entry["roles"][role_name]
            for move, freq in role.get("moves", {}).items():
                if _norm(move) in revealed:
                    probs[move] = 1.0
                else:
                    probs[move] = probs.get(move, 0.0) + p_role * min(freq, 1.0)
        return probs

    def sample_sets(self, mon: Pokemon, k: int = 4, rng: random.Random | None = None) -> list:
        rng = rng or random
        entry = self.stats.entry_for(mon.species) or self.stats.entry_for(mon.base_species)
        if not entry:
            revealed = [m.entry.get("name", mid) for mid, m in mon.moves.items()]
            return [SampledSet(revealed, mon.item, mon.ability, mon.tera_type, mon.level or 80, None)]

        posterior = self.role_posterior(mon)
        if not posterior:
            revealed = [m.entry.get("name", mid) for mid, m in mon.moves.items()]
            return [SampledSet(revealed, mon.item, mon.ability, mon.tera_type, mon.level or 80, None)]

        roles, weights = zip(*posterior.items())
        revealed = [m.entry.get("name", mid) for mid, m in mon.moves.items()]
        revealed_norm = {_norm(m) for m in revealed}
        samples = []
        for _ in range(k):
            role_name = rng.choices(roles, weights=weights)[0]
            role = entry["roles"][role_name]
            moves = list(revealed)
            candidates = [(m, f) for m, f in role.get("moves", {}).items() if _norm(m) not in revealed_norm]
            while len(moves) < 4 and candidates:
                names, freqs = zip(*candidates)
                pick = rng.choices(names, weights=freqs)[0]
                moves.append(pick)
                candidates = [(m, f) for m, f in candidates if m != pick]

            def draw(freqs_dict, revealed_value):
                if revealed_value:
                    return revealed_value
                if not freqs_dict:
                    return None
                ks, vs = zip(*freqs_dict.items())
                return rng.choices(ks, weights=vs)[0]

            item = draw(role.get("items", {}), mon.item if mon.item and mon.item != "unknown_item" else None)
            ability = draw(role.get("abilities", {}), mon.ability)
            tera = draw(role.get("teraTypes", {}), mon.tera_type.name.title() if mon.is_terastallized and mon.tera_type else None)
            samples.append(SampledSet(moves, item, ability, tera, entry.get("level", mon.level or 80), role_name))
        return samples
