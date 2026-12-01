import json
import logging
import time
import urllib.request
from datetime import date, timedelta
from pathlib import Path
from threading import Lock

logger = logging.getLogger(__name__)

PKMN_URL = "https://data.pkmn.cc/stats/{format}.json"
SMOGON_CHAOS_URL = "https://www.smogon.com/stats/{month}/chaos/{format}-{cutoff}.json"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
REFRESH_SECONDS = 24 * 3600


class UsageStatsService:
    def __init__(self, battle_format: str = "gen9ou", cutoff: int = 1695):
        self.battle_format = battle_format
        self.cutoff = cutoff
        self._data: dict = {}
        self._fetched_at: float = 0.0
        self._lock = Lock()
        CACHE_DIR.mkdir(exist_ok=True)
        self._cache_file = CACHE_DIR / f"{battle_format}.usage.json"

    def get(self) -> dict:
        with self._lock:
            if not self._data or time.time() - self._fetched_at > REFRESH_SECONDS:
                self._refresh()
            return self._data

    def _candidate_urls(self) -> list:
        urls = [PKMN_URL.format(format=self.battle_format)]
        today = date.today().replace(day=1)
        for months_back in (1, 2):
            month = today
            for _ in range(months_back):
                month = (month - timedelta(days=1)).replace(day=1)
            urls.append(
                SMOGON_CHAOS_URL.format(
                    month=month.strftime("%Y-%m"),
                    format=self.battle_format,
                    cutoff=self.cutoff,
                )
            )
        return urls

    def _refresh(self) -> None:
        for url in self._candidate_urls():
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "showdown-bot/0.4"})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    raw = json.loads(resp.read().decode())
                self._data = raw.get("data", raw)
                self._fetched_at = time.time()
                self._cache_file.write_text(json.dumps(self._data))
                logger.info("Loaded usage stats for %d species from %s", len(self._data), url)
                return
            except Exception as exc:
                logger.warning("Usage stats fetch failed from %s: %s", url, exc)
        if self._cache_file.exists():
            self._data = json.loads(self._cache_file.read_text())
            self._fetched_at = time.time()
        elif not self._data:
            raise RuntimeError("No usage stats available from network or cache")

    def entry_for(self, species: str) -> dict | None:
        data = self.get()
        if species in data:
            return data[species]
        key = species.replace("-", " ").title().replace(" ", "-")
        return data.get(key)

    @staticmethod
    def _top(freqs: dict, n: int) -> dict:
        total = sum(freqs.values()) or 1.0
        ranked = sorted(freqs.items(), key=lambda kv: kv[1], reverse=True)[:n]
        return {k: v / total for k, v in ranked}

    def move_priors(self, species: str, n: int = 8) -> dict:
        entry = self.entry_for(species)
        if not entry:
            return {}
        return self._top(entry.get("Moves", entry.get("moves", {})), n)

    def item_priors(self, species: str, n: int = 5) -> dict:
        entry = self.entry_for(species)
        if not entry:
            return {}
        return self._top(entry.get("Items", entry.get("items", {})), n)

    def ability_priors(self, species: str, n: int = 3) -> dict:
        entry = self.entry_for(species)
        if not entry:
            return {}
        return self._top(entry.get("Abilities", entry.get("abilities", {})), n)
