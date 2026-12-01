import json
import logging
import time
import urllib.request
from pathlib import Path
from threading import Lock

logger = logging.getLogger(__name__)

PRIMARY_URL = "https://data.pkmn.cc/randbats/{format}.json"
FALLBACK_URL = "https://raw.githubusercontent.com/pkmn/randbats/main/data/{format}.json"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
REFRESH_SECONDS = 3600


class RandbatsDataService:
    def __init__(self, battle_format: str = "gen9randombattle"):
        self.battle_format = battle_format
        self._data: dict = {}
        self._fetched_at: float = 0.0
        self._lock = Lock()
        CACHE_DIR.mkdir(exist_ok=True)
        self._cache_file = CACHE_DIR / f"{battle_format}.json"

    def get(self) -> dict:
        with self._lock:
            if not self._data or time.time() - self._fetched_at > REFRESH_SECONDS:
                self._refresh()
            return self._data

    def sets_for(self, species: str) -> dict | None:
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
                req = urllib.request.Request(url, headers={"User-Agent": "showdown-bot/0.1"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    self._data = json.loads(resp.read().decode())
                self._fetched_at = time.time()
                self._cache_file.write_text(json.dumps(self._data))
                logger.info("Loaded %d species sets from %s", len(self._data), url)
                return
            except Exception as exc:
                logger.warning("Fetch failed from %s: %s", url, exc)
        if self._cache_file.exists():
            self._data = json.loads(self._cache_file.read_text())
            self._fetched_at = time.time()
            logger.warning("Using stale cached set data (%d species)", len(self._data))
        elif not self._data:
            raise RuntimeError("No randbats data available from network or cache")
