import json
import logging
import os
import urllib.request

from poke_env.battle import Battle

logger = logging.getLogger(__name__)

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-sonnet-4-6"


class LLMStrategist:
    def __init__(self, model: str = MODEL, max_tokens: int = 400):
        self.api_key = os.environ.get("ANTHROPIC_API_KEY")
        self.model = model
        self.max_tokens = max_tokens
        self.enabled = bool(self.api_key)
        if not self.enabled:
            logger.info("LLMStrategist disabled: no ANTHROPIC_API_KEY set")

    def _call(self, system: str, user: str) -> str | None:
        if not self.enabled:
            return None
        body = json.dumps(
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            }
        ).encode()
        req = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = json.loads(resp.read().decode())
            return "".join(block.get("text", "") for block in data.get("content", []))
        except Exception as exc:
            logger.warning("LLM call failed: %s", exc)
            return None

    def describe_state(self, battle: Battle, threat: float, candidate_moves: list) -> str:
        me = battle.active_pokemon
        opp = battle.opponent_active_pokemon
        my_team = [f"{p.species} {p.current_hp_fraction:.0%}" for p in battle.team.values() if not p.fainted]
        opp_team = [f"{p.species} {p.current_hp_fraction:.0%}" for p in battle.opponent_team.values() if not p.fainted]
        return (
            f"Turn {battle.turn}. My active: {me.species} at {me.current_hp_fraction:.0%} HP. "
            f"Opponent active: {opp.species} at {opp.current_hp_fraction:.0%} HP. "
            f"My remaining team: {my_team}. Known opponent team: {opp_team}. "
            f"Estimated worst incoming damage: {threat:.0%} of my HP. "
            f"My legal moves: {[m.id for m in candidate_moves]}. "
            f"My switches: {[p.species for p in battle.available_switches]}."
        )

    def pick_action(self, battle: Battle, threat: float) -> str | None:
        system = (
            "You are a competitive Pokemon gen9randombattle expert. Given a battle state, reply with ONLY a JSON "
            'object: {"action": "move" or "switch", "target": "<move id or species>", "reason": "<one sentence>"}. '
            "Think about win conditions, not just this turn."
        )
        user = self.describe_state(battle, threat, battle.available_moves)
        raw = self._call(system, user)
        if raw is None:
            return None
        try:
            cleaned = raw.replace("```json", "").replace("```", "").strip()
            return json.loads(cleaned)
        except Exception:
            logger.warning("Unparseable LLM reply: %s", raw[:120])
            return None

    def post_battle_report(self, battle: Battle) -> str | None:
        outcome = "won" if battle.won else "lost"
        summary = (
            f"I {outcome} a gen9randombattle in {battle.turn} turns. "
            f"My team: {[p.species for p in battle.team.values()]}. "
            f"Opponent team seen: {[p.species for p in battle.opponent_team.values()]}. "
            "Give me the two most likely strategic mistakes to look for in a game like this, briefly."
        )
        return self._call("You are a competitive Pokemon coach. Be brief and concrete.", summary)


class LLMHybridMixin:
    def _llm_override(self, battle: Battle, threat: float, heuristic_order):
        strategist = getattr(self, "strategist", None)
        if strategist is None or not strategist.enabled:
            return heuristic_order
        pivotal = (
            sum(1 for p in battle.team.values() if not p.fainted) <= 2
            or threat >= battle.active_pokemon.current_hp_fraction
        )
        if not pivotal:
            return heuristic_order
        decision = strategist.pick_action(battle, threat)
        if not decision:
            return heuristic_order
        target = str(decision.get("target", "")).lower().replace(" ", "")
        if decision.get("action") == "move":
            for m in battle.available_moves:
                if m.id == target:
                    return self.create_order(m)
        elif decision.get("action") == "switch":
            for p in battle.available_switches:
                if p.species.lower().replace(" ", "") == target:
                    return self.create_order(p)
        return heuristic_order
