"""Advisor mode: watch battles you play in the browser and print the bot's advice.

The advisor logs into Showdown with the *same account* you are playing on in
your browser. Showdown mirrors every battle message -- including the private
``|request|`` payload that describes your team, moves, and forced switches --
to all connections of an account, so the advisor sees exactly what your battle
client sees, live, with no screen capture. It runs the normal decision engine
each time the server asks for a choice, prints the recommendation to the
console, and never submits a move itself; you stay in control in the browser.
"""

import logging
from collections.abc import Awaitable

import orjson

from poke_env.battle import AbstractBattle, Move, Pokemon

from .damage import stat_of

logger = logging.getLogger(__name__)


def _pretty_move(move: Move) -> str:
    return move.entry.get("name", move.id)


def _pretty_mon(mon: Pokemon) -> str:
    return mon.base_species.capitalize() if mon.base_species else mon.species


def _describe_order(order) -> str:
    target = getattr(order, "order", None)
    if isinstance(target, Move):
        text = f"use {_pretty_move(target)}"
        if getattr(order, "terastallize", False):
            text = f"TERASTALLIZE and {text}"
        return text
    if isinstance(target, Pokemon):
        return f"switch to {_pretty_mon(target)}"
    return getattr(order, "message", str(order))


class AdvisorMixin:
    """Mixin over any Player subclass that prints advice instead of acting."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_advised_key = None
        original_handler = self.ps_client._handle_message

        async def handler(message: str):
            await self._join_ongoing_battles(message)
            await original_handler(message)

        self.ps_client._handle_message = handler

    async def _join_ongoing_battles(self, message: str):
        """Join battles already in progress when we log in mid-battle.

        ``|updatesearch|`` lists the account's ongoing games; new connections
        are not auto-joined to rooms that started before they connected.
        """
        for line in message.split("\n"):
            if not line.startswith("|updatesearch|"):
                continue
            try:
                games = orjson.loads(line[len("|updatesearch|"):]).get("games") or {}
            except Exception:
                continue
            for tag in games:
                if (
                    tag.startswith("battle-")
                    and tag.split("-")[1] == self._format
                    and tag not in self._battles
                ):
                    logger.info("Joining ongoing battle %s", tag)
                    await self.ps_client.send_message(f"/join {tag}")

    async def _handle_battle_request(self, battle: AbstractBattle, maybe_default_order: bool = False):
        if battle._wait:
            self._waiting.set()
            return

        rqid = (battle.last_request or {}).get("rqid")
        key = (battle.battle_tag, battle.turn, rqid)
        if rqid is not None and key == self._last_advised_key:
            return
        self._last_advised_key = key

        if battle.teampreview:
            print(f"\n[{battle.battle_tag}] Team preview -- pick your lead in the browser.", flush=True)
            return

        try:
            choice = self.choose_move(battle)
            if isinstance(choice, Awaitable):
                choice = await choice
        except Exception:
            logger.exception("Failed to compute advice for %s turn %s", battle.battle_tag, battle.turn)
            return

        print(self._render_advice(battle, choice), flush=True)

    def _render_advice(self, battle: AbstractBattle, choice) -> str:
        lines = ["", "=" * 62]
        lines.append(f"{battle.battle_tag}  |  Turn {battle.turn}")

        me = battle.active_pokemon
        opp = battle.opponent_active_pokemon
        threat = None
        i_am_faster = False
        if me is not None and opp is not None:
            try:
                threat = self._incoming_threat(battle, me, opp)
            except Exception:
                threat = None
            i_am_faster = stat_of(me, "spe") > stat_of(opp, "spe")
            speed_note = "you are faster" if i_am_faster else "opponent likely faster"
            situation = (
                f"You: {_pretty_mon(me)} {me.current_hp_fraction:.0%} hp  vs  "
                f"Opp: {_pretty_mon(opp)} {opp.current_hp_fraction:.0%} hp  ({speed_note})"
            )
            if threat is not None:
                situation += f"  |  est. incoming damage: {threat:.0%}"
            lines.append(situation)

        if battle.force_switch:
            lines.append("You must switch this turn.")

        lines.append(f">>> RECOMMENDED: {_describe_order(choice).upper()}")

        if me is not None and opp is not None and threat is not None:
            if battle.available_moves and not battle.force_switch:
                scored = sorted(
                    ((self._score_move(battle, me, opp, m, threat, i_am_faster), m) for m in battle.available_moves),
                    key=lambda pair: pair[0],
                    reverse=True,
                )
                lines.append("Move scores:")
                for score, move in scored:
                    lines.append(f"    {_pretty_move(move):<20} {score:+.2f}")
            if battle.available_switches:
                ranked = sorted(
                    ((self._matchup_score(battle, c, opp), c) for c in battle.available_switches),
                    key=lambda pair: pair[0],
                    reverse=True,
                )
                lines.append("Switch options:")
                for score, mon in ranked:
                    lines.append(f"    {_pretty_mon(mon):<20} {score:+.2f}  ({mon.current_hp_fraction:.0%} hp)")

        lines.append("=" * 62)
        return "\n".join(lines)


def make_advisor(base_cls):
    """Build an advisor class on top of any Player subclass."""
    return type(f"Advisor{base_cls.__name__}", (AdvisorMixin, base_cls), {})
