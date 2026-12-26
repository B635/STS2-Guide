"""Analytic probability, scheduling and effect resolution helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Mapping, Optional, Sequence

if TYPE_CHECKING:
    from advisor.mechanics.profiles import CardProfile, RelicProfile

POISSON_TERMS = 12


def _poisson_at_least(rate: float, k: int) -> float:
    if k <= 0:
        return 1.0
    term = math.exp(-rate)
    below = term
    for n in range(1, k):
        term *= rate / n
        below += term
    return max(0.0, 1.0 - below)


def _expected_completions(rate: float, every: int) -> float:
    """E[floor(X / every)] for X ~ Poisson(rate)."""

    return sum(_poisson_at_least(rate, every * k) for k in range(1, POISSON_TERMS))


def _triggers_per_turn(mechanic: Mapping, rate: float, turns: float) -> float:
    """Expected firings per turn of an event mechanic seeing ``rate`` events."""

    every = max(1, int(mechanic.get("every") or 1))
    limit = mechanic.get("limit")
    if limit in {"once_per_turn", "once_per_melody_reset_index"}:
        return _poisson_at_least(rate, every)
    if limit == "once_per_combat":
        return _poisson_at_least(rate * turns, every) / turns
    if every == 1:
        return rate
    counter = mechanic.get("counter")
    if counter == "turn":
        return _expected_completions(rate, every)
    if counter == "run":
        # A count carried across fights completes at the long-run average.
        return rate / every
    return _expected_completions(rate * turns, every) / turns


def _schedule(mechanic: Mapping, turns: float) -> tuple[float, Optional[float]]:
    """(share of turns it fires on, persisting share of a one-off gain).

    The second value is set when the mechanic fires on fixed turns: a gain on
    turn t is held for the remaining ``turns - t + 1`` turns of the fight.
    """

    if mechanic.get("turns"):
        fired = [t for t in mechanic["turns"] if t <= turns]
        return len(fired) / turns, sum((turns - t + 1) / turns for t in fired)
    if mechanic.get("every_turns"):
        return 1.0 / float(mechanic["every_turns"]), None
    first = mechanic.get("turns_from") or (mechanic.get("condition") or {}).get("turn_at_least")
    if first:
        return max(0.0, turns - float(first) + 1.0) / turns, None
    return 1.0, None


def _poison_dealt(amount: float, turns: float) -> float:
    """Damage of one Poison application decaying by 1 per turn over a fight."""

    if amount <= turns:
        return amount * (amount + 1.0) / 2.0
    return turns * amount - turns * (turns - 1.0) / 2.0


def _upgrades_in_fight(cards: Sequence[CardProfile], relics: Sequence[RelicProfile]) -> bool:
    """Whether a card, a card it creates, a power it applies or a relic
    upgrades cards during a fight."""

    effects = [e for c in cards for e in c.effects] + [
        e for c in cards for g in c.generates for e in g.profile.effects
    ] + [
        m.get("effect") or {} for c in cards for use in c.powers for m in use.mechanics
    ] + [
        m.get("effect") or {} for relic in relics for m in relic.combat_mechanics
    ] + [
        m.get("effect") or {} for relic in relics for use in relic.powers for m in use.mechanics
    ]
    return any(e.get("kind") == "upgrade_cards" for e in effects)


def _expected_taken(count: float, mean: float) -> float:
    """E[min(count, X)] for X ~ Poisson(mean): cards an effect taking up to
    ``count`` matching cards finds, when ``mean`` match on average."""

    return sum(_poisson_at_least(mean, k) for k in range(1, int(count) + 1))


def _held_share(rate: float, turns: float, delay: float = 0.0) -> float:
    """Fight-average share of a pool converted at ``rate`` (share per turn).

    What is converted on one turn pays off from the next turn on, ``delay``
    turns later still: on turn t the share is min(1, rate * (t - 1 - delay)).
    Averaged over the fight (continuous in t); with no delay and no cap this
    is the usual half-built-up ``rate * (turns - 1) / 2``.
    """

    span = max(0.0, turns - 1.0)
    active = span - delay
    if rate <= 0 or active <= 0:
        return 0.0
    if rate * active <= 1.0:
        return rate * active * active / 2.0 / span
    return (active - 0.5 / rate) / span


def _has_zero_x_effect(card: CardProfile) -> bool:
    """Whether an X-cost card still yields value when played at X=0."""

    if card.powers:
        return True
    for generated in card.generates:
        if generated.count is not None and generated.count > 0:
            return True
    for effect in card.effects:
        if effect.get("hits_x"):
            continue
        if effect.get("per_x"):
            if float(effect.get("x_bonus") or 0.0) != 0.0:
                return True
            continue
        count_scale = effect.get("count_scale")
        if isinstance(count_scale, Mapping) and count_scale.get("per") == "x_value":
            base = float(count_scale.get("base") or 0.0) + (
                float(count_scale.get("base_upgrade") or 0.0) if card.upgraded else 0.0
            )
            if base > 0.0:
                return True
            continue
        return True
    return False


def _poisson_cost_states(base_c: float, delta: float, lam: float) -> list[tuple[float, float]]:
    """Discrete (probability, cost) distribution for cost = max(0, base_c + delta * K), K ~ Poisson(lam)."""

    if lam <= 1e-9 or delta == 0.0:
        return [(1.0, base_c)]
    if delta < 0.0 and base_c > 0.0:
        k_max = min(20, max(1, int(math.ceil(base_c / (-delta)))))
    else:
        k_max = min(20, max(6, int(math.ceil(lam + 4.0 * math.sqrt(lam) + 2.0))))
    states: list[tuple[float, float]] = []
    prob = math.exp(-lam)
    covered = 0.0
    for k in range(k_max):
        if prob > 0.0:
            states.append((prob, max(0.0, base_c + delta * k)))
            covered += prob
        prob *= lam / float(k + 1)
    tail = max(0.0, 1.0 - covered)
    if tail > 0.0:
        states.append((tail, max(0.0, base_c + delta * k_max)))
    return states or [(1.0, base_c)]


def _normal_loss(z: float) -> float:
    """Standard normal first-order loss function L(z) = E[max(0, Z - z)]."""

    if z >= 8.0:
        return 0.0
    if z <= -8.0:
        return -z
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    tail = 0.5 * math.erfc(z / math.sqrt(2.0))
    return max(0.0, phi - z * tail)


def _needs_resolution(effect: Mapping) -> bool:
    return (
        "scale" in effect or "hits_scale" in effect or "count_scale" in effect
        or "times_scale" in effect or "multiply_if" in effect or "filter" in effect
        or effect.get("kind") in {"upgrade_cards", "top_deck", "tutor", "add_keyword"}
        or bool(effect.get("condition"))
    )


def _only_kill_repeats(effect: Mapping) -> bool:
    return (
        effect.get("kind") == "damage"
        and (effect.get("hits_scale") or {}).get("per") == "enemies_killed_by_this_card"
        and not any(effect.get(key) for key in ("condition", "filter", "scale", "count_scale", "times_scale", "multiply_if"))
    )
