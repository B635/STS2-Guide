"""Per-turn capability engine for deck fitness (scoring v2).

Turns assembly-verified card, relic and power facts (docs/dev/mechanic-facts.md)
into expected per-turn capabilities. Everything is an analytic expectation:

* each card is drawn at ``drawn / deck size`` per turn and played as far as
  energy allows; self-exhausting and Power cards at most once per fight; an
  X-cost card spends the energy the rest of the turn leaves over;
* an event-triggered mechanic fires at the event's per-turn rate, reduced by
  its ``every``/``counter``/``limit`` rules (Poisson counts) and multiplied by
  the probability of its condition;
* draw and energy produced by effects feed back into what is played, solved
  by a fixed number of passes;
* a card upgraded during a fight plays as its upgraded profile for the
  share of its draws that come after the upgrade.

Anything the engine cannot convert is returned as an explicit gap and adds
nothing. Unknown keys, values or filters make the whole mechanic unsupported:
an ignored restriction would credit cards it does not apply to.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

# Preserve the original import surface, including private helpers used by simulations and tests.
from advisor.mechanics.helpers import (
    POISSON_TERMS,
    _expected_completions,
    _expected_taken,
    _has_zero_x_effect,
    _held_share,
    _needs_resolution,
    _only_kill_repeats,
    _poison_dealt,
    _poisson_at_least,
    _poisson_cost_states,
    _schedule,
    _triggers_per_turn,
    _upgrades_in_fight,
)
from advisor.mechanics.profiles import (
    CardProfile,
    Generated,
    PowerUse,
    RelicProfile,
    Situation,
    _amount,
    _choice_branch,
    _cost_rule,
    _enemy_strength_down,
    _filtered_draw_to_hand,
    _generated,
    _keeps_exhausted_damage,
    _mechanic_cards,
    _move_as_draw,
    _move_to_draw_top,
    _move_to_hand,
    _next_turn_once,
    _resolve_stacks,
    _returns_after_play,
    _transformed,
    _upgrade_branch,
    adjust_added_card,
    card_profile,
    enchant,
    power_use,
    relic_profile,
)
from advisor.mechanics.schema import (
    ADD_CARD_DESTINATIONS,
    ADD_CARD_KEYS,
    AMOUNT_FROM_KINDS,
    ATTACK_FILTER_KEYS,
    CARD_FILTER_KEYS,
    CARD_SET_EFFECTS,
    COUNTERS,
    DAMAGE_TARGETS,
    EFFECT_CONDITIONS,
    EFFECT_KEYS,
    ENEMY_POWERS,
    LIMITS,
    MECHANIC_KEYS,
    MELODY_TAGS,
    MODELED_KEYWORDS,
    MODIFIER_FIELDS,
    MOVE_TO_HAND_KEYS,
    NEXT_TURN_DROP,
    NEXT_TURN_MARKS,
    NOT_UPGRADABLE_TYPES,
    NUMERIC_EFFECT_KEYS,
    ORB_TYPES,
    POWER_DURATIONS,
    POWER_EFFECT_KEYS,
    RUN_ONLY_WHEN,
    SCALE_SOURCES,
    SCHEDULE_KEYS,
    SELF_ONLY_EFFECTS,
    SELF_POWERS,
    SUPPORTED_CONDITIONS,
    SUPPORTED_EFFECTS,
    SUPPORTED_WHEN,
    TRANSFORM_KEYS,
    TYPED_COUNT_SOURCES,
    UPGRADE_SCOPES,
    VALUE_TEXT_KEYS,
    _card_set_unsupported,
    _filter_unsupported,
    _is_unpowered_damage,
    _unknowable,
    effect_text_only,
    effect_unsupported,
    unsupported_reason,
)

FEEDBACK_PASSES = 3


@dataclass
class _Totals:
    single: float = 0.0
    all: float = 0.0
    random: float = 0.0
    unpowered_single: float = 0.0
    unpowered_all: float = 0.0
    unpowered_random: float = 0.0
    block: float = 0.0
    unpowered_block: float = 0.0
    draw: float = 0.0
    replaced: float = 0.0   # cards shuffled back: reduce net draw, keep draw events
    shuffles: float = 0.0
    energy: float = 0.0
    stars: float = 0.0
    star_gains: float = 0.0
    star_payments: float = 0.0
    stars_spent: float = 0.0
    heal: float = 0.0
    hp_loss: float = 0.0
    strength_flat: float = 0.0
    strength_rate: float = 0.0
    dexterity_flat: float = 0.0
    dexterity_rate: float = 0.0
    vigor: float = 0.0
    aim: float = 0.0               # Fool Aim (next powered arrow attack, per hit)
    stretch: float = 0.0           # Fool Stretch (next powered block card, per block instance)
    dislike_you: float = 0.0       # Fool DislikeYou enemy debuff (+1%/stack on arrow damage)
    arrow_slots: float = 0.0       # extra combat arrow slots (Quiver)
    dislodges: float = 0.0         # explicit dislodge_arrow returns per turn
    owner_hits: float = 0.0
    non_arrow_hits: float = 0.0
    pet_hits: float = 0.0
    arrow_damage: float = 0.0      # powered arrow base damage per turn (for DislikeYou)
    arrow_aim_hits: float = 0.0    # resolved arrow hits * aim_multiplier per turn (for Aim)
    max_turn_extra: float = 0.0    # flexible single-turn peak energy gain (support bound)
    max_turn_loss: float = 0.0     # flexible single-turn peak energy loss
    fixed_turn_energy: Dict[int, float] = field(default_factory=dict)  # net energy on fixed turns (1, 2, 3...)
    vulnerable: float = 0.0
    weak: float = 0.0
    poison_single: float = 0.0
    poison_all: float = 0.0
    exhausts: float = 0.0
    ethereal_exhausts: float = 0.0
    discards: float = 0.0
    chosen_discards: float = 0.0    # the player picks which card (Sly first)
    block_events: float = 0.0
    self_damage_events: float = 0.0
    temp_strength: float = 0.0
    focus_flat: float = 0.0
    focus_rate: float = 0.0
    channels: Dict[str, float] = field(default_factory=dict)
    orb_passives: Dict[str, float] = field(default_factory=dict)
    evokes: float = 0.0
    evoke_consumes: float = 0.0
    slot_gain: float = 0.0
    orb_single: float = 0.0
    orb_all: float = 0.0
    orb_random: float = 0.0
    osty_single: float = 0.0
    osty_all: float = 0.0
    osty_random: float = 0.0
    summoned: float = 0.0          # Osty HP summoned per turn
    summon_events: float = 0.0
    osty_kills: float = 0.0
    doom_single: float = 0.0
    doom_all: float = 0.0
    weaken_turn: float = 0.0       # enemy attack instances softened this turn
    forged: float = 0.0            # Sovereign Blade damage forged per turn
    generated: Dict[int, float] = field(default_factory=dict)   # mechanic-made copies per turn
    forge_events: float = 0.0
    orbs_held: float = 0.0
    orb_kinds: float = 0.0
    weaken_rate: float = 0.0       # permanent enemy Strength loss gained per turn
    status_exhausts: float = 0.0   # Status cards exhausted per turn (out of the piles)
    # In-fight upgrades, in upgradable card instances: held for the whole
    # fight (combat start, opening hand), per turn usable from the next turn,
    # per turn sent to the discard pile (usable after it is reshuffled).
    upgraded_held: float = 0.0
    upgrades: float = 0.0
    upgrades_discard: float = 0.0
    enemy_power_applied: Dict[str, float] = field(default_factory=dict)
    enemy_debuff_applied: float = 0.0
    enemy_temp_debuff_applied: float = 0.0
    event_enemy_power_applied: Dict[str, float] = field(default_factory=dict)
    event_enemy_debuff_applied: float = 0.0
    event_enemy_temp_debuff_applied: float = 0.0
    gaps: List[str] = field(default_factory=list)


_MISSING = object()
_DUP_OWNER = object()


class _Engine:
    def __init__(
        self,
        cards: Sequence[Optional[CardProfile]],
        relics: Sequence[RelicProfile],
        situation: Situation,
        params: Mapping,
    ):
        self.known = [card for card in cards if card is not None]
        self.size = max(1, len(cards))
        # In-fight upgrades: an upgradable deck card's upgraded profile is a
        # virtual card taking the upgraded share of its draws (``run``).
        self.upgradable = [
            c for c in self.known if c.upgraded_profile is not None
        ] if _upgrades_in_fight(self.known, relics) else []
        # Unknown cards take a deck slot and may take a random upgrade too:
        # counted as targets that gain nothing from it.
        self.upgrade_pool = float(len(self.upgradable) + len(cards) - len(self.known))
        self.upgraded_base = {id(c.upgraded_profile): c for c in self.upgradable}
        upgraded = list({id(c.upgraded_profile): c.upgraded_profile for c in self.upgradable}.values())
        owners = [*self.known, *upgraded]
        # Generated cards are extra card instances whose play rate follows
        # their source's plays (previous pass); kept stable for ``id`` keys.
        self.sources = [(c, g) for c in owners for g in c.generates]
        self.virtual = list({id(g.profile): g.profile for _, g in self.sources}.values())
        # ForgeCmd: with no Sovereign Blade in combat the first forge creates
        # one in hand; it has Retain, so once made it is there every turn.
        blade = situation.sovereign_blade
        self.blade = blade if blade is not None and not any(
            c.card_id == blade.card_id for c in self.known
        ) else None
        if self.blade is not None:
            self.virtual.append(self.blade)
        self.forge_bonus = 0.0
        self.mechanic_made: Dict[int, tuple] = {}
        mechanic_sources = (
            [m for relic in relics for m in relic.mechanics]
            + [m for relic in relics for use in relic.powers for m in use.mechanics]
            + [m for card in owners for use in card.powers for m in use.mechanics]
        )
        for mechanic in mechanic_sources:
            effect = mechanic.get("effect") or {}
            if effect.get("kind") == "generate":
                profile = effect["profile"]
                if id(profile) not in self.mechanic_made:
                    self.mechanic_made[id(profile)] = (profile, effect["destination"])
                    self.virtual.append(profile)
        self.virtual.extend(upgraded)
        self.cards = [*self.known, *self.virtual]
        self.power_cards = [card for card in self.cards if card.powers]
        # Copies share one profile: (profile, number of copies), for sums
        # that are linear in the copies.
        grouped: Dict[int, list] = {}
        for card in self.cards:
            grouped.setdefault(id(card), [card, 0])[1] += 1
        self.entries = [(key, card, float(count)) for key, (card, count) in grouped.items()]
        self.copies = [(card, count) for _, card, count in self.entries]
        self.draw_rates = [(key, card.once_per_fight) for key, card, _ in self.entries]
        self.penalties = [(key, c, n) for key, c, n in self.entries if c.held_hp_loss or c.draw_energy_loss]
        self.placed_in_hand = {
            id(g.profile) for _, g in self.sources if g.destination == "hand"
        } | {key for key, (_, dest) in self.mechanic_made.items() if dest == "hand"}
        self.innate = [card for card in self.known if card.innate]
        self.returning = list({
            id(card): card for card in self.known if card.returns and not card.once_per_fight
        }.values())
        self.needs_estimates = (
            any(card.needs_estimates for card, _ in self.copies)
            or any(generated.targets is not None for _, generated in self.sources)
            or any((mechanic.get("effect") or {}).get("kind") == "upgrade_cards" for mechanic in mechanic_sources)
        )
        self.arrow_cards = [(key, count) for key, card, count in self.entries if card.shoots_arrow]
        self.star_cards = [(key, card, count, card.star_cost) for key, card, count in self.entries if card.star_cost]
        self.sly_cards = [(key, card, count) for key, card, count in self.entries if card.sly]
        self.upgraded_base_copies = {
            id(c.upgraded_profile): float(grouped[id(c)][1])
            for c in self.upgradable
        }
        self.retained_costs = [(key, count) for key, card, count in self.entries
                               if card.retain and card.cost is not None and not card.x_cost]
        self.melody_cards = {
            tag: [(key, count) for key, card, count in self.entries if tag in card.tags]
            for tag in MELODY_TAGS
        }
        # Cards that exhaust every Status card in combat (Flak Cannon).
        self.status_clearers = {
            id(c) for c in self.cards if any(
                e.get("kind") == "exhaust_other" and e.get("choice") == "all"
                and (e.get("filter") or {}).get("card_type") == "Status"
                for e in c.effects
            )
        }
        self.status_pool = 0.0          # Status cards of a whole fight (``_estimate``)
        self.status_clear_plays = 0.0   # plays per turn of the cards above
        self.pass_size = float(self.size)   # deck plus piled copies (this pass)
        self.pass_drawn = 0.0               # cards drawn per turn (this pass)
        self.played = 0.0
        self.no_draw = False
        self.situation = situation
        self.params = params
        # (mechanic, weight, owner): relics have owner None; powers carry their
        # source card (or _DUP_OWNER for extra identical copies) so single-turn
        # energy peaks deduplicate copies and in-fight upgrades.
        self.relic_mechanics = [(m, 1.0, None) for relic in relics for m in relic.mechanics]
        turns = situation.fight_turns
        for relic in relics:
            for use in relic.powers:
                for index, mechanic in enumerate(use.mechanics):
                    follows_stacks = index < len(use.per_stack) and use.per_stack[index]
                    if use.duration == "turns_decrement" and follows_stacks:
                        mechanic = dict(mechanic)
                        effect = dict(mechanic.get("effect") or {})
                        effect["amount"] = _poison_dealt(float(effect.get("amount") or 0.0), turns) / turns
                        mechanic["effect"] = effect
                        weight = 1.0
                    elif use.duration == "turns_decrement":
                        weight = min(1.0, min(max(use.stacks, 1.0), turns) / turns)
                    else:
                        weight = 1.0
                    self.relic_mechanics.append((mechanic, weight, None))
        self.estimates: Dict[str, float] = {}
        self.rates: Dict[int, float] = {}
        self.mechanic_generated: Dict[int, float] = {}
        self.prev_event_enemy_power_applied: Dict[str, float] = {}
        self.prev_event_enemy_debuff_applied = 0.0
        self.prev_event_enemy_temp_debuff_applied = 0.0
        self.x_value = 0.0
        self.card_x: Dict[int, float] = {}
        self.play_totals: Dict[str, float] = {"Attack": 0.0, "Skill": 0.0, "OstyAttack": 0.0}
        self.status_made = 0.0   # Status cards created for the player per turn
        self.damage_dealt = 0.0  # damage per turn over all enemies (previous pass)
        self.supply = 0.0        # energy per turn (this pass)
        self.per_turn = 0.0      # chance a deck card is drawn on a turn (this pass)
        self.energy_spent = 0.0  # energy the turn's plays use (this pass)
        self.orb_evokes: Dict[str, float] = {}   # evokes per turn by orb (previous pass)
        self.arrow_avail = 1.0 if situation.arrow_slots > 0 else 0.0
        self.impaled_prob = 0.0
        self.arrow_shots = 0.0
        self.arrow_dislodges = 0.0
        self.arrow_slots_now = situation.arrow_slots
        self.melody_plays: Dict[str, float] = {t: 0.0 for t in MELODY_TAGS}
        self.melody_source_plays: Mapping[int, float] = {}
        self.known_set = {id(c) for c in self.known}
        self.deck_counts = {
            "OstyAttack": float(sum(1 for c in self.known if "OstyAttack" in c.tags)),
            "star_cost": float(sum(1 for c in self.known if c.star_cost is not None or c.star_x)),
            "melody_cards": float(sum(1 for c in self.known if c.tags & set(MELODY_TAGS))),
            "cho_or_ki_cards": float(sum(1 for c in self.known if c.tags & {"Cho", "Ki"})),
        }
        self._cost_cache: Dict[int, Optional[float]] = {}
        self.last_plays: Dict[int, float] = {}
        self._set_mechanics(self.relic_mechanics)

    def _set_mechanics(self, weighted: Sequence[tuple]) -> None:
        self.modifiers = [(m, w) for m, w, _ in weighted if "modifier" in m]
        self.all_targets = {}
        self.cost_adjustments = []
        self.free_energy = self.free_stars = self.retained = 0.0
        for m, w in self.modifiers:
            name = m["modifier"]
            if name == "energy_cost":
                self.cost_adjustments.append((m, w))
            elif name == "card_target":
                key = m["filter"]["card"].upper()
                self.all_targets[key] = min(1.0, self.all_targets.get(key, 0.0) + w)
            elif name == "retain_hand":
                self.retained += w * m.get("uses", 1.0)
            elif name == "free_energy_cost":
                self.free_energy += w * m["uses"]
            elif name == "free_star_cost":
                self.free_stars += w * m["uses"]
        self.events = [(m, w, owner) for m, w, owner in weighted if "modifier" not in m]
        # A gain from another power/relic must be visible regardless of deck order.
        self.events.sort(key=lambda entry: entry[0]["when"] == "stars_gained")

    def _activate(self, plays: Mapping[int, float], drawn: float) -> None:
        """Weight each played card's powers by their expected active share."""

        turns = self.situation.fight_turns
        first_turn = min(turns, (self.size / max(drawn, 1e-9) + 1.0) / 2.0)
        weighted = list(self.relic_mechanics)
        seen_cards: set[int] = set()
        for card in self.power_cards:
            first_copy = id(card) not in seen_cards
            seen_cards.add(id(card))
            owner = card if first_copy else _DUP_OWNER
            for use in card.powers:
                rate = plays[id(card)]
                if use.duration == "this_turn":
                    weight = rate  # active on the turns the card is played
                else:
                    played = min(1.0, rate * turns)  # chance it is played this fight
                    # An Innate card is in the opening hand: in play from turn 1.
                    start = 1.0 if card.innate else first_turn
                    weight = played * max(0.0, turns - start + 1.0) / turns
                for index, mechanic in enumerate(use.mechanics):
                    follows_stacks = index < len(use.per_stack) and use.per_stack[index]
                    if use.duration == "turns_decrement" and follows_stacks:
                        # Stacks drop by one per turn and the amount follows
                        # them: spread the total over the fight.
                        mechanic = dict(mechanic)
                        effect = dict(mechanic.get("effect") or {})
                        effect["amount"] = _poison_dealt(float(effect.get("amount") or 0.0), turns) / turns
                        mechanic["effect"] = effect
                        weight = min(1.0, rate * turns)
                    elif use.duration == "turns_decrement":
                        # A fixed effect or a modifier: it is simply there for
                        # as many turns as it has stacks.
                        weight = min(1.0, rate * min(max(use.stacks, 1.0), turns))
                    active = weight
                    if mechanic.get("modifier") in {"free_energy_cost", "free_star_cost"}:
                        active = max(0.0, weight - min(1.0, rate * turns) / turns)
                    weighted.append((mechanic, active, owner))
        self._set_mechanics(weighted)

    def _fight_share(self, flt: Optional[Mapping]) -> float:
        kind = (flt or {}).get("fight_kind")
        if kind is None:
            return 1.0
        mix = self.situation.fight_mix
        total = sum(mix.values())
        return mix.get(kind, 0.0) / total if total else 0.0

    def _modifier_total(self, name: str) -> float:
        turns = self.situation.fight_turns
        return sum(
            float(m.get("add") or 0.0) * w * _schedule(m, turns)[0] * self._fight_share(m.get("filter"))
            for m, w in self.modifiers if m["modifier"] == name
        )

    def _base_cost(self, card: CardProfile) -> Optional[float]:
        if card.x_cost or card.cost is None:
            return None
        if not self.cost_adjustments:
            return max(0.0, card.cost)
        delta = sum(
            float(m.get("add") or 0.0) * w for m, w in self.cost_adjustments
            if self._matches(card, m.get("filter"), None)
        )
        return max(0.0, card.cost + delta)

    @staticmethod
    def _afford_for_cost(
        cost: float,
        base_energy: float,
        extra_energy: float,
        max_turn_extra: float,
        deficit: float,
        max_turn_loss: float,
    ) -> float:
        if cost <= base_energy:
            if deficit > 0.0 and cost > base_energy - max_turn_loss + 1e-9:
                need_loss = max(1.0, base_energy - cost + 1.0)
                return max(0.0, 1.0 - deficit / need_loss)
            return 1.0
        if extra_energy <= 0.0 or cost > base_energy + max_turn_extra + 1e-9:
            return 0.0
        return min(1.0, extra_energy / (cost - base_energy))

    def _cost_states(
        self,
        card: CardProfile,
        afford_fn,
    ) -> list[tuple[float, float]]:
        """Discrete (probability, cost) states for a non-X playable card."""

        base_c = self._base_cost(card)
        if base_c is None:
            return []
        rule = card.cost_rule
        if not rule:
            return [(1.0, base_c)]
        turns = self.situation.fight_turns
        rate = self.rates.get(id(card), 0.0)
        draws = max(1.0, rate * turns)
        if rule[0] == "after_first":
            if afford_fn(base_c) <= 0.0:
                return [(1.0, base_c)]
            if draws <= 1.0:
                return [(1.0, base_c)]
            return [(1.0 / draws, base_c), ((draws - 1.0) / draws, max(0.0, rule[1]))]
        if rule[0] == "per_own_play":
            # Cost changes at the end of OnPlay, so once a play cost is unplayable
            # the remaining draws stay stuck at that unplayable cost.
            full = int(math.floor(draws))
            rem = draws - full
            states: list[tuple[float, float]] = []
            remaining = 1.0
            for k in range(full + (1 if rem > 1e-9 else 0)):
                w = (1.0 / draws) if k < full else (rem / draws)
                c_k = max(0.0, base_c + rule[1] * k)
                if afford_fn(c_k) <= 0.0:
                    states.append((remaining, c_k))
                    remaining = 0.0
                    break
                states.append((w, c_k))
                remaining = max(0.0, remaining - w)
            if remaining > 1e-9 and states:
                states.append((remaining, states[-1][1]))
            return states or [(1.0, base_c)]
        if rule[0] == "per_own_draw":
            # AfterCardDrawn fires when the card is drawn, before it is played
            # (draw #1 already gets 1 step of delta, draw #2 gets 2, etc.).
            full = int(math.floor(draws))
            rem = draws - full
            states = [
                (1.0 / draws, max(0.0, base_c + rule[1] * (k + 1)))
                for k in range(full)
            ]
            if rem > 1e-9:
                states.append((rem / draws, max(0.0, base_c + rule[1] * (full + 1))))
            return states or [(1.0, max(0.0, base_c + rule[1]))]
        if rule[0] == "free_if_osty_attacked":
            others = self.play_totals["OstyAttack"] - (
                self.last_plays.get(id(card), 0.0) if "OstyAttack" in card.tags else 0.0
            )
            p_free = self.estimates.get("osty_alive", 0.0) * (1.0 - math.exp(-max(0.0, others)))
            return [(w, c) for w, c in ((p_free, 0.0), (1.0 - p_free, base_c)) if w > 0.0]
        if rule[0] == "per_status_generated":
            between = self.status_made / max(rate, 1.0 / turns)
            return _poisson_cost_states(base_c, rule[1], max(0.0, between))
        if rule[0] == "per_type_this_turn":
            others = sum(
                n * self.last_plays.get(id(c), 0.0) for c, n in self.copies
                if c.card_type == rule[2]
            ) - (self.last_plays.get(id(card), 0.0) if card.card_type == rule[2] else 0.0)
            return _poisson_cost_states(base_c, rule[1], max(0.0, others / 2.0))
        if rule[0] == "per_melodies_this_turn":
            probs = [1.0 - math.exp(-self._other_melody_plays(t, card) / 2.0) for t in MELODY_TAGS]
            dist = [1.0]
            for p in probs:
                nxt = [0.0] * (len(dist) + 1)
                for idx, w in enumerate(dist):
                    nxt[idx] += w * (1.0 - p)
                    nxt[idx + 1] += w * p
                dist = nxt
            return [(w, max(0.0, base_c + rule[1] * m)) for m, w in enumerate(dist) if w > 0.0]
        if rule[0] == "if_melody_played_this_turn":
            prob = self._melody_any_prob(rule[2], card)
            reduced = max(0.0, base_c + rule[1])
            return [(w, c) for w, c in ((prob, reduced), (1.0 - prob, base_c)) if w > 0.0]
        return [(1.0, base_c)]

    def _cost_profile(
        self,
        card: CardProfile,
        base_energy: float,
        extra_energy: float,
        max_turn_extra: float,
        deficit: float,
        max_turn_loss: float,
    ) -> tuple[float, float, float, float, Optional[float]]:
        """Return (free_share, paid_afford, paid_energy_per_draw, brick_cost, effective_cost)."""

        if card.x_cost or card.cost is None:
            return 0.0, 0.0, 0.0, 0.0, None
        afford_fn = lambda c: self._afford_for_cost(
            c, base_energy, extra_energy, max_turn_extra, deficit, max_turn_loss
        )
        states = self._cost_states(card, afford_fn)
        free_share = paid_afford = paid_energy = brick_cost = mean_cost = 0.0
        for weight, state_cost in states:
            mean_cost += weight * state_cost
            if state_cost <= 0.0:
                free_share += weight
                continue
            a = afford_fn(state_cost)
            paid_afford += weight * a
            paid_energy += weight * a * state_cost
            brick_cost += weight * (1.0 - a) * state_cost
        total_playable = free_share + paid_afford
        eff_cost = (paid_energy / total_playable) if total_playable > 1e-9 else mean_cost
        return free_share, paid_afford, paid_energy, brick_cost, eff_cost

    def _cost(self, card: CardProfile) -> Optional[float]:
        """Printed cost after cost modifiers; X cards are priced separately.

        Constant within a pass (modifiers, rates and last plays are fixed
        until the pass ends), so it is cached per pass.
        """

        cached = self._cost_cache.get(id(card), _MISSING)
        if cached is not _MISSING:
            return cached
        cost = self._uncached_cost(card)
        self._cost_cache[id(card)] = cost
        return cost

    def _uncached_cost(self, card: CardProfile) -> Optional[float]:
        states = self._cost_states(card, lambda _c: 1.0)
        if not states:
            return None
        return sum(w * c for w, c in states)

    def _other_melody_plays(self, tag: str, card: Optional[CardProfile]) -> float:
        own = self.melody_source_plays.get(id(card), 0.0) if (card is not None and tag in card.tags) else 0.0
        return max(0.0, self.melody_plays.get(tag, 0.0) - own)

    def _melodies_for_card(self, card: Optional[CardProfile]) -> float:
        return sum(1.0 - math.exp(-self._other_melody_plays(t, card) / 2.0) for t in MELODY_TAGS)

    def _melody_any_prob(self, tags: Sequence[str], card: Optional[CardProfile]) -> float:
        p_none = 1.0
        for tag in tags:
            p_none *= math.exp(-self._other_melody_plays(tag, card) / 2.0)
        return 1.0 - p_none

    def _matches(self, card: CardProfile, flt: Optional[Mapping], x_value: Optional[float]) -> bool:
        if not flt:
            return True
        if flt.get("owner_card") is False:
            return False  # another player's card: never in a single-player deck
        if "card_type" in flt and card.card_type != flt["card_type"]:
            return False
        if "card" in flt and card.card_id != str(flt["card"]).upper():
            return False
        if "tag" in flt and flt["tag"] not in card.tags:
            return False
        if flt.get("upgraded") and not card.upgraded:
            return False
        if flt.get("x_cost") and not card.x_cost:
            return False
        if "min_cost" in flt:
            # Energy actually paid: the modified cost, or the X spend. Cost
            # modifiers never filter on min_cost (rejected as unsupported).
            paid = self.card_x.get(id(card), x_value) if card.x_cost else self._cost(card)
            if paid is None or paid < float(flt["min_cost"]):
                return False
        return True

    def _made(self, generated: Generated) -> float:
        """Copies one play of the source makes: the printed count, or for a
        transform the cards it finds to replace (previous pass), at most its
        count."""

        if generated.targets is None:
            return float(generated.count or 0.0)
        found = self.estimates.get(generated.targets, 0.0)
        return found if generated.count is None else min(generated.count, found)

    def run(self) -> tuple[Dict[str, float], tuple[str, ...]]:
        params, turns = self.params, self.situation.fight_turns
        extra_draw = extra_energy = block_estimate = star_supply = 0.0
        max_turn_extra = max_turn_loss = 0.0
        previous = _Totals()
        previous_plays: Dict[int, float] = {}
        previous_discards = previous_chosen = 0.0
        for _ in range(FEEDBACK_PASSES):
            totals = _Totals()
            hand = float(params["hand_size"]) + self._modifier_total("hand_draw")
            base_energy = float(params["base_energy"]) + self._modifier_total("max_energy")
            self.no_draw = any(m["modifier"] == "no_draw_during_turn" and w >= 1.0 for m, w in self.modifiers)
            play_limit = min(
                (float(m["max"]) for m, w in self.modifiers
                 if m["modifier"] == "cards_per_turn_limit" and w >= 1.0),
                default=None,
            )
            elapsed = max(0.0, turns - 1.0) / 2.0
            # Copies sent to a pile stay for the rest of the fight: on average
            # half built up, they dilute every other card's draws. A
            # transform's results stay too (wherever they are made, unless
            # they exhaust); the replaced cards are still counted at full
            # value, so the dilution is what stands for losing them: each
            # result takes the place of an average card.
            piled = sum(
                previous_plays.get(id(c), 0.0) * g.count * elapsed
                for c, g in self.sources if g.destination != "hand" and g.targets is None
            ) + sum(
                previous_plays.get(id(c), 0.0) * self._made(g) * elapsed
                for c, g in self.sources if g.targets is not None and not g.profile.once_per_fight
            ) + sum(
                previous.generated.get(key, 0.0) * elapsed
                for key, (_, destination) in self.mechanic_made.items() if destination != "hand"
            ) + self.situation.status_cards * elapsed
            if previous.status_exhausts > 0:
                piled -= self._status_removed(previous, previous_plays, elapsed)
            size = self.size + piled
            drawn = max(1.0, min(size, hand + (0.0 if self.no_draw else extra_draw)))
            per_turn = min(1.0, drawn / size)
            self.per_turn = per_turn
            self.pass_size, self.pass_drawn = size, drawn
            once_rate = min(per_turn, 1.0 / turns)
            rates = {key: once_rate if once else per_turn for key, once in self.draw_rates}
            for card in self.innate:
                # Always in the opening hand: a one-off card is certain to
                # be seen, any other gains the first-turn draws it lacked.
                rates[id(card)] = (
                    1.0 / turns if card.once_per_fight
                    else min(1.0, per_turn + (1.0 - per_turn) / turns)
                )
            for card in self.returning:
                # Seen by turn t with chance 1-(1-p)^t, then every turn.
                # (A card put back on top also takes one of the turn's
                # draws; that small cost to the other cards is left out.)
                whole = max(1, int(round(turns)))
                rate = rates[id(card)]
                seen = sum(1.0 - (1.0 - rate) ** turn for turn in range(1, whole + 1)) / whole
                rates[id(card)] = 1.0 if card.innate else max(rate, seen)
            for card in self.virtual:
                rates[id(card)] = 0.0
            if self.blade is not None and previous.forge_events > 0:
                # Chance a forge has happened by a random turn of the fight.
                rates[id(self.blade)] = 1.0 - math.exp(-previous.forge_events * max(1.0, elapsed))
            upgraded_share = self._upgraded_share(previous, drawn, size)
            if upgraded_share > 0:
                # The upgraded copy plays that share of each upgradable card's
                # draws (copies sharing one profile each move their own).
                moved = {id(c): rates[id(c)] * upgraded_share for c in self.upgradable}
                for c in self.upgradable:
                    rates[id(c.upgraded_profile)] += moved[id(c)]
                for key, value in moved.items():
                    rates[key] -= value
            self.forge_bonus = previous.forged * max(1.0, elapsed)
            self.rates = rates
            self._cost_cache = {}
            for key, (profile, destination) in self.mechanic_made.items():
                created = previous.generated.get(key, 0.0)
                if destination == "hand":
                    rates[key] += created
                else:
                    held = created * elapsed * per_turn
                    rates[key] += min(created, held) if profile.once_per_fight else held
            for source, g in self.sources:
                created = previous_plays.get(id(source), 0.0) * self._made(g)
                if g.destination == "hand":
                    rates[id(g.profile)] += created
                else:
                    held = created * elapsed * per_turn
                    rates[id(g.profile)] += min(created, held) if g.profile.once_per_fight else held
            # Passive costs use exposure, not plays (these cards cannot play).
            # Apply drain before allocating energy, once per pass.
            for key, card, count in self.penalties:
                exposure = count * rates[key]
                totals.hp_loss += exposure * card.held_hp_loss
                if card.draw_energy_loss and exposure and key not in self.placed_in_hand:
                    extra_energy -= exposure * card.draw_energy_loss
                    max_turn_loss += max(count, math.ceil(exposure)) * card.draw_energy_loss
            supply = max(0.0, base_energy + extra_energy)
            self.supply = supply
            # Cards above base_energy need both positive mean extra_energy and a
            # reachable single-turn peak (cost <= base_energy + max_turn_extra);
            # negative net energy (deficit > 0) also reduces playability of cards
            # near base_energy. Cost-rule cards evaluate affordability across
            # their discrete cost states rather than collapsing to a scalar mean.
            deficit = max(0.0, -extra_energy)
            free_share: Dict[int, float] = {}
            paid_afford: Dict[int, float] = {}
            paid_energy: Dict[int, float] = {}
            brick_cost: Dict[int, float] = {}
            demand = x_rate = 0.0
            fixed_costs = not self.cost_adjustments and not deficit
            for key, card, count in self.entries:
                if (fixed_costs and not card.cost_rule and not card.x_cost
                        and card.cost is not None and 0.0 <= card.cost <= base_energy):
                    eff_c = pe = card.cost
                    fs, pa = (0.0, 1.0) if pe else (1.0, 0.0)
                    bc = 0.0
                else:
                    fs, pa, pe, bc, eff_c = self._cost_profile(
                        card, base_energy, extra_energy, max_turn_extra, deficit, max_turn_loss
                    )
                free_share[key] = fs
                paid_afford[key] = pa
                paid_energy[key] = pe
                brick_cost[key] = bc
                if not card.x_cost:
                    self._cost_cache[key] = eff_c
                    if card.cost is not None:
                        demand += count * rates[key] * pe
                else:
                    x_rate += count * rates[key]
            offered = (
                max(1.0, sum(n * rates[id(c)] for c, n in self.copies))
                if (self.free_energy or self.free_stars) else 0.0
            )
            # Stars carry over between turns (PlayerCombatState keeps them;
            # only death resets them). Evaluate reachability and star budget
            # BEFORE allocating ordinary energy so unreachable star cards
            # neither play nor steal energy from playable cards, and
            # star-constrained cards only reserve energy for reachable plays.
            star_factor: Dict[int, float] = {}
            reachable_star_keys: set[int] = set()
            free_star_share = 0.0
            if self.star_cards:
                fight_stars = star_supply * turns
                free_star_share = 0.75 * min(1.0, self.free_stars / offered) if self.free_stars else 0.0
                reachable_star_demand = 0.0
                for key, card, count, s_cost in self.star_cards:
                    if fight_stars + 1e-9 < s_cost:
                        star_factor[key] = free_star_share
                        continue
                    avail = 1.0 if card.x_cost else (
                        free_share[key] + paid_afford[key] if card.cost is not None else 0.0
                    )
                    reachable_star_keys.add(key)
                    reachable_star_demand += count * rates[key] * avail * s_cost
                paid_star_share = (
                    min(1.0, star_supply / reachable_star_demand)
                    if reachable_star_demand > 0.0 else 1.0
                )
                for key in reachable_star_keys:
                    star_factor[key] = min(1.0, free_star_share + paid_star_share)
            # Sly (CardCmd.Discard -> DiscardAndDraw): partition each Sly
            # card's actual draw rate ``rates[key]`` between free discard-
            # triggered plays and ordinary paid plays BEFORE energy allocation
            # so Sly triggers conserve draw/once-per-fight limits and release
            # energy to other paid cards.
            sly_free: Dict[int, float] = {}
            sly_share_map: Dict[int, float] = {}
            if self.sly_cards and previous_discards > 0.0:
                sly_avail = {
                    key: (
                        rates[key] * star_factor[key]
                        if (key in star_factor and key not in reachable_star_keys)
                        else rates[key]
                    )
                    for key, _, _ in self.sly_cards
                }
                sly_in_hand = sum(count * sly_avail[key] for key, _, count in self.sly_cards)
                if sly_in_hand > 0.0:
                    chosen_sly: Dict[int, float] = {}
                    if previous_chosen > 0.0:
                        for key, _, _ in self.sly_cards:
                            avail_rate = sly_avail[key]
                            if avail_rate <= 0.0:
                                chosen_sly[key] = 0.0
                                continue
                            per_copy_rate = avail_rate / self.upgraded_base_copies.get(key, 1.0)
                            competing = max(per_copy_rate, 1.0) + max(0.0, sly_in_hand - per_copy_rate)
                            p_chosen = min(1.0, previous_chosen / competing)
                            chosen_sly[key] = avail_rate * p_chosen
                    else:
                        chosen_sly = {key: 0.0 for key, _, _ in self.sly_cards}
                    random_discards = max(0.0, previous_discards - previous_chosen)
                    rem_sly_in_hand = sum(
                        count * max(0.0, sly_avail[key] - chosen_sly[key])
                        for key, _, count in self.sly_cards
                    )
                    p_random = 0.0
                    if random_discards > 0.0 and rem_sly_in_hand > 0.0:
                        random_pool = max(1.0, drawn - 1.0, rem_sly_in_hand)
                        p_random = min(1.0, random_discards / random_pool)
                    for key, _, _ in self.sly_cards:
                        avail_rate = sly_avail[key]
                        free_rate = min(
                            avail_rate,
                            chosen_sly[key] + max(0.0, avail_rate - chosen_sly[key]) * p_random,
                        )
                        sly_free[key] = free_rate
                        sly_share_map[key] = (free_rate / avail_rate) if avail_rate > 0.0 else 0.0
            if star_factor or sly_free:
                demand = x_rate = 0.0
                for key, card, count in self.entries:
                    eff_rate = rates[key] * star_factor.get(key, 1.0)
                    paid_rate = max(0.0, eff_rate - sly_free.get(key, 0.0))
                    if not card.x_cost:
                        if card.cost is not None:
                            demand += count * paid_rate * paid_energy[key]
                    else:
                        x_rate += count * paid_rate
            # Unplayable high-cost cards keep a size-invariant brick penalty so
            # adding unrelated 0-cost cards cannot inflate energy by diluting a
            # dead card's draw rate. In-fight upgraded profiles blend with their
            # base deck card instead of double-counting.
            brick_demand = 0.0
            for key, c, n in self.entries:
                if not brick_cost[key] and not upgraded_share:
                    continue
                if c.cost is None or c.x_cost:
                    continue
                if key in self.known_set:
                    eff_brick = brick_cost[key] * (1.0 - sly_share_map.get(key, 0.0)) if sly_share_map else brick_cost[key]
                    if c.upgraded_profile is not None and id(c.upgraded_profile) in brick_cost:
                        up_key = id(c.upgraded_profile)
                        up_brick = brick_cost[up_key] * (1.0 - sly_share_map.get(up_key, 0.0)) if sly_share_map else brick_cost[up_key]
                        eff_brick = (1.0 - upgraded_share) * eff_brick + upgraded_share * up_brick
                    brick_demand += n * eff_brick
                elif key not in self.upgraded_base:
                    sly_rem = (1.0 - sly_share_map.get(key, 0.0)) if sly_share_map else 1.0
                    brick_demand += n * rates[key] * sly_rem * brick_cost[key]
            # First k plays, discounted for imperfect sequencing. A share of
            # actual payable demand cannot refund X, bricks or already free cards.
            if self.free_energy:
                discount = 0.75 * min(1.0, self.free_energy / offered)
                demand *= 1.0 - discount
                for key in paid_energy:
                    paid_energy[key] *= 1.0 - discount
            energy_demand = demand + brick_demand
            playable = min(1.0, supply / demand) if demand > 0 else 1.0
            # A retained card waits in hand until it can be paid for, so it is
            # paid first; the other cards share what is left.
            if star_factor or sly_free:
                kept_demand = sum(
                    count * max(0.0, rates[key] * star_factor.get(key, 1.0) - sly_free.get(key, 0.0)) * paid_energy[key]
                    for key, count in self.retained_costs
                )
            else:
                kept_demand = sum(count * rates[key] * paid_energy[key] for key, count in self.retained_costs)
            kept_share = min(1.0, supply / kept_demand) if kept_demand > 0 else 1.0
            if kept_demand > 0 and demand > supply:
                rest = demand - kept_demand
                playable = max(0.0, supply - kept_demand * kept_share) / rest if rest > 0 else 1.0
            # X cards spend what the other plays leave, shared between them.
            x_value = max(0.0, supply - demand) / max(1.0, x_rate) if x_rate else 0.0
            self.x_value = x_value
            self.card_x = {
                id(c): (
                    x_value if _has_zero_x_effect(c)
                    else (max(1.0, x_value) if x_value > 0.0 else 0.0)
                )
                for c, _ in self.copies if c.x_cost
            }
            x_spent = x_rate * x_value if x_rate > 0.0 else 0.0
            self.energy_spent = min(supply, demand + x_spent)
            if not star_factor and not sly_free:
                plays = {
                    key: (
                        rates[key] * (
                            1.0 if _has_zero_x_effect(c) else min(1.0, x_value)
                        )
                        if c.x_cost else (
                            rates[key] * (
                                free_share[key] + paid_afford[key] * (kept_share if c.retain else playable)
                            )
                            if c.cost is not None else 0.0
                        )
                    )
                    for key, c, _ in self.entries
                }
            else:
                plays = {}
                for key, c, _ in self.entries:
                    sly_rate = sly_free.get(key, 0.0)
                    if key in star_factor and key not in reachable_star_keys:
                        eff_rate = rates[key] * star_factor[key]
                    else:
                        eff_rate = rates[key]
                    paid_rate = max(0.0, eff_rate - sly_rate)
                    if c.x_cost:
                        paid_play = paid_rate * (1.0 if _has_zero_x_effect(c) else min(1.0, x_value))
                    elif c.cost is not None:
                        paid_play = paid_rate * (
                            free_share[key] + paid_afford[key] * (kept_share if c.retain else playable)
                        )
                    else:
                        paid_play = 0.0
                    plays[key] = sly_rate + paid_play
            # Enforce exact post-energy star budget conservation across
            # reachable star cards (copies share one profile entry in ``plays``).
            if reachable_star_keys:
                post_star_demand = sum(
                    count * plays[key] * s_cost
                    for key, _, count, s_cost in self.star_cards
                    if key in reachable_star_keys
                )
                if post_star_demand > 0.0:
                    post_star_playable = min(1.0, free_star_share + star_supply / post_star_demand)
                    # Only actual payments count. Free plays and later replays
                    # spend nothing. Some triggers count units, others series.
                    paid_share = max(0.0, post_star_playable - free_star_share)
                    totals.stars_spent = post_star_demand * paid_share
                    totals.star_payments = paid_share * sum(
                        count * plays[key] for key, _, count, _ in self.star_cards if key in reachable_star_keys
                    )
                    for key in reachable_star_keys:
                        plays[key] *= post_star_playable
            # Replays (Burst, Echo Form...): extra plays that cost nothing,
            # shared between the matching cards in proportion to their plays.
            for modifier, weight in ((m, w) for m, w in self.modifiers if m["modifier"] == "card_play_count"):
                matching = [c for c in self.cards if self._matches(c, modifier.get("filter"), x_value)]
                base_plays = sum(plays[id(c)] for c in matching)
                if base_plays <= 0:
                    continue
                add = float(modifier.get("add") or 0.0) * weight
                uses = modifier.get("uses")
                factor = add if uses is None else add * min(1.0, float(uses) / base_plays)
                # Copies share one profile (and one entry in ``plays``).
                for key in {id(c) for c in matching}:
                    plays[key] *= 1.0 + factor
            played = sum(count * plays[key] for key, _, count in self.entries)
            if play_limit is not None and played > play_limit:
                scale = play_limit / played
                plays = {k: v * scale for k, v in plays.items()}
                totals.star_payments *= scale
                totals.stars_spent *= scale
                played = play_limit
            self.played = played
            totals.ethereal_exhausts = sum(
                n * max(0.0, rates[id(c)] - plays[id(c)]) for c, n in self.copies if c.ethereal
            )
            # Fool arrows: flow conservation across starting slots + Quiver slots,
            # Impaled passive hit-counter returns (every 3 powered hits), and
            # explicit dislodge_arrow plays. Without arrow slots no shot lands.
            arrow_slots = self.situation.arrow_slots + previous.arrow_slots * elapsed
            self.arrow_slots_now = arrow_slots
            shot_demand = sum(count * plays[key] for key, count in self.arrow_cards)
            # Conditional attacks (e.g. against an Impaled target) must
            # actually land before they help recycle an arrow.
            non_arrow_hits = previous.non_arrow_hits
            if arrow_slots > 0.0:
                arrow_return_rate = non_arrow_hits / 3.0 + previous.dislodges
                arrow_supply = arrow_slots / turns + arrow_return_rate
                self.arrow_avail = min(1.0, arrow_supply / shot_demand) if shot_demand > 0.0 else 1.0
                self.arrow_shots = shot_demand * self.arrow_avail
                stay = min(turns / 2.0, 1.0 / max(1e-6, arrow_return_rate + 1.0 / turns))
                self.impaled_prob = (1.0 - math.exp(-self.arrow_shots * stay)) if self.arrow_shots > 0.0 else 0.0
                self.arrow_dislodges = min(
                    self.arrow_shots,
                    self.impaled_prob * (non_arrow_hits / 3.0) + previous.dislodges + self.arrow_shots / turns,
                )
            else:
                self.arrow_avail = 0.0
                self.arrow_shots = 0.0
                self.impaled_prob = 0.0
                self.arrow_dislodges = 0.0
            self.melody_plays = {
                tag: sum(count * plays[key] for key, count in tagged)
                for tag, tagged in self.melody_cards.items() if tagged
            }
            self.melody_source_plays = plays
            self._estimate(previous, plays, drawn)
            # Copies share one profile: resolved once, applied for each copy
            # (``_apply`` is linear in the number of applications).
            card_peak_energy: Dict[int, float] = {}
            card_peak_loss: Dict[int, float] = {}
            for key, card, copies in self.entries:
                rate = plays[key]
                if not rate:
                    continue
                card_x = self.card_x.get(key) if card.x_cost else None
                pos_gain = neg_loss = 0.0
                prior_damage = 0.0
                prior_draw = 0.0
                for effect, kind, dynamic in card.play_effects:
                    if not dynamic and card_x is None and not card.uses_damage:
                        times = rate * copies
                        if (kind == "damage" and not self.all_targets and not effect.get("source")
                                and not effect.get("hits_x") and not _is_unpowered_damage(effect)):
                            target = effect.get("target") or "single"
                            if target in {"single", "random", "all"}:
                                hits = self._hits(effect)
                                totals.owner_hits += times * hits
                                totals.non_arrow_hits += times * hits
                                if times > 0:
                                    dealt = float(effect.get("amount") or 0.0) * hits * times
                                    setattr(totals, target, getattr(totals, target) + dealt)
                                continue
                        if kind == "block" and not effect.get("times") and not effect.get("unpowered"):
                            if times > 0:
                                totals.block += float(effect.get("amount") or 0.0) * times
                                totals.block_events += times
                            continue
                    resolved, chance = self._resolve(effect, card, rate) if dynamic else (effect, 1.0)
                    if resolved.get("amount_from") == "damage_dealt":
                        resolved = {**resolved, "amount": prior_damage}
                    elif kind == "top_deck" and resolved.get("scope") == "hand":
                        avail = self.estimates["other_cards_in_hand"] + prior_draw
                        resolved = {
                            **resolved,
                            "moved": _expected_taken(float(resolved.get("count") or 0.0), avail),
                        }
                    if kind == "damage":
                        chance *= self._source_availability(effect)
                        if not _is_unpowered_damage(resolved):
                            hits = rate * copies * chance * self._hits(resolved, card_x)
                            if resolved.get("source") == "osty":
                                totals.pet_hits += hits
                            else:
                                totals.owner_hits += hits
                                if resolved.get("source") != "arrow":
                                    totals.non_arrow_hits += hits
                    applied_times = rate * chance * copies
                    if (self.all_targets and kind == "damage"
                            and resolved.get("target", "single") == "single"):
                        converted = applied_times * self.all_targets.get(card.card_id, 0.0)
                        self._apply(totals, {**resolved, "target": "all"}, converted, card_x)
                        applied_times -= converted
                    self._apply(totals, resolved, applied_times, card_x)
                    if kind == "damage" and card.uses_damage:
                        prior_damage += self._expected_effect_damage(resolved, card, card_x, chance)
                    elif kind in {"draw", "tutor"}:
                        d_amt = float(resolved.get("amount") or 0.0)
                        if card_x is not None and resolved.get("per_x"):
                            d_amt *= card_x + float(resolved.get("x_bonus") or 0.0)
                        prior_draw += max(0.0, d_amt) * chance
                    if kind == "energy" and applied_times > 0.0:
                        amt = float(resolved.get("amount") or 0.0)
                        if card_x is not None and resolved.get("per_x"):
                            amt *= card_x + float(resolved.get("x_bonus") or 0.0)
                        scale = effect.get("scale")
                        if scale and isinstance(scale, Mapping) and scale.get("per") == "energy_after_cost":
                            c_cost = self._cost(card) or 0.0
                            peak_amt = float(effect.get("amount") or 0.0) + (
                                float(scale.get("factor") or 0.0) * max(0.0, base_energy - c_cost)
                            )
                            amt = max(amt, peak_amt)
                        if amt > 0.0:
                            pos_gain += amt
                        elif amt < 0.0:
                            neg_loss += -amt
                if pos_gain > 0.0:
                    c_cost = 0.0 if (card.x_cost or (card.sly and previous_discards > 0)) else (self._cost(card) or 0.0)
                    net_gain = max(0.0, pos_gain - c_cost)
                    if net_gain > 0.0:
                        card_peak_energy[id(card)] = net_gain
                if neg_loss > 0.0:
                    card_peak_loss[id(card)] = neg_loss
            # Deduplicate in-fight upgraded virtual profiles against their deck base copy.
            for card, copies in (self.copies if card_peak_energy or card_peak_loss else ()):
                if id(card) in self.known_set:
                    peak = card_peak_energy.get(id(card), 0.0)
                    loss = card_peak_loss.get(id(card), 0.0)
                    if card.upgraded_profile is not None:
                        peak = max(peak, card_peak_energy.get(id(card.upgraded_profile), 0.0))
                        loss = max(loss, card_peak_loss.get(id(card.upgraded_profile), 0.0))
                    totals.max_turn_extra += copies * peak
                    totals.max_turn_loss += copies * loss
                elif id(card) not in self.upgraded_base:
                    if id(card) in card_peak_energy:
                        totals.max_turn_extra += max(1.0, math.ceil(plays[id(card)])) * card_peak_energy[id(card)]
                    if id(card) in card_peak_loss:
                        totals.max_turn_loss += max(1.0, math.ceil(plays[id(card)])) * card_peak_loss[id(card)]
            self._apply_damage_modifiers(totals, plays, x_value)
            self._apply_block_modifiers(totals, plays)
            if self.events:
                self._apply_events(totals, plays, drawn, played, block_estimate, x_value)
            if totals.channels:
                self._apply_orbs(totals)
            extra_draw, extra_energy, block_estimate = totals.draw, totals.energy, totals.block
            max_turn_extra = totals.max_turn_extra
            max_turn_loss = totals.max_turn_loss
            if totals.fixed_turn_energy:
                max_turn_extra += max(0.0, max(totals.fixed_turn_energy.values()))
                max_turn_loss += max(0.0, -min(totals.fixed_turn_energy.values()))
            star_supply = totals.stars
            previous = totals
            previous_plays = plays
            previous_discards = totals.discards
            previous_chosen = totals.chosen_discards
            self.last_plays = plays
            if self.power_cards:
                self._activate(plays, drawn)
        return (
            self._capabilities(totals, drawn, size, supply, energy_demand, plays),
            tuple(dict.fromkeys(totals.gaps)),
        )

    def _status_removed(self, previous: "_Totals", previous_plays: Mapping[int, float], elapsed: float) -> float:
        """Status cards exhausted from the piles by an average moment.

        Exhausted Status cards (Flak Cannon) stop diluting the other cards'
        draws: as many as were exhausted by then, at most the Status cards
        that sit in the piles (the deck's own and those piled during the
        fight; Status cards made in hand were never counted as piled).
        """

        held = float(sum(1 for c in self.known if c.card_type == "Status")) + (
            self.situation.status_cards * elapsed
        ) + sum(
            previous_plays.get(id(c), 0.0) * self._made(g) * elapsed
            for c, g in self.sources if g.destination != "hand" and g.profile.card_type == "Status"
        ) + sum(
            previous.generated.get(key, 0.0) * elapsed
            for key, (profile, destination) in self.mechanic_made.items()
            if destination != "hand" and profile.card_type == "Status"
        )
        return min(held, previous.status_exhausts * elapsed)

    def _upgraded_share(self, previous: "_Totals", drawn: float, size: float) -> float:
        """Fight-average share of upgradable card instances already upgraded
        when one of them is played (CardCmd.Upgrade lasts the whole fight).

        Upgrades are counted in instances out of ``upgrade_pool`` (every
        upgradable deck card, plus unknown cards that may take a random
        upgrade but gain nothing here): those held from the start of the
        fight count in full; those made per turn build up (``_held_share``),
        usable from the next turn, or for cards upgraded in the discard pile
        (Drain Power) only once it is reshuffled, on average half a pass
        through the deck later. Capped at every upgradable card.
        """

        pool = self.upgrade_pool
        if not self.upgradable or pool <= 0:
            return 0.0
        turns = self.situation.fight_turns
        cycle = size / max(drawn, 1e-9)   # turns to draw through the deck
        return min(1.0, previous.upgraded_held / pool
                   + _held_share(previous.upgrades / pool, turns)
                   + _held_share(previous.upgrades_discard / pool, turns, cycle / 2.0))

    def _upgrade_instances(self, effect: Mapping, moment: str, card: Optional[CardProfile] = None) -> float:
        """Upgradable instances one ``upgrade_cards`` effect upgrades.

        Its pile holds upgradable cards in proportion to the deck: at combat
        start every card is in the draw pile; on the opening turn the hand
        holds the cards drawn and the discard pile is empty; at other turn
        starts the hand is full; at a card play the hand holds the other
        cards still there (``hand_size``) and the draw and discard piles half
        of the rest each. ``all`` upgrades every one of them, a count picks
        up to that many (``choose`` is valued as a random pick, a lower
        bound), ``all_combat`` upgrades every upgradable instance.

        A played card is in the play pile while it resolves, so it is not
        one of its own targets. (It still takes the common upgraded share
        that other copies or sources give it: a small overestimate.)
        """

        own = 1.0 if (
            card is not None and id(card) in self.known_set and card.upgraded_profile is not None
        ) else 0.0
        pool = self.upgrade_pool - own
        if pool <= 0:
            return 0.0
        scope = effect.get("scope")
        if scope == "all_combat":
            return pool
        size, drawn = self.pass_size - own, self.pass_drawn
        estimates = self.estimates
        if moment == "combat_start":
            held = {"hand": 0.0, "draw": size, "discard": 0.0}
        elif moment == "opening_turn":
            held = {"hand": drawn, "draw": max(0.0, size - drawn), "discard": 0.0}
        else:
            held = {
                "hand": drawn if moment == "turn_start" else estimates["hand_size"],
                "draw": estimates["draw_pile"], "discard": estimates["discard_pile"],
            }
        mean = held[scope] * pool / max(size, 1.0)
        count = effect.get("count")
        return mean if count == "all" else _expected_taken(float(count), mean)

    def _hand_takes(self, effect: Mapping, card: CardProfile) -> float:
        """Cards a filtered exhaust/discard of a fixed count takes from hand.

        The other cards in hand at a random play (``hand_size``) match the
        card-type filter in proportion to the rest of the deck; it takes up
        to ``count`` of them (Thrash: one random Attack, if there is one).
        """

        card_type = effect["filter"]["card_type"]
        matching = sum(1 for c in self.known if c.card_type == card_type)
        if card.card_type == card_type and id(card) in self.known_set:
            matching -= 1   # the card itself is in the play pile
        mean = self.estimates["hand_size"] * max(0, matching) / max(1.0, self.pass_size - 1.0)
        return _expected_taken(float(effect.get("count") or 0.0), mean)

    def _draw_pile_takes(self, effect: Mapping, card: CardProfile) -> float:
        """Cards a filtered move from the draw pile into the hand finds
        (Locked In, Secret Technique, Secret Weapon). Zero when the deck has
        no other matching cards."""

        flt = effect.get("filter") or {}
        if "card_type" in flt:
            card_type = flt["card_type"]
            matching = sum(1 for c in self.known if c.card_type == card_type)
            if card.card_type == card_type and id(card) in self.known_set:
                matching -= 1
        elif "tag" in flt:
            tag = flt["tag"]
            matching = sum(1 for c in self.known if tag in c.tags)
            if tag in card.tags and id(card) in self.known_set:
                matching -= 1
        else:
            return 0.0
        mean = self.estimates["draw_pile"] * max(0, matching) / max(1.0, self.pass_size - 1.0)
        return _expected_taken(float(effect.get("count") or 0.0), mean)

    def _expected_effect_damage(
        self, resolved: Mapping, card: CardProfile, card_x: Optional[float], chance: float,
    ) -> float:
        """Expected effective damage one play of ``resolved`` deals (for a
        follow-up effect with ``amount_from: damage_dealt`` such as Blight Strike)."""

        amount = float(resolved.get("amount") or 0.0)
        if card_x is not None and resolved.get("per_x"):
            amount *= card_x + float(resolved.get("x_bonus") or 0.0)
        hits = self._hits(resolved, card_x)
        targets = (1.0 + self.situation.extra_enemies) if resolved.get("target") == "all" else 1.0
        if _is_unpowered_damage(resolved):
            return max(0.0, amount) * hits * targets * chance
        params = self.params
        amplify = 1.0 + float(params["vulnerable_damage_bonus"]) * self.estimates.get("vulnerable_uptime", 0.0)
        if resolved.get("source") == "osty":
            return max(0.0, amount) * hits * targets * amplify * chance
        turns = self.situation.fight_turns
        extra_per_hit = 0.0
        mult = 1.0
        is_arrow = resolved.get("source") == "arrow"
        for modifier, weight in ((m, w) for m, w in self.modifiers if m["modifier"] == "damage"):
            flt = modifier.get("filter") or {}
            if flt.get("from_arrow") and not is_arrow:
                continue
            if not self._matches(card, flt, card_x):
                continue
            share = _schedule(modifier, turns)[0] * weight
            if flt.get("target_has_power") == "Impaled":
                share *= self.impaled_prob
            extra_per_hit += float(modifier.get("add") or 0.0) * share
            mult *= 1.0 + (float(modifier.get("multiply") or 1.0) - 1.0) * share
        temp_strength = sum(
            float(m.get("add") or 0.0) * w for m, w in self.modifiers if m["modifier"] == "strength"
        )
        strength = self.estimates.get("strength", 0.0) + temp_strength
        weak = 1.0 - float(params["weak_damage_reduction"]) * self.situation.player_weak
        per_hit = max(0.0, (amount + strength + extra_per_hit) * mult)
        return per_hit * hits * targets * amplify * weak * chance

    def _exhausted_damage(self, card: CardProfile) -> float:
        """Damage per hit one play adds to the card's later plays by keeping
        the damage of the card it exhausts (Thrash).

        The exhausted card is a random matching card from hand: the expected
        number taken (``_hand_takes``) times the average per-hit damage of the
        deck's other matching cards (first damage effect; 0 without one). The
        game adds that card's damage through Hook.ModifyDamage, so the owner's
        Strength is in it too; that part is left out (a lower bound). Losing
        the exhausted card for the rest of the fight is not counted, as for
        every other exhaust of a card from hand.
        """

        exhaust = next((e for e in card.effects if e.get("grows_own_damage")), None)
        if exhaust is None:
            return 0.0
        card_type = exhaust["filter"]["card_type"]

        def damage(c: CardProfile) -> float:
            return next((float(e.get("amount") or 0.0) for e in c.effects if e.get("kind") == "damage"), 0.0)

        pool = [damage(c) for c in self.known if c.card_type == card_type]
        total, count = sum(pool), len(pool)
        if card.card_type == card_type and id(card) in self.known_set:
            total, count = total - damage(card), count - 1
        if count <= 0:
            return 0.0
        return self._hand_takes(exhaust, card) * total / count

    def _estimate(self, previous: "_Totals", plays: Mapping[int, float], drawn: float) -> None:
        """Per-play estimates of the game state amounts may scale with.

        Uses the previous pass's totals; quantities that build up during a
        fight are taken at its average elapsed turn.
        """

        # Damage dealt per turn summed over the enemies (previous pass).
        self.damage_dealt = (
            previous.single + previous.random + previous.osty_single + previous.osty_random
            + previous.unpowered_single + previous.unpowered_random
            + (previous.all + previous.osty_all + previous.unpowered_all)
            * (1.0 + self.situation.extra_enemies)
        )
        self.mechanic_generated = dict(previous.generated)
        self.prev_event_enemy_power_applied = dict(previous.event_enemy_power_applied)
        self.prev_event_enemy_debuff_applied = previous.event_enemy_debuff_applied
        self.prev_event_enemy_temp_debuff_applied = previous.event_enemy_temp_debuff_applied
        # Include non-attack damage from the previous complete pass.
        self.can_kill = (
            self.damage_dealt + previous.poison_single + previous.poison_all
            + previous.orb_single + previous.orb_random + previous.orb_all
            + previous.doom_single + previous.doom_all
        ) > 0.0
        if not self.needs_estimates:
            return
        turns = self.situation.fight_turns
        elapsed = max(0.0, turns - 1.0) / 2.0
        exhausts = previous.exhausts + sum(n * plays[key] for key, card, n in self.entries if card.exhausts_self)
        known = max(1, len(self.known))
        attacks = sum(1 for c in self.known if c.card_type == "Attack") / known
        hand = max(0.0, drawn - 1.0) / 2.0  # other cards still in hand at a random play
        incoming = self.situation.incoming_attack
        hit = max(0.0, min(1.0, (incoming - previous.block) / incoming)) if incoming > 0 else 0.0
        revive = 1.0 - math.exp(-previous.summon_events)
        death = min(1.0, hit + previous.osty_kills)
        alive = revive / (revive + death) if revive + death > 0 else (1.0 if previous.summoned > 0 else 0.0)
        last = self.last_plays
        # Per-type play totals of the previous pass, shared by every card.
        self.play_totals = {
            "Attack": sum(n * last.get(id(c), 0.0) for c, n in self.copies if c.card_type == "Attack"),
            "Skill": sum(n * last.get(id(c), 0.0) for c, n in self.copies if c.card_type == "Skill"),
            "OstyAttack": sum(n * last.get(id(c), 0.0) for c, n in self.copies if "OstyAttack" in c.tags),
        }
        # A transform is not counted as a generated card (no IL evidence
        # that CardCmd.Transform records a generation).
        self.status_made = self.situation.status_cards + sum(
            last.get(id(c), 0.0) * g.count for c, g in self.sources
            if g.profile.card_type == "Status" and g.targets is None
        ) + sum(
            previous.generated.get(key, 0.0) for key, (profile, _) in self.mechanic_made.items()
            if profile.card_type == "Status"
        )
        status_deck = float(sum(1 for c in self.known if c.card_type == "Status"))
        self.status_pool = status_deck + self.status_made * turns
        self.status_clear_plays = sum(n * last.get(id(c), 0.0) for c, n in self.copies if id(c) in self.status_clearers)
        doom = (previous.doom_single + previous.doom_all) * max(1.0, elapsed)
        generated = sum(
            last.get(id(c), 0.0) * g.count for c, g in self.sources if g.targets is None
        ) + sum(previous.generated.values())
        # Cards a transform can find (see ``_transformed``). Status cards
        # enemies push into the piles are drawn like the deck's own, half
        # built up; a card drawn this turn is taken to be in hand when the
        # transform is played.
        rates = self.rates
        enemy_status = self.situation.status_cards * elapsed * self.per_turn
        others = max(0.0, drawn - 1.0)
        status_in_hand = enemy_status + sum(
            n * rates.get(id(c), 0.0) for c, n in self.copies if c.card_type == "Status"
        )
        unplayed = enemy_status + sum(
            count * max(0.0, rates[key] - plays[key]) for key, _, count in self.entries
        )
        self.estimates = {
            "orb_count": previous.orbs_held,
            "distinct_orb_types": previous.orb_kinds,
            "ethereal_cards_played_this_combat": sum(
                n * last.get(id(c), 0.0) for c, n in self.copies if c.ethereal
            ) * elapsed,
            "stars_gained_this_turn": previous.stars,
            "cards_drawn_this_turn_outside_hand_draw": max(0.0, previous.draw + previous.replaced),
            "target_doom": doom,
            "target_doom_div_10": float(int(doom // 10)),
            # The deck's Status cards plus those made so far (by enemies, the
            # deck's cards and powers); a card exhausting them all sees fewer
            # (see ``_resolve``). Status cards that exhaust themselves
            # (Ethereal Dazed, a played Slimed) are not taken off: the
            # enemies' cards are only known as a count.
            "status_cards_in_combat": status_deck + self.status_made * elapsed,
            # Other cards in hand when the turn starts; Status cards drawn this
            # turn; drawn cards the turn leaves unplayed (all within the hand).
            "other_cards_in_hand": others,
            "status_cards_in_hand": min(others, status_in_hand),
            "unplayed_cards_in_hand": min(others, unplayed),
            # Half the cards outside the hand sit in the discard pile on average.
            "discard_pile": max(0.0, self.size - drawn) / 2.0,
            "cards_generated_this_combat": generated * elapsed,
            "prior_hits_on_target_this_turn": (previous.owner_hits + previous.pet_hits) / 2.0,
            "osty_alive": alive,
            "osty_current_hp": alive * previous.summoned * max(1.0, elapsed),
            "osty_max_hp": previous.summoned * max(1.0, elapsed),
            "exhaust_pile": exhausts * elapsed,
            "exhausts_per_turn": exhausts,
            "block": previous.block / 2.0,
            "enemy_vulnerable": previous.vulnerable,
            "vulnerable_uptime": min(1.0, previous.vulnerable),
            "weak_uptime": min(1.0, previous.weak),
            "strength": previous.strength_flat + previous.strength_rate * elapsed,
            "strike_cards": float(sum(1 for c in self.known if "Strike" in c.tags)),
            "hand_size": hand,
            "hp_loss_events": hit * elapsed,
            "hp_lost_this_turn": hit,
            "non_attack_in_hand": hand * (1.0 - attacks),
            "attack_draw_chain": min(10.0, 1.0 / max(1e-9, 1.0 - attacks)),
            # Cards drawn so far this fight: the earlier turns and this hand.
            "cards_drawn_this_combat": drawn * (elapsed + 1.0),
            # Half of what is not in hand sits in the draw pile on average.
            "draw_pile": max(0.0, self.size - drawn) / 2.0,
            # Distinct debuffs on the target: Vulnerable, Weak, Poison, Doom.
            "target_debuff_types": (
                min(1.0, previous.vulnerable) + min(1.0, previous.weak)
                + (1.0 if previous.poison_single + previous.poison_all > 0 else 0.0)
                + (1.0 if previous.doom_single + previous.doom_all > 0 else 0.0)
            ),
            "discards_this_turn": previous.discards / 2.0,
            # CardPile.MaxCardsInHand is 10.
            "hand_space": max(0.0, 10.0 - hand),
            "enemy_count": 1.0 + self.situation.extra_enemies,
            "orbs_channeled_this_combat": sum(previous.channels.values()) * elapsed,
            "lightning_channeled_this_combat": previous.channels.get(ORB_TYPES["Lightning"], 0.0) * elapsed,
            "cards_played_this_combat": sum(n * last.get(id(c), 0.0) for c, n in self.copies) * (elapsed + 0.5),
            "energy_spent_this_turn": self.energy_spent / 2.0,
            "skills_in_hand": hand * sum(1 for c in self.known if c.card_type == "Skill") / known,
        }

    def _condition_chance(self, condition: Mapping, card: Optional[CardProfile] = None) -> float:
        chance = 1.0
        for key, value in condition.items():
            if key == "drawn_card_type":
                if self.no_draw or self.pass_size <= 1:
                    return 0.0
                chance *= sum(c.card_type == value for c in self.known) / self.size
            elif key == "cards_played_this_turn_at_most":
                # Uniform position among this turn's plays. Slot one has
                # zero prior completed plays, so the threshold is inclusive.
                chance *= min(1.0, (value + 1) / max(1.0, self.played))
            elif key == "draw_pile_empty":
                # Landing exactly on the last draw is rare. Extra draws
                # provide more stopping points, capped for imperfect control.
                extra = max(0.0, self.pass_drawn - float(self.params["hand_size"]))
                empty = min(0.35, (0.25 + 0.5 * extra) / max(1.0, self.pass_size))
                chance *= empty if value else 1.0 - empty
            elif key == "target_has_power":
                chance *= self.estimates["vulnerable_uptime" if value == "Vulnerable" else "weak_uptime"]
            elif key == "exhaust_pile_at_least":
                chance *= _poisson_at_least(self.estimates["exhaust_pile"], int(value))
            elif key == "lost_hp_this_turn":
                chance *= self.estimates["hp_lost_this_turn"]
            elif key == "card_exhausted_this_turn":
                chance *= 1.0 - math.exp(-self.estimates["exhausts_per_turn"])
            elif key == "osty_alive":
                chance *= self.estimates.get("osty_alive", 0.0)
            elif key in {"target_impaled", "target_impaled_at_play_start"}:
                chance *= self.impaled_prob
            elif key in {"has_arrow", "shot_succeeded"}:
                chance *= self.arrow_avail
            elif key in {"melody_played_this_turn", "any_melody_held"}:
                tags = value if isinstance(value, list) else [value]
                chance *= self._melody_any_prob(tags, card)
            elif key == "melodies_this_turn_at_least":
                k = int(value)
                if k <= 0:
                    pass
                elif k >= len(MELODY_TAGS):
                    for tag in MELODY_TAGS:
                        chance *= 1.0 - math.exp(-self._other_melody_plays(tag, card) / 2.0)
                else:
                    chance *= _poisson_at_least(self._melodies_for_card(card), k)
            elif key == "target_intends_attack":
                if self.situation.incoming_attack <= 0.0:
                    attack_prob = 0.0
                else:
                    rate = max(0.0, self._enemy_hits()) / (1.0 + self.situation.extra_enemies)
                    attack_prob = 1.0 - math.exp(-rate)
                chance *= attack_prob if value else (1.0 - attack_prob)
            # target_alive: the card is played on a living target.
        return chance

    def _resolve(self, effect: Mapping, card: CardProfile, rate: float) -> tuple:
        """Fill a state-dependent effect with per-play estimates.

        Returns the resolved effect and the chance its condition holds.
        """

        resolved = dict(effect)
        if effect.get("kind") == "upgrade_cards":
            resolved["instances"] = self._upgrade_instances(effect, "play", card)
        elif effect.get("kind") == "tutor":
            resolved["amount"] = self._draw_pile_takes(effect, card)
        elif effect.get("kind") == "top_deck" and effect.get("scope") == "discard":
            resolved["moved"] = _expected_taken(
                float(effect.get("count") or 0.0), self.estimates["discard_pile"],
            )
        elif effect.get("filter") and "count_scale" not in effect:
            resolved["count"] = self._hand_takes(effect, card)
        if card.card_id == "SOVEREIGN_BLADE" and effect.get("kind") == "damage":
            resolved["amount"] = float(effect.get("amount") or 0.0) + self.forge_bonus
        hits_scale = effect.get("hits_scale")
        if not (effect.get("scale") or effect.get("count_scale") or effect.get("times_scale") or effect.get("multiply_if")):
            if not hits_scale:
                return resolved, self._condition_chance(effect.get("condition") or {}, card)
            if hits_scale.get("per") == "enemies_killed_by_this_card":
                resolved["hits"] = float(hits_scale.get("base") or 0.0) + self._repeats_on_kill(resolved)
                return resolved, self._condition_chance(effect.get("condition") or {}, card)
        estimates = dict(self.estimates)
        # Plays of this card earlier in the same fight, on average.
        estimates["own_previous_plays"] = max(0.0, rate * self.situation.fight_turns - 1.0) / 2.0
        # A card counting this turn's plays is played after the rest: the
        # pass totals (``_estimate``) minus this card's own share.
        own = self.last_plays.get(id(card), 0.0)
        osty = "OstyAttack" in card.tags
        estimates["attacks_played_this_turn"] = self.play_totals["Attack"] - (own if card.card_type == "Attack" else 0.0)
        estimates["skills_played_this_turn"] = self.play_totals["Skill"] - (own if card.card_type == "Skill" else 0.0)
        estimates["osty_attacks_this_turn"] = estimates.get("osty_alive", 0.0) * (
            self.play_totals["OstyAttack"] - (own if osty else 0.0)
        )
        estimates["other_osty_attack_cards"] = self.deck_counts["OstyAttack"] - (
            1.0 if osty and id(card) in self.known_set else 0.0
        )
        estimates["times_drawn_this_combat"] = self.rates.get(id(card), rate) * self.situation.fight_turns / 2.0
        estimates["star_cost_cards"] = self.deck_counts["star_cost"]
        estimates["melodies_this_turn"] = self._melodies_for_card(card)
        estimates["melodies_held"] = estimates["melodies_this_turn"]
        estimates["melody_cards_in_combat"] = self.deck_counts["melody_cards"]
        estimates["cho_or_ki_cards_in_combat"] = self.deck_counts["cho_or_ki_cards"]
        estimates["x_value"] = self.card_x.get(id(card), self.x_value)
        # Energy left after paying for this card, at an average moment.
        estimates["energy_after_cost"] = max(0.0, self.supply - (self._cost(card) or 0.0)) / 2.0
        # Damage kept from the cards its earlier plays exhausted (Thrash).
        estimates["own_exhausted_damage"] = estimates["own_previous_plays"] * self._exhausted_damage(card)
        if id(card) in self.status_clearers:
            # It exhausts every Status card it counts: its plays share the
            # fight's Status cards, at most the count at an average moment.
            plays = max(1.0, self.status_clear_plays * self.situation.fight_turns)
            estimates["status_cards_in_combat"] = min(
                estimates["status_cards_in_combat"], self.status_pool / plays
            )
        scale = effect.get("scale")
        if scale:
            value = estimates[scale["per"]]
            if "min" in scale:
                value = max(float(scale["min"]), value)
            resolved["amount"] = float(effect.get("amount") or 0.0) + float(scale.get("factor") or 0.0) * value
        hits_scale = effect.get("hits_scale")
        if hits_scale and hits_scale.get("per") == "enemies_killed_by_this_card":
            estimates["enemies_killed_by_this_card"] = self._repeats_on_kill(resolved)
        if hits_scale:
            base = float(hits_scale.get("base") or 0.0)
            if hits_scale["per"] == "condition":
                chance = self._condition_chance(hits_scale.get("condition") or {}, card)
                resolved["hits"] = base + (float(hits_scale["hits_if"]) - base) * chance
            else:
                resolved["hits"] = base + estimates[hits_scale["per"]]
        multiply_if = effect.get("multiply_if")
        if multiply_if:
            m_chance = self._condition_chance(multiply_if.get("condition") or {}, card)
            resolved["amount"] = float(resolved.get("amount") or 0.0) * (
                1.0 + (float(multiply_if["multiply"]) - 1.0) * m_chance
            )
        count_scale = effect.get("count_scale")
        if count_scale:
            base = float(count_scale.get("base") or 0.0) + (
                float(count_scale.get("base_upgrade") or 0.0) if card.upgraded else 0.0
            )
            resolved["count"] = base + estimates[count_scale["per"]]
        times_scale = effect.get("times_scale")
        if times_scale:
            base = float(times_scale.get("base") or 0.0)
            factor = float(times_scale["factor"]) if times_scale.get("factor") is not None else 1.0
            value = estimates[times_scale["per"]]
            if "min" in times_scale:
                value = max(float(times_scale["min"]), value)
            resolved["times"] = max(0.0, base + factor * value)
        return resolved, self._condition_chance(effect.get("condition") or {}, card)

    def _apply(
        self,
        totals: _Totals,
        effect: Mapping,
        times: float,
        x_value: Optional[float],
        persist_share: Optional[float] = None,
        from_event: bool = False,
    ) -> None:
        """Add ``times`` (per turn) applications of one effect.

        ``persist_share`` marks a one-off gain held for that share of the
        fight (combat start: 1). Self Strength/Dexterity then count as flat.
        """

        amount = float(effect.get("amount") or 0.0)
        if x_value is not None and effect.get("per_x"):
            amount *= x_value + float(effect.get("x_bonus") or 0.0)
        kind = effect.get("kind")
        if kind == "upgrade_cards":
            # Upgraded instances (resolved by ``_resolve`` / ``_apply_events``).
            instances = float(effect.get("instances") or 0.0)
            if persist_share is not None:
                totals.upgraded_held += instances * persist_share
            elif times > 0 and effect.get("scope") == "discard":
                totals.upgrades_discard += instances * times
            elif times > 0:
                totals.upgrades += instances * times
            return
        if kind == "apply_power" and effect.get("target") == "self" and persist_share is not None:
            name = SELF_POWERS[effect["power"]]
            if name not in {"vigor", "aim", "stretch"}:
                setattr(totals, f"{name}_flat", getattr(totals, f"{name}_flat") + amount * persist_share)
                return
        if times <= 0:
            return
        turns = self.situation.fight_turns
        if kind == "damage":
            hits = self._hits(effect, x_value)
            target = effect.get("target") or "single"
            if target in {"attacker", "debuffed enemy"}:
                target = "single"
            elif target == "evoke_targets":
                target = "random"
            if effect.get("source") == "osty":
                bucket = f"osty_{target}"
            elif _is_unpowered_damage(effect):
                bucket = f"unpowered_{target}"
            else:
                bucket = target
            dealt = amount * hits * times
            setattr(totals, bucket, getattr(totals, bucket) + dealt)
            if effect.get("source") == "arrow" and not _is_unpowered_damage(effect):
                totals.arrow_damage += dealt
                totals.arrow_aim_hits += hits * float(effect.get("aim_multiplier") or 1.0) * times
        elif kind == "arrow_slots":
            totals.arrow_slots += amount * times
        elif kind == "dislodge_arrow":
            cnt = self.arrow_slots_now if effect.get("count") == "all" else float(effect.get("count") or 1.0)
            totals.dislodges += cnt * times
        elif kind == "summon":
            totals.summoned += amount * times
            totals.summon_events += times
        elif kind == "kill_osty":
            totals.osty_kills += times
        elif kind == "generate":
            key = id(effect["profile"])
            totals.generated[key] = totals.generated.get(key, 0.0) + amount * times
        elif kind == "forge":
            totals.forged += amount * times
            totals.forge_events += times
        elif kind == "enemy_strength_down":
            # One attack per affected enemy per turn (multi-hit attacks would
            # lose more: a conservative count).
            total = self._enemy_hits()
            enemies = total if effect.get("target") == "all_enemies" else total / (1.0 + self.situation.extra_enemies)
            if effect.get("lasting") == "combat":
                totals.weaken_rate += amount * enemies * times
            else:
                totals.weaken_turn += amount * enemies * times
            if amount > 0.0:
                targets = (1.0 + self.situation.extra_enemies) if effect.get("target") == "all_enemies" else 1.0
                events = times * targets
                if effect.get("lasting") == "combat":
                    if from_event:
                        totals.event_enemy_debuff_applied += events
                    else:
                        totals.enemy_debuff_applied += events
                else:
                    if from_event:
                        totals.event_enemy_temp_debuff_applied += events
                    else:
                        totals.enemy_temp_debuff_applied += events
        elif kind == "doom_kill":
            pass  # the same HP <= Doom check Doom itself makes, one turn early
        elif kind == "gain_stars":
            totals.stars += amount * times
            if amount > 0.0:
                totals.star_gains += times
        elif kind == "redraw":
            # At a random play, half the other cards remain in hand. They
            # return to the draw pile, so only the difference adds capacity.
            totals.shuffles += times
            if self.no_draw:
                return
            replaced = max(0.0, self.pass_drawn - 1.0) / 2.0
            totals.replaced += replaced * times
            totals.draw += (amount - replaced) * times
        elif kind == "channel_orb":
            orb = ORB_TYPES[effect["orb"]]
            totals.channels[orb] = totals.channels.get(orb, 0.0) + amount * times
        elif kind == "orb_passive":
            orb = ORB_TYPES[effect["orb"]]
            totals.orb_passives[orb] = totals.orb_passives.get(orb, 0.0) + amount * times
        elif kind == "evoke_orb":
            triggers = max(0.0, float(effect.get("count") or 0.0))
            if triggers > 0.0:
                totals.evoke_consumes += min(1.0, triggers) * times
                totals.evokes += triggers * times
        elif kind == "orb_slots":
            totals.slot_gain += amount * times
        elif kind == "tutor":
            totals.draw += amount * times
        elif kind == "top_deck":
            moved = float(effect.get("moved") or 0.0)
            if moved > 0.0:
                next_share = max(0.0, turns - 1.0) / turns
                if effect.get("scope") == "discard":
                    # Chosen discard-to-draw-top replaces one next-turn draw
                    # with a chosen card: partial cycle value, below a full
                    # immediate move-to-hand.
                    totals.draw += 0.5 * moved * next_share * times
                elif effect.get("scope") == "hand":
                    # Putting a chosen card from hand onto top of draw pile
                    # consumes a future draw slot while yielding selection/setup.
                    totals.draw -= moved * (1.0 - 0.35 * next_share) * times
        elif kind in {"block", "draw", "energy", "heal", "hp_loss"}:
            reps = float(effect.get("times") or 1.0) if (kind == "block" and isinstance(effect.get("times"), (int, float))) else 1.0
            setattr(totals, kind, getattr(totals, kind) + amount * reps * times)
            if kind == "block":
                totals.block_events += reps * times
                if effect.get("unpowered"):
                    totals.unpowered_block += amount * reps * times
            elif kind == "hp_loss":
                totals.self_damage_events += times
        elif kind == "exhaust_other":
            # A resolved count may be 0 (no matching card in hand).
            count = float(effect.get("count") if effect.get("count") is not None else 1)
            totals.exhausts += count * times
            if (effect.get("filter") or {}).get("card_type") == "Status":
                totals.status_exhausts += count * times
        elif kind == "discard":
            count = float(effect.get("count") if effect.get("count") is not None else 1)
            totals.discards += count * times
            if effect.get("choice") == "choose":
                totals.chosen_discards += count * times
        elif kind == "apply_power":
            power, target = effect["power"], effect["target"]
            if target in {"damaged_creature", "damaged enemy"}:
                target = "enemy"
            if target == "self":
                name = SELF_POWERS[power]
                if name in {"vigor", "aim", "stretch"}:
                    setattr(totals, name, getattr(totals, name) + amount * times)
                else:
                    setattr(totals, f"{name}_rate", getattr(totals, f"{name}_rate") + amount * times)
            elif power == "Doom":
                # Doom never decays and kills at HP <= Doom: each stack
                # stands in for one point of damage (not amplified).
                if target == "all_enemies":
                    totals.doom_all += amount * times
                else:
                    totals.doom_single += amount * times
            elif power == "Poison":
                dealt = _poison_dealt(amount, turns) * times
                if target == "all_enemies":
                    totals.poison_all += dealt
                else:
                    totals.poison_single += dealt
            else:
                name = ENEMY_POWERS[power]
                setattr(totals, name, getattr(totals, name) + amount * times)
            if target in {"enemy", "all_enemies"} and amount != 0.0:
                events = times * ((1.0 + self.situation.extra_enemies) if target == "all_enemies" else 1.0)
                if from_event:
                    totals.event_enemy_power_applied[power] = (
                        totals.event_enemy_power_applied.get(power, 0.0) + events
                    )
                    totals.event_enemy_debuff_applied += events
                else:
                    totals.enemy_power_applied[power] = totals.enemy_power_applied.get(power, 0.0) + events
                    totals.enemy_debuff_applied += events

    def _apply_damage_modifiers(self, totals: _Totals, plays: Mapping[int, float], x_value: float) -> None:
        turns = self.situation.fight_turns
        for modifier, weight in ((m, w) for m, w in self.modifiers if m["modifier"] == "damage"):
            flt = modifier.get("filter") or {}
            share = _schedule(modifier, turns)[0] * weight
            if flt.get("target_has_power") == "Impaled":
                share *= self.impaled_prob
            from_arrow_only = bool(flt.get("from_arrow"))
            for card in self.cards:
                if not self._matches(card, flt, x_value):
                    continue
                for effect in card.effects:
                    if effect.get("kind") != "damage" or _is_unpowered_damage(effect):
                        continue
                    is_arrow = effect.get("source") == "arrow"
                    if from_arrow_only and not is_arrow:
                        continue
                    cx = self.card_x.get(id(card), x_value) if card.x_cost else None
                    hits = self._hits(effect, cx)
                    base = float(effect.get("amount") or 0.0)
                    if card.x_cost and effect.get("per_x"):
                        base *= cx
                    extra = float(modifier.get("add") or 0.0) * hits + (
                        float(modifier.get("multiply") or 1.0) - 1.0
                    ) * base * hits
                    eff_share = share * self._source_availability(effect)
                    eff_share *= self._condition_chance(effect.get("condition") or {}, card)
                    target = effect.get("target") or "single"
                    bonus = extra * plays[id(card)] * eff_share
                    if target == "single" and self.all_targets:
                        converted = bonus * self.all_targets.get(card.card_id, 0.0)
                        totals.all += converted
                        bonus -= converted
                    if effect.get("source") == "osty":
                        target = f"osty_{target}"
                    setattr(totals, target, getattr(totals, target) + bonus)

    def _block_times(self, effect: Mapping, card: CardProfile) -> float:
        times_scale = effect.get("times_scale")
        if times_scale:
            base = float(times_scale.get("base") or 0.0)
            factor = float(times_scale["factor"]) if times_scale.get("factor") is not None else 1.0
            per = times_scale["per"]
            if per in {"melodies_this_turn", "melodies_held"}:
                value = self._melodies_for_card(card)
            else:
                value = self.estimates.get(per, 0.0)
            if "min" in times_scale:
                value = max(float(times_scale["min"]), value)
            return max(0.0, base + factor * value)
        return float(effect.get("times") or 1.0) if isinstance(effect.get("times"), (int, float)) else 1.0

    def _apply_block_modifiers(self, totals: _Totals, plays: Mapping[int, float]) -> None:
        turns = self.situation.fight_turns
        for modifier, weight in ((m, w) for m, w in self.modifiers if m["modifier"] == "block"):
            factor = (float(modifier.get("multiply") or 1.0) - 1.0) * weight
            matching = [
                (card, effect) for card in self.cards
                if self._matches(card, modifier.get("filter"), None)
                for effect in card.effects if effect.get("kind") == "block"
            ]
            gained = sum(
                plays[id(c)] * float(e.get("amount") or 0.0)
                * self._block_times(e, c)
                * self._condition_chance(e.get("condition") or {}, c)
                for c, e in matching
            )
            if modifier.get("limit") == "once_per_combat":
                rate = sum(plays[id(c)] for c, _ in matching)
                average = gained / rate if rate else 0.0
                totals.block += factor * average * _poisson_at_least(rate * turns, 1) / turns
            else:
                totals.block += factor * gained

    def _block_plays(self, plays: Mapping[int, float]) -> float:
        return sum(
            plays[id(c)] * sum(
                self._block_times(e, c)
                * self._condition_chance(e.get("condition") or {}, c)
                for e in c.block_effects
            )
            for c in self.cards
            if c.block_effects
        )

    def _event_rate(
        self, mechanic: Mapping, plays: Mapping[int, float], drawn: float,
        block_estimate: float, totals: _Totals, x_value: float,
    ) -> float:
        situation = self.situation
        when = mechanic["when"]
        if when == "stars_gained":
            return totals.star_gains
        if when == "stars_spent":
            if mechanic["effect"].get("per") == "star spent" or mechanic.get("every"):
                return totals.stars_spent
            return totals.star_payments
        if when == "card_played":
            flt = mechanic.get("filter") or {}
            rate = sum(
                plays[id(c)] for c in self.cards
                if self._matches(c, flt, x_value)
            )
            if flt.get("first_of_tag_this_turn") or flt.get("first_of_tag_since_melody_reset"):
                return 1.0 - math.exp(-rate)
            return rate
        if when in {"arrow_shot", "arrow_impaled"}:
            return self.arrow_shots
        if when == "arrow_dislodged":
            return self.arrow_dislodges
        if when == "card_exhausted":
            own = totals.exhausts + sum(plays[id(c)] for c in self.cards if c.exhausts_self)
            ethereal = (mechanic.get("condition") or {}).get("caused_by_ethereal")
            if ethereal is True:
                return totals.ethereal_exhausts
            if ethereal is False:
                return own
            return own + totals.ethereal_exhausts
        if when == "block_gained":
            return totals.block_events
        if when == "card_drawn":
            # Every drawn card is the owner's; the filter keeps the deck share.
            matching = sum(1 for c in self.known if self._matches(c, mechanic.get("filter"), x_value))
            return (drawn + totals.replaced) * matching / self.size
        if when == "card_discarded":
            return totals.discards
        if when == "card_generated":
            flt = mechanic.get("filter") or {}
            card_type = flt.get("card_type")
            card_id = str(flt["card"]).upper() if flt.get("card") is not None else None
            rate = sum(
                plays.get(id(c), 0.0) * float(g.count or 0.0)
                for c, g in self.sources
                if g.targets is None
                and (card_type is None or g.profile.card_type == card_type)
                and (card_id is None or g.profile.card_id == card_id)
            )
            rate += sum(
                self.mechanic_generated.get(key, 0.0)
                for key, (profile, _) in self.mechanic_made.items()
                if (card_type is None or profile.card_type == card_type)
                and (card_id is None or profile.card_id == card_id)
            )
            return rate
        if when == "power_applied":
            flt = mechanic.get("filter") or {}
            if "power" in flt:
                name = flt["power"]
                return (
                    totals.enemy_power_applied.get(name, 0.0)
                    + self.prev_event_enemy_power_applied.get(name, 0.0)
                )
            total = totals.enemy_debuff_applied + self.prev_event_enemy_debuff_applied
            if flt.get("temporary") is None:
                total += totals.enemy_temp_debuff_applied + self.prev_event_enemy_temp_debuff_applied
            return total
        if when == "shuffle":
            return drawn / self.size + totals.shuffles
        if when == "orb_evoked":
            orb = (mechanic.get("filter") or {}).get("orb")
            return self.orb_evokes.get(ORB_TYPES[orb], 0.0) if orb else sum(self.orb_evokes.values())
        if when == "damage_dealt":
            include_pet = (mechanic.get("filter") or {}).get("dealer") == "owner_or_owner_pet"
            return totals.owner_hits + (totals.pet_hits if include_pet else 0.0)
        if when == "damage_received" and (
            (mechanic.get("filter") or {}).get("powered_attack")
            or "powered_attack_or_card" in (mechanic.get("filter") or {})
        ):
            # Enemy attack hits aimed at the owner, blocked or not.
            return self._enemy_hits()
        if when == "damage_received" and (mechanic.get("condition") or {}).get("during_own_turn"):
            # HP lost during the owner's own turn comes from its own cards.
            return totals.self_damage_events
        if when == "damage_received":
            incoming = situation.incoming_attack
            return max(0.0, min(1.0, (incoming - block_estimate) / incoming)) if incoming > 0 else 0.0
        if when == "enemy_died":
            if not self.can_kill:
                return 0.0
            return (1.0 + situation.extra_enemies) / situation.fight_turns
        return 1.0  # turn_start / turn_end: once per turn

    def _condition(
        self, condition: Mapping, plays: Mapping[int, float], drawn: float, played: float,
        totals: _Totals,
    ) -> float:
        probability = 1.0
        for key, value in condition.items():
            if key == "no_block":
                probability *= math.exp(-self._block_plays(plays))
            elif key == "per_card_in_hand":
                probability *= max(0.0, drawn - played)
            elif key == "hand_empty":
                probability *= math.exp(-max(0.0, drawn - played))
            elif key == "block_at_least":
                # Block from cards this turn (events are applied after cards).
                probability *= min(1.0, totals.block / float(value)) if value else 1.0
            elif key == "hp_ratio_at_most":
                probability *= 1.0 if self.situation.hp_ratio <= float(value) else 0.0
            elif key == "no_card_type_played_this_turn":
                rate = sum(plays[id(c)] for c in self.cards if c.card_type == value)
                probability *= math.exp(-rate)
            elif key == "cards_played_this_turn_at_most":
                probability *= 1.0 - _poisson_at_least(played, int(value) + 1)
            elif key == "no_potions":
                count = self.situation.potion_count
                if count is None:
                    totals.gaps.append("potion_state_unknown")
                    probability = 0.0
                else:
                    probability *= 1.0 if count == 0 else 0.0
            elif key == "melodies_played_this_turn":
                tags = value if isinstance(value, list) else [value]
                for tag in tags:
                    probability *= 1.0 - math.exp(-self.melody_plays.get(tag, 0.0))
            elif key == "all_melodies_completion":
                if value:
                    for tag in MELODY_TAGS:
                        probability *= 1.0 - math.exp(-self.melody_plays.get(tag, 0.0))
            elif key == "target_impaled":
                probability *= self.impaled_prob
            # turn_at_least: handled by the schedule; unblocked_damage,
            # during_own_turn and caused_by_ethereal: what the event rate
            # already measures; block_gained_above 0: every block event;
            # exclude_complete_at_application: steady-state turn probability.
        return probability

    def _apply_events(
        self, totals: _Totals, plays: Mapping[int, float], drawn: float, played: float,
        block_estimate: float, x_value: float,
    ) -> None:
        turns = self.situation.fight_turns
        power_peak_gain: Dict[int, float] = {}
        power_peak_loss: Dict[int, float] = {}
        for mechanic, weight, owner in self.events:
            share = weight * self._fight_share(mechanic.get("filter"))
            share *= self._condition(mechanic.get("condition") or {}, plays, drawn, played, totals)
            effect = mechanic["effect"]
            if effect.get("kind") == "upgrade_cards":
                when = mechanic["when"]
                moment = "play" if when not in {"combat_start", "turn_start"} else (
                    "opening_turn" if when == "turn_start" and mechanic.get("turns") == [1] else when
                )
                effect = {**effect, "instances": self._upgrade_instances(effect, moment)}
            if mechanic["when"] == "combat_start":
                self._apply(totals, effect, share / turns, None, persist_share=share, from_event=True)
                if effect.get("kind") == "energy" and share > 0.0 and owner is not _DUP_OWNER:
                    amt = float(effect.get("amount") or 0.0)
                    if owner is None:
                        totals.fixed_turn_energy[1] = totals.fixed_turn_energy.get(1, 0.0) + amt
                    elif amt > 0.0:
                        power_peak_gain[id(owner)] = power_peak_gain.get(id(owner), 0.0) + amt
                    elif amt < 0.0:
                        power_peak_loss[id(owner)] = power_peak_loss.get(id(owner), 0.0) - amt
                continue
            rate = self._event_rate(mechanic, plays, drawn, block_estimate, totals, x_value)
            fired_share, persist = _schedule(mechanic, turns)
            times = _triggers_per_turn(mechanic, rate, turns) * fired_share * share
            if mechanic["when"] == "turn_start" and persist is not None:
                self._apply(totals, effect, times, None, persist_share=persist * share, from_event=True)
            else:
                self._apply(totals, effect, times, None, from_event=True)
            if effect.get("kind") == "energy" and times > 0.0 and owner is not _DUP_OWNER:
                amt = float(effect.get("amount") or 0.0)
                if amt > 0.0 and mechanic["when"] == "card_played":
                    min_cost = float((mechanic.get("filter") or {}).get("min_cost") or 0.0)
                    amt = max(0.0, amt - min_cost)
                if owner is None:
                    fixed_turns = mechanic.get("turns")
                    if isinstance(fixed_turns, list) and fixed_turns:
                        for t in fixed_turns:
                            totals.fixed_turn_energy[int(t)] = totals.fixed_turn_energy.get(int(t), 0.0) + amt
                    elif amt > 0.0:
                        totals.max_turn_extra += amt
                    elif amt < 0.0:
                        totals.max_turn_loss += -amt
                elif amt > 0.0:
                    power_peak_gain[id(owner)] = power_peak_gain.get(id(owner), 0.0) + amt
                elif amt < 0.0:
                    power_peak_loss[id(owner)] = power_peak_loss.get(id(owner), 0.0) - amt
        if power_peak_gain or power_peak_loss:
            for card, copies in self.copies:
                if id(card) in self.known_set:
                    peak = power_peak_gain.get(id(card), 0.0)
                    loss = power_peak_loss.get(id(card), 0.0)
                    if card.upgraded_profile is not None:
                        peak = max(peak, power_peak_gain.get(id(card.upgraded_profile), 0.0))
                        loss = max(loss, power_peak_loss.get(id(card.upgraded_profile), 0.0))
                    totals.max_turn_extra += copies * peak
                    totals.max_turn_loss += copies * loss
                elif id(card) not in self.upgraded_base:
                    if id(card) in power_peak_gain:
                        totals.max_turn_extra += max(1.0, math.ceil(plays[id(card)])) * power_peak_gain[id(card)]
                    if id(card) in power_peak_loss:
                        totals.max_turn_loss += max(1.0, math.ceil(plays[id(card)])) * power_peak_loss[id(card)]

    def _repeats_on_kill(self, effect: Mapping) -> float:
        """Extra rounds of a hit that repeats once per enemy it kills.

        Every point of damage is an equal share of a kill, so a round kills
        (its damage to one enemy) / (one enemy's HP) of each enemy it hits.
        Each kill adds a round against the enemies still alive. Without the
        encounter HP, the HP is what the deck deals over the fight.
        """

        enemies = 1.0 + self.situation.extra_enemies
        amount = float(effect.get("amount") or 0.0)
        if amount <= 0:
            return 0.0
        # Enemies still alive at an average moment of the fight.
        alive = (enemies + 1.0) / 2.0
        targets = alive if effect.get("target") == "all" else 1.0
        total_hp = self.situation.enemy_hp or max(self.damage_dealt, amount * targets) * self.situation.fight_turns
        chance = min(1.0, amount * enemies / total_hp)
        repeats, rounds = 0.0, 1.0
        for _ in range(int(math.ceil(enemies))):
            kills = min(alive, rounds * chance * (alive if effect.get("target") == "all" else min(1.0, alive)))
            repeats += kills
            alive -= kills
            rounds = kills
        return repeats

    def _enemy_hits(self) -> float:
        """Attack hits the enemies aim at the player per turn: from the
        encounter facts, else one per enemy."""

        hits = self.situation.enemy_hits
        return float(hits) if hits is not None else 1.0 + self.situation.extra_enemies

    def _source_availability(self, effect: Mapping) -> float:
        """Apply only gates not already included in the effect condition."""
        conditions = effect.get("condition") or {}
        if effect.get("source") == "arrow" and not ({"has_arrow", "shot_succeeded"} & conditions.keys()):
            return self.arrow_avail
        if effect.get("source") == "osty" and "osty_alive" not in conditions:
            return self.estimates["osty_alive"]
        return 1.0

    def _hits(self, effect: Mapping, x_value: Optional[float] = None) -> float:
        if effect.get("hits_x"):
            return self.x_value if x_value is None else x_value
        hits = effect.get("hits")
        return 1.0 if hits is None else float(hits)

    def _focus(self, totals: _Totals) -> float:
        growth = max(0.0, self.situation.fight_turns - 1.0) / 2.0
        temporary = sum(
            float(m.get("add") or 0.0) * w for m, w in self.modifiers if m["modifier"] == "focus"
        )
        return totals.focus_flat + totals.focus_rate * growth + temporary

    def _apply_orbs(self, totals: _Totals) -> None:
        """Channeled orbs over a fight (OrbCmd.Channel, OrbModel facts).

        Orbs fill the slots at the channel rate; each held orb triggers its
        passive once per turn; channeling into full slots evokes the oldest,
        plus explicit evokes while an orb is held. Values come from the
        reviewed orb facts, Focus added where the fact says so (floor 0).
        """

        channel = sum(totals.channels.values())
        if channel <= 0:
            return
        turns = self.situation.fight_turns
        elapsed = max(0.0, turns - 1.0) / 2.0
        base = self.situation.orb_slots or 1.0  # OrbCmd.Channel adds 1 slot when there are none
        slots = max(0.0, base + totals.slot_gain * elapsed)
        if slots <= 0:
            return
        # Explicit evokes consume orbs from the channeled supply before slots
        # fill and trigger each consumed orb ``evoke_mult`` times (e.g. Dualcast
        # consumes 1 orb for 2 triggers, Multi-Cast consumes 1 orb for X).
        evoke_demand = totals.evoke_consumes
        explicit_consumed = min(channel, evoke_demand)
        evoke_mult = (totals.evokes / evoke_demand) if evoke_demand > 0.0 else 0.0
        net = max(0.0, channel - explicit_consumed)
        # Average orbs held: min(slots, net * t) over the fight; consumed orbs
        # leave the queue and stop producing passive ticks on subsequent turns.
        if net <= 0.0:
            held = 0.0
            overflow = 0.0
        elif net * turns <= slots:
            held = net * turns / 2.0
            overflow = 0.0
        else:
            full_at = slots / net
            held = (slots * full_at / 2.0 + slots * (turns - full_at)) / turns
            overflow = (net * turns - slots) / turns
        totals.orbs_held = held
        totals.orb_kinds = (
            0.0 if held <= 0.0
            else min(slots, float(sum(1 for rate in totals.channels.values() if rate > 0)))
        )
        evokes = overflow + explicit_consumed * evoke_mult
        # Passives before an orb is evicted (Dark grows, Glass decays).
        if evoke_demand <= 0.0 or net * turns > slots:
            age = min(turns, slots / channel)
        else:
            age = min(turns, held / channel)
        focus = self._focus(totals)
        self.orb_evokes = {orb: evokes * rate / channel for orb, rate in totals.channels.items()}
        for orb, rate in totals.channels.items():
            fact = self.situation.orbs.get(orb)
            if not fact:
                totals.gaps.append(f"orb_fact_missing:{orb}")
                continue
            share = rate / channel
            extra_passive = totals.orb_passives.get(orb, 0.0)
            passives = held * share * (1.0 + extra_passive)
            passive_peak = (
                min(slots, float(math.ceil(rate * turns))) + (1.0 if extra_passive > 1e-9 else 0.0)
                if rate * turns > 1e-9 else 0.0
            )
            evoke_peak = (
                min(slots, float(math.ceil(evokes * share * turns)))
                if evokes * share * turns > 1e-9 else 0.0
            )
            self._orb_effect(totals, fact, "passive", passives, focus, age, passive_peak)
            self._orb_effect(totals, fact, "evoke", evokes * share, focus, age, evoke_peak)

    def _orb_effect(
        self, totals: _Totals, fact: Mapping, part: str, times: float, focus: float, age: float,
        peak_instances: float = 0.0,
    ) -> None:
        spec = fact.get(part) or {}
        effect = spec.get("effect") or {}
        state = fact.get("state") or {}
        base = float(effect.get("amount") or 0.0)
        adds_focus = str(spec.get("focus") or "").startswith("add")
        value = max(0.0, base + focus) if adds_focus else base
        passive_value = max(0.0, float((fact.get("passive") or {}).get("effect", {}).get("amount") or 0.0) + focus)
        if "evoke_value" in state:
            # Dark-like: passive feeds the stored evoke value, evoke deals it.
            if part == "passive":
                return
            value = float(state["evoke_value"].get("initial") or base) + age * passive_value
        elif "passive_value" in state:
            # Glass-like: the stored value drops by one per passive (floor 0).
            initial = float(state["passive_value"].get("initial") or base)
            steps = max(1, int(round(age)))
            if part == "passive":
                value = sum(max(0.0, initial - i + focus) for i in range(steps)) / steps
            else:
                value = 2.0 * max(0.0, initial - steps + focus)
        kind = effect.get("kind")
        if kind == "damage":
            target = {"all": "all", "random": "random"}.get(effect.get("target"), "single")
            setattr(totals, f"orb_{target}", getattr(totals, f"orb_{target}") + value * times)
        elif kind == "block":
            totals.block += value * times
            totals.block_events += times
        elif kind == "energy":
            totals.energy += value * times
            if times > 0.0 and value > 0.0 and peak_instances > 0.0:
                totals.max_turn_extra += value * peak_instances
        elif kind not in {None, "orb_evoke_gain"}:
            totals.gaps.append(f"orb_effect_unsupported:{kind}")

    def _capabilities(
        self, totals: _Totals, drawn: float, size: float, supply: float, demand: float,
        plays: Mapping[int, float],
    ) -> Dict[str, float]:
        situation, params = self.situation, self.params
        turns = situation.fight_turns
        amplify = 1.0 + float(params["vulnerable_damage_bonus"]) * min(1.0, totals.vulnerable)
        attack_hits = totals.owner_hits
        # Strength or Dexterity gained during a fight is on average half built up.
        growth = max(0.0, turns - 1.0) / 2.0
        vigor = totals.vigor if attack_hits > 0 else 0.0  # next attack only
        # Aim: next powered arrow attack only, multiplied by resolved hits and card aim_multiplier.
        aim_bonus = (
            totals.aim * (totals.arrow_aim_hits / self.arrow_shots)
            if totals.aim > 0.0 and self.arrow_shots > 0.0 else 0.0
        )
        # DislikeYou (v0.115.0): next single-target powered arrow attack on the
        # target takes +Amount% damage, then removes all stacks (until_triggered).
        dislike_bonus = (
            (totals.arrow_damage / self.arrow_shots) * (totals.dislike_you / 100.0)
            if totals.dislike_you > 0.0 and self.arrow_shots > 0.0 else 0.0
        )
        # Stretch: next powered block-gaining card only, once per block instance on that card.
        block_card_plays = sum(
            plays[id(c)] for c in self.cards if c.block_effects
        )
        block_instances = self._block_plays(plays)
        stretch_bonus = (
            totals.stretch * (block_instances / block_card_plays)
            if totals.stretch > 0.0 and block_card_plays > 0.0 else 0.0
        )
        effective_block = totals.block + stretch_bonus
        temp_strength = sum(
            float(m.get("add") or 0.0) * w for m, w in self.modifiers if m["modifier"] == "strength"
        )
        incoming = situation.incoming_attack
        kept_block = 0.0
        for m, w in self.modifiers:
            if m["modifier"] == "keep_block":
                surplus = max(0.0, effective_block - incoming)
                cap = m.get("max")
                kept_block += w * (min(surplus, float(cap)) if cap else surplus)
        powered_block = max(0.0, effective_block - totals.unpowered_block)
        # Carrying an unused card improves selection, but creates neither a
        # draw trigger nor block without block cards and incoming damage.
        kept = 0.0
        if self.retained:
            played = sum(n * plays[id(c)] for c, n in self.copies)
            kept = min(self.retained, max(0.0, drawn - played))
        kept_block += 0.04 * kept * min(incoming, powered_block)
        return {
            # Orb and ValueProp.Unpowered damage ignore Strength, Vigor,
            # Vulnerable and Weak.
            "frontload": (
                totals.single + totals.all + totals.random + vigor + aim_bonus + dislike_bonus
                + (totals.strength_flat + temp_strength) * attack_hits
            ) * amplify * (1.0 - float(params["weak_damage_reduction"]) * situation.player_weak)
            + totals.unpowered_single + totals.unpowered_all + totals.unpowered_random
            + totals.poison_single + totals.poison_all
            + totals.orb_single + totals.orb_all + totals.orb_random
            # Osty attacks are powered (Vulnerable applies) but use Osty's
            # Strength, not the player's; Doom stands in for damage.
            + (totals.osty_single + totals.osty_all + totals.osty_random) * amplify
            + totals.doom_single + totals.doom_all,
            "aoe": (
                totals.all + totals.unpowered_all + totals.poison_all + totals.orb_all
                + totals.osty_all + totals.doom_all
            ) * situation.extra_enemies,
            "defense": (
                powered_block * (1.0 - float(params["frail_block_reduction"]) * situation.player_frail)
                + totals.unpowered_block
                + kept_block + totals.heal - totals.hp_loss
                # Die For You: Osty takes the unblocked attack damage, up to
                # the HP summoned for it.
                + min(totals.summoned, max(0.0, incoming - effective_block))
                # Buffer: each use negates one hit's unblocked damage.
                + max(0.0, incoming - effective_block) * min(turns, sum(
                    float(m.get("uses") or 0.0) * w for m, w in self.modifiers
                    if m["modifier"] == "hp_loss_negate"
                )) / turns
                # Enemy Strength lost: less attack damage, never below none.
                + min(incoming, totals.weaken_turn + totals.weaken_rate * growth)
                + (totals.dexterity_flat + totals.dexterity_rate * growth) * block_instances
                + float(params["weak_damage_reduction"]) * situation.incoming_attack
                * min(1.0, totals.weak)
            ),
            "scaling": totals.strength_rate * growth * attack_hits * amplify,
            # Extra cards seen per turn beyond the base hand. Deck size is
            # not counted here: it already lowers every card's per-turn rate.
            "cycle": max(0.0, drawn - float(params["hand_size"])) + 0.20 * kept,
            "energy": (supply + 0.04 * kept * min(demand, supply)) / demand if demand > 0 else float(params["satisfaction_cap"]),
        }


def deck_capabilities(
    cards: Sequence[Optional[CardProfile]],
    relics: Sequence[RelicProfile],
    situation: Situation,
    params: Mapping,
) -> tuple[Dict[str, float], tuple[str, ...]]:
    """Expected per-turn capabilities; unknown cards only take a deck slot."""

    return _Engine(cards, relics, situation, params).run()
