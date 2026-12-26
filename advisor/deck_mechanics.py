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
from typing import Dict, List, Mapping, Optional, Sequence

# Preserve the original import surface, including private helpers used by simulations and tests.
from advisor.mechanics.helpers import (
    POISSON_TERMS,
    _expected_completions,
    _expected_taken,
    _has_zero_x_effect,
    _held_share,
    _needs_resolution,
    _normal_loss,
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

from advisor.mechanics.estimates import _Estimates
from advisor.mechanics.settlement import _DUP_OWNER, _Settlement, _Totals

FEEDBACK_PASSES = 3
_MISSING = object()


class _Engine(_Estimates, _Settlement):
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
        self.opening_blanks = set()
        mechanic_sources = (
            [m for relic in relics for m in relic.combat_mechanics]
            + [m for relic in relics for use in relic.powers for m in use.mechanics]
            + [m for card in owners for use in card.powers for m in use.mechanics]
        )
        for mechanic in mechanic_sources:
            effect = mechanic.get("effect") or {}
            if effect.get("kind") == "generate":
                profile = effect["profile"]
                if (mechanic.get("when") == "combat_start" and effect["destination"] == "draw"
                        and profile.cost is None and profile.ethereal):
                    self.opening_blanks.add(id(profile))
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
        self.penalties = [
            (key, c, n) for key, c, n in self.entries
            if c.held_hp_loss or c.draw_energy_loss or c.held_weak or c.held_frail
        ]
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
            or any(
                (mechanic.get("effect") or {}).get("kind") in {"upgrade_cards", "tutor", "add_keyword"}
                for mechanic in mechanic_sources
            )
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
        self.relic_mechanics = []
        self.counter_gaps = []
        turns = situation.fight_turns
        for relic in relics:
            for m in relic.combat_mechanics:
                weight = 1.0
                uses = m.get("uses")
                if (uses is not None and isinstance(uses, Mapping)) or m.get("limit") == "next_combat_only":
                    # The route mix counts fights remaining in this act. For
                    # owned relics the initial window is only an upper bound.
                    fights = max(1.0, sum(situation.fight_mix.values()))
                    window = uses["combats"] if uses is not None else 1
                    weight = min(1.0, window / fights)
                    self.counter_gaps.append(f"relic_runtime_counter_unknown:{relic.relic_id}")
                elif m.get("counter") == "run":
                    # Events and turn schedules already use rate/every and
                    # 1/every_turns. Only per-hit modifiers need a weight.
                    if m.get("modifier") == "damage":
                        weight = 1.0 / m["every"]
                    self.counter_gaps.append(f"relic_runtime_counter_unknown:{relic.relic_id}")
                self.relic_mechanics.append((m, weight, None))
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
        previous = _Totals()
        for _ in range(FEEDBACK_PASSES):
            totals = _Totals()
            base_energy = float(self.params["base_energy"]) + self._modifier_total("max_energy")
            upgraded_share = self._draw(previous)
            plays, demand = self._allocate_plays(totals, previous, base_energy, upgraded_share)
            self._settle(totals, previous, plays, base_energy)
            previous = totals
            self.last_plays = plays
            if self.power_cards:
                self._activate(plays, self.pass_drawn)
        return (
            self._capabilities(totals, self.pass_drawn, self.pass_size, self.supply, demand, plays),
            tuple(dict.fromkeys((*self.counter_gaps, *totals.gaps))),
        )

    def _draw(self, previous: _Totals) -> float:
        """Update draw rates for deck and virtual cards, returning the upgraded share."""
        turns = self.situation.fight_turns
        previous_plays, extra_draw = self.last_plays, previous.draw
        hand = float(self.params["hand_size"]) + self._modifier_total("hand_draw")
        self.no_draw = any(m["modifier"] == "no_draw_during_turn" and w >= 1.0 for m, w in self.modifiers)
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
            for key, (_, destination) in self.mechanic_made.items()
            if destination != "hand" and key not in self.opening_blanks
        ) + self.situation.status_cards * elapsed
        if previous.status_exhausts > 0:
            piled -= self._status_removed(previous, previous_plays, elapsed)
        # Played once_per_fight cards (Powers/Exhaust) leave the deck after
        # their first play; non-Status exhaust_other effects thin basic/Curse
        # cards across subsequent cycles. Average draw rate across cycle 1
        # (full deck) and later cycles (thinned deck) so turn-1 dilution stays
        # strictly responsive to added cards.
        base_size = self.size + piled
        drawn = max(1.0, min(base_size, hand + (0.0 if self.no_draw else extra_draw)))
        self.blank_draws = 0.0
        if self.opening_blanks:
            # Unplayable Ethereal cards shuffled in at the start cost one
            # draw each, at most once per fight. Long decks may not cycle.
            blanks = sum(previous.generated.get(k, 0.0) for k in self.opening_blanks) * turns
            blank_exposure = min(1.0, turns * drawn / (base_size + blanks))
            self.blank_draws = blanks * blank_exposure / turns
        first_cycle = min(turns, (base_size / max(drawn, 1.0) + 1.0) / 2.0)
        once_thinned = sum(
            min(1.0, previous_plays.get(id(c), 0.0) * turns)
            for c in self.known if c.once_per_fight
        )
        thinable = float(sum(
            1 for c in self.known if c.card_type in {"Curse", "Status"} or c.rarity == "basic"
        ))
        other_thinned = (
            min(thinable, previous.non_status_exhausts * elapsed)
            if previous.non_status_exhausts > 0.0 and thinable > 0.0 else 0.0
        )
        later_size = max(1.0, base_size - once_thinned - other_thinned)
        c1_share = min(1.0, first_cycle / turns)
        eff_draw = max(0.0, drawn - self.blank_draws)
        per_turn = (
            c1_share * min(1.0, eff_draw / base_size)
            + (1.0 - c1_share) * min(1.0, eff_draw / later_size)
        )
        size = base_size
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
            # First forge creates Sovereign Blade in hand; after play it cycles
            # through the discard/draw piles at the deck's normal draw rate.
            created = 1.0 - math.exp(-previous.forge_events * turns)
            first_forge = min(turns, 1.0 / max(previous.forge_events, 1e-6))
            after_forge = max(0.0, (turns - first_forge) / turns)
            rates[id(self.blade)] = min(1.0, created * (1.0 / turns + per_turn * after_forge))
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
            elif key in self.opening_blanks:
                rates[key] += created * blank_exposure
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
        return upgraded_share

    def _allocate_plays(
        self, totals: _Totals, previous: _Totals, base_energy: float, upgraded_share: float,
    ) -> tuple[Dict[int, float], float]:
        """Apply exposure costs, resource budgets and play limits before settlement."""
        turns, drawn, rates = self.situation.fight_turns, self.pass_drawn, self.rates
        extra_energy, star_supply = previous.energy, previous.stars
        previous_discards, previous_chosen = previous.discards, previous.chosen_discards
        max_turn_extra, max_turn_loss = previous.max_turn_extra, previous.max_turn_loss
        if previous.fixed_turn_energy:
            max_turn_extra += max(0.0, max(previous.fixed_turn_energy.values()))
            max_turn_loss += max(0.0, -min(previous.fixed_turn_energy.values()))
        play_limit = min(
            (float(m["max"]) for m, w in self.modifiers
             if m["modifier"] == "cards_per_turn_limit" and w >= 1.0),
            default=None,
        )
        # Passive costs use exposure, not plays (these cards cannot play).
        # Apply drain before allocating energy, once per pass.
        for key, card, count in self.penalties:
            exposure = count * rates[key]
            totals.hp_loss += exposure * card.held_hp_loss
            if card.held_weak and exposure:
                totals.self_weak += exposure * card.held_weak
            if card.held_frail and exposure:
                totals.self_frail += exposure * card.held_frail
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
        if previous.sly_granted > 0.0 and previous_discards > 0.0:
            # Granted Sly (e.g. Master Planner) lets discarded skills play for
            # free when the deck actually generates discards.
            skill_costs = [
                paid_energy[id(c)] for c in self.known
                if c.card_type == "Skill" and c.cost is not None and not c.x_cost and id(c) in paid_energy
            ]
            avg_skill_cost = sum(skill_costs) / len(skill_costs) if skill_costs else 1.0
            supply += min(previous.sly_granted, previous_discards) * avg_skill_cost * 0.75
        # A dead draw displaces an average opportunity to spend energy.
        # Do not reward it by reallocating its entire budget to other cards.
        if self.blank_draws:
            demand *= drawn / (drawn - self.blank_draws)
        energy_demand = demand + brick_demand
        # Smooth hand-cost variance around supply ~= demand using a constant
        # coefficient of variation when cards are sampled from a larger deck
        # (size > drawn). Depends only on r = supply / demand, preserving strict
        # stochastic dominance when any card becomes cheaper (e.g. 1->0 upgrade)
        # and invariance to adding unplayable bricks on energy-saturated decks.
        cv = 0.055 if self.pass_size > drawn + 1e-9 else 0.0
        if demand > 0.0 and cv > 0.0:
            ratio = supply / demand
            playable = max(0.0, min(1.0, 1.0 - cv * _normal_loss((ratio - 1.0) / cv)))
        else:
            playable = min(1.0, supply / demand) if demand > 0 else 1.0
        # Retained cards wait for flexible turns rather than confiscating
        # energy from defense/other plays; conserve total energy by sharing
        # the common playable rate (Retain keeps its selection/block-carry value).
        kept_share = playable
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
        return plays, energy_demand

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
        retained_total = self.retained + totals.retained_granted
        if retained_total > 0.0:
            played = sum(n * plays[id(c)] for c, n in self.copies)
            kept = min(retained_total, max(0.0, drawn - played))
        kept_block += 0.04 * kept * min(incoming, powered_block)
        eff_weak = min(1.0, situation.player_weak + totals.self_weak)
        eff_frail = min(1.0, situation.player_frail + totals.self_frail)
        weak_mult = 1.0 - float(params["weak_damage_reduction"]) * eff_weak
        powered_base = (
            totals.single + totals.all + totals.random + vigor + aim_bonus
            + (totals.strength_flat + temp_strength) * attack_hits
        ) * amplify * weak_mult
        unpowered_total = totals.unpowered_single + totals.unpowered_all + totals.unpowered_random
        poison_total = totals.poison_single + totals.poison_all
        orb_total = totals.orb_single + totals.orb_all + totals.orb_random
        osty_total = (totals.osty_single + totals.osty_all + totals.osty_random) * amplify
        doom_total = totals.doom_single + totals.doom_all
        # Conserved partition of turn-over-turn scaling damage vs immediate
        # frontload across all 6 character archetypes (zero double-counting
        # in fight_tempo's frontload + scaling sum).
        strength_scale = (totals.strength_once + totals.strength_rate * growth) * attack_hits * amplify * weak_mult
        forge_scale = min(totals.single + totals.all + totals.random, totals.forge_scaling) * amplify * weak_mult
        dislike_scale = dislike_bonus * amplify * weak_mult
        orb_scale = min(orb_total, totals.orb_scaling)
        poison_scale = min(poison_total, totals.poison_scaling)
        doom_scale = doom_total * max(0.0, (turns - 1.0) / turns) if turns > 1.0 else 0.0
        osty_scale = osty_total * min(0.6, growth / max(1.0, turns)) if totals.summon_events > 0.0 else 0.0
        power_scale = min(max(0.0, powered_base + unpowered_total - forge_scale), totals.power_scaling)
        frontload = max(
            0.0,
            powered_base + unpowered_total + poison_total + orb_total + osty_total + doom_total
            - forge_scale - orb_scale - poison_scale - doom_scale - osty_scale - power_scale,
        )
        scaling = (
            strength_scale + forge_scale + dislike_scale + orb_scale
            + poison_scale + doom_scale + osty_scale + power_scale
        )
        return {
            # Orb and ValueProp.Unpowered damage ignore Strength, Vigor,
            # Vulnerable and Weak.
            "frontload": frontload,
            "aoe": (
                totals.all + totals.unpowered_all + totals.poison_all + totals.orb_all
                + totals.osty_all + totals.doom_all
            ) * situation.extra_enemies,
            "defense": (
                powered_block * (1.0 - float(params["frail_block_reduction"]) * eff_frail)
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
                + (totals.dexterity_flat + totals.dexterity_once + totals.dexterity_rate * growth) * block_instances
                + float(params["weak_damage_reduction"]) * situation.incoming_attack
                * min(1.0, totals.weak)
            ),
            "scaling": scaling,
            # Extra cards seen per turn beyond the base hand. Deck size is
            # not counted here: it already lowers every card's per-turn rate.
            "cycle": max(0.0, drawn - self.blank_draws - float(params["hand_size"])) + 0.20 * kept,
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
