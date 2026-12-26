"""Settle playable cards, modifiers, triggers and orbs into per-turn totals."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

from advisor.mechanics.helpers import (
    _expected_taken, _poison_dealt, _poisson_at_least, _schedule, _triggers_per_turn,
)
from advisor.mechanics.profiles import CardProfile
from advisor.mechanics.schema import (
    ENEMY_POWERS, MELODY_TAGS, ORB_TYPES, SELF_POWERS, _is_unpowered_damage,
)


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
    strength_once: float = 0.0
    strength_rate: float = 0.0
    dexterity_flat: float = 0.0
    dexterity_once: float = 0.0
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
    self_weak: float = 0.0
    self_frail: float = 0.0
    poison_single: float = 0.0
    poison_all: float = 0.0
    exhausts: float = 0.0
    ethereal_exhausts: float = 0.0
    non_status_exhausts: float = 0.0
    ethereal_granted: float = 0.0
    retained_granted: float = 0.0
    sly_granted: float = 0.0
    discards: float = 0.0
    chosen_discards: float = 0.0    # the player picks which card (Sly first)
    block_events: float = 0.0
    self_damage_events: float = 0.0
    temp_strength: float = 0.0
    focus_flat: float = 0.0
    focus_once: float = 0.0
    focus_rate: float = 0.0
    channels: Dict[str, float] = field(default_factory=dict)
    orb_passives: Dict[str, float] = field(default_factory=dict)
    evokes: float = 0.0
    evoke_consumes: float = 0.0
    slot_gain: float = 0.0
    orb_single: float = 0.0
    orb_all: float = 0.0
    orb_random: float = 0.0
    orb_scaling: float = 0.0
    forge_scaling: float = 0.0
    poison_scaling: float = 0.0
    power_scaling: float = 0.0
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


_DUP_OWNER = object()


class _Settlement:
    def _settle(
        self, totals: _Totals, previous: _Totals, plays: Mapping[int, float], base_energy: float,
    ) -> None:
        turns = self.situation.fight_turns
        elapsed = max(0.0, turns - 1.0) / 2.0
        drawn, played, x_value = self.pass_drawn, self.played, self.x_value
        previous_discards, block_estimate = previous.discards, previous.block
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
        first_turn = min(turns, (self.size / max(drawn, 1e-9) + 1.0) / 2.0)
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
                forge_added = 0.0
                if self.forge_bonus and kind == "damage":
                    blade = self.situation.sovereign_blade
                    if blade is not None and card.card_id == blade.card_id:
                        forge_added = self.forge_bonus
                        effect = {**effect, "amount": float(effect.get("amount") or 0.0) + self.forge_bonus}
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
                                if forge_added > 0.0:
                                    totals.forge_scaling += forge_added * hits * times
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
                if forge_added > 0.0 and kind == "damage" and applied_times > 0.0:
                    totals.forge_scaling += forge_added * self._hits(resolved, card_x) * applied_times
                if (self.all_targets and kind == "damage"
                        and resolved.get("target", "single") == "single"):
                    converted = applied_times * self.all_targets.get(card.card_id, 0.0)
                    self._apply(totals, {**resolved, "target": "all"}, converted, card_x)
                    applied_times -= converted
                once_share = None
                if (
                    card.once_per_fight
                    and kind == "apply_power"
                    and resolved.get("target") == "self"
                    and SELF_POWERS.get(resolved.get("power")) not in {None, "vigor", "aim", "stretch"}
                ):
                    played_prob = min(1.0, rate * turns) * chance * copies
                    start = 1.0 if card.innate else first_turn
                    once_share = played_prob * max(0.0, turns - start + 1.0) / turns
                self._apply(totals, resolved, applied_times, card_x, once_share=once_share)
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

    def _apply(
        self,
        totals: _Totals,
        effect: Mapping,
        times: float,
        x_value: Optional[float],
        persist_share: Optional[float] = None,
        from_event: bool = False,
        once_share: Optional[float] = None,
        power_event: bool = False,
    ) -> None:
        """Add ``times`` (per turn) applications of one effect.

        ``persist_share`` marks a one-off gain held for that share of the
        fight (combat start: 1). Self Strength/Dexterity then count as flat.
        ``once_share`` marks a played ``once_per_fight`` card's persistent
        self-power uptime across the fight.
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
        if kind == "apply_power" and effect.get("target") == "self":
            name = SELF_POWERS[effect["power"]]
            if persist_share is not None and name not in {"vigor", "aim", "stretch"}:
                setattr(totals, f"{name}_flat", getattr(totals, f"{name}_flat") + amount * persist_share)
                return
            if once_share is not None and name not in {"vigor", "aim", "stretch"}:
                setattr(totals, f"{name}_once", getattr(totals, f"{name}_once") + amount * once_share)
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
            if power_event and dealt > 0.0 and turns > 1.0:
                totals.power_scaling += dealt * (turns - 1.0) / turns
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
            if effect.get("upgrade_moved") and amount > 0.0:
                totals.upgrades += amount * times
        elif kind == "add_keyword":
            granted = float(effect.get("resolved_count") or 0.0) * times
            kw = effect.get("keyword")
            if kw == "Retain":
                totals.retained_granted += granted
            elif kw == "Sly":
                totals.sly_granted += granted
            elif kw == "Ethereal":
                totals.ethereal_granted += granted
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
            else:
                totals.non_status_exhausts += count * times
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
                immediate = min(dealt, max(0.0, amount) * times)
                totals.poison_scaling += max(0.0, dealt - immediate)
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
        if when == "energy_spent":
            return self.energy_spent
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
            elif effect.get("kind") == "tutor":
                effect = {**effect, "amount": self._tutor_takes(effect, None, moment=mechanic["when"])}
            elif effect.get("kind") == "add_keyword":
                effect = {
                    **effect,
                    "resolved_count": self._add_keyword_targets(
                        effect, None, trigger_filter=mechanic.get("filter"),
                    ),
                }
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
            is_power_event = owner is not None and mechanic["when"] in {"turn_start", "turn_end"}
            if mechanic["when"] == "turn_start" and persist is not None:
                self._apply(
                    totals, effect, times, None,
                    persist_share=persist * share, from_event=True, power_event=is_power_event,
                )
            else:
                self._apply(totals, effect, times, None, from_event=True, power_event=is_power_event)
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
        return totals.focus_flat + totals.focus_once + totals.focus_rate * growth + temporary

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
            dealt = value * times
            setattr(totals, f"orb_{target}", getattr(totals, f"orb_{target}") + dealt)
            # Focus-driven and Dark-charge growth above the 0-focus/age-0 base
            # moves into scaling (conserved against frontload).
            if "evoke_value" in state:
                base_val = float(state["evoke_value"].get("initial") or base)
            elif "passive_value" in state:
                initial = float(state["passive_value"].get("initial") or base)
                steps = max(1, int(round(age)))
                base_val = (
                    sum(max(0.0, initial - i) for i in range(steps)) / steps
                    if part == "passive" else 2.0 * max(0.0, initial - steps)
                )
            else:
                base_val = max(0.0, base)
            totals.orb_scaling += max(0.0, value - base_val) * times
        elif kind == "block":
            totals.block += value * times
            totals.block_events += times
        elif kind == "energy":
            totals.energy += value * times
            if times > 0.0 and value > 0.0 and peak_instances > 0.0:
                totals.max_turn_extra += value * peak_instances
        elif kind not in {None, "orb_evoke_gain"}:
            totals.gaps.append(f"orb_effect_unsupported:{kind}")
