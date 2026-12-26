"""Per-pass pile, upgrade and conditional-effect estimates for the deck engine."""

from __future__ import annotations

import math
from typing import Mapping, Optional

from advisor.mechanics.helpers import _expected_taken, _held_share, _poisson_at_least, _schedule
from advisor.mechanics.profiles import CardProfile
from advisor.mechanics.schema import MELODY_TAGS, ORB_TYPES, _is_unpowered_damage
from advisor.mechanics.settlement import _Totals


class _Estimates:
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
            if destination != "hand" and key not in self.opening_blanks and profile.card_type == "Status"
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

    def _matches_tutor_filter(self, card: CardProfile, flt: Mapping) -> bool:
        if "card_type" in flt:
            ct = flt["card_type"]
            if isinstance(ct, (list, tuple)):
                if card.card_type not in ct:
                    return False
            elif card.card_type != ct:
                return False
        if "tag" in flt and flt["tag"] not in card.tags:
            return False
        if "card" in flt and card.card_id != str(flt["card"]).upper():
            return False
        if "x_cost" in flt and card.x_cost != bool(flt["x_cost"]):
            return False
        if "cost" in flt:
            c_cost = self._cost(card)
            if c_cost is None or abs(c_cost - float(flt["cost"])) > 1e-9:
                return False
        return True

    def _tutor_takes(
        self, effect: Mapping, card: Optional[CardProfile], *, moment: str = "play",
    ) -> float:
        """Cards a filtered move from draw, discard, or any non-hand pile into
        hand finds (Locked In, Secret Technique, Secret Weapon, All For One,
        Summon Forth, Aggression). Zero when the deck has no matching cards."""

        flt = effect.get("filter") or {}
        if not flt:
            return 0.0
        scope = effect.get("scope") or "draw"
        matching = sum(1.0 for c in self.known if self._matches_tutor_filter(c, flt))
        own = 0.0
        if card is not None and id(card) in self.known_set:
            own = 1.0
            if self._matches_tutor_filter(card, flt):
                matching = max(0.0, matching - 1.0)
        denom = max(1.0, self.pass_size - own)
        if scope == "any_non_hand":
            non_hand_share = max(0.0, self.pass_size - self.pass_drawn) / max(1.0, self.pass_size)
            mean = matching * non_hand_share
            if (
                self.blade is not None
                and self._matches_tutor_filter(self.blade, flt)
                and (self.forge_bonus > 0.0 or self.rates.get(id(self.blade), 0.0) > 0.0)
            ):
                blade_exists = min(1.0, self.rates.get(id(self.blade), 0.0) * self.situation.fight_turns)
                mean += blade_exists * max(0.0, 1.0 - self.per_turn)
        elif scope == "discard":
            turns = self.situation.fight_turns
            pile = self.estimates.get("discard_pile", max(0.0, self.pass_size - self.pass_drawn) / 2.0)
            if moment == "turn_start":
                pile *= max(0.0, turns - 1.0) / max(1.0, turns)
            mean = pile * matching / denom
        else:
            pile = self.estimates.get("draw_pile", max(0.0, self.pass_size - self.pass_drawn) / 2.0)
            mean = pile * matching / denom
        if effect.get("choice") == "all" or effect.get("count") == "all":
            return min(mean, self.estimates.get("hand_space", 10.0))
        return _expected_taken(float(effect.get("count") or 0.0), mean)

    def _draw_pile_takes(self, effect: Mapping, card: CardProfile) -> float:
        return self._tutor_takes(effect, card)

    def _add_keyword_targets(
        self,
        effect: Mapping,
        card: Optional[CardProfile],
        *,
        trigger_filter: Optional[Mapping] = None,
    ) -> float:
        """Expected cards receiving a granted keyword (Retain, Sly, Ethereal)."""

        kw = effect.get("keyword")
        flt = effect.get("filter") or {}
        if effect.get("card") == "the played card":
            tf = trigger_filter or {}
            ct = tf.get("card_type")
            pool = [c for c in self.known if ct is None or c.card_type == ct]
            if not pool:
                return 0.0
            eligible = sum(1 for c in pool if not (
                (kw == "Sly" and c.sly) or (kw == "Retain" and c.retain) or (kw == "Ethereal" and c.ethereal)
            ))
            return eligible / len(pool)
        ct = flt.get("card_type")
        not_kw = flt.get("not_keyword") or (kw if flt.get("not_already_sly_this_turn") else None)

        def _eligible(c: CardProfile) -> bool:
            if ct is not None and c.card_type != ct:
                return False
            if not_kw == "Retain" and c.retain:
                return False
            if not_kw == "Sly" and c.sly:
                return False
            if not_kw == "Ethereal" and c.ethereal:
                return False
            return True

        matching = sum(1.0 for c in self.known if _eligible(c))
        own = 0.0
        if card is not None and id(card) in self.known_set:
            own = 1.0
            if _eligible(card):
                matching = max(0.0, matching - 1.0)
        mean = self.estimates["hand_size"] * matching / max(1.0, self.pass_size - own)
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
            "ethereal_cards_played_this_combat": (
                sum(n * last.get(id(c), 0.0) for c, n in self.copies if c.ethereal)
                + previous.ethereal_granted * 0.5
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
            "strength": previous.strength_flat + previous.strength_rate * elapsed + previous.strength_once,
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
            resolved["amount"] = self._tutor_takes(effect, card)
        elif effect.get("kind") == "add_keyword":
            resolved["resolved_count"] = self._add_keyword_targets(effect, card)
        elif effect.get("kind") == "top_deck" and effect.get("scope") == "discard":
            resolved["moved"] = _expected_taken(
                float(effect.get("count") or 0.0), self.estimates["discard_pile"],
            )
        elif effect.get("filter") and "count_scale" not in effect:
            resolved["count"] = self._hand_takes(effect, card)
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
        # Energy left after paying for this card when played at the start of the turn.
        estimates["energy_after_cost"] = max(0.0, self.supply - (self._cost(card) or 0.0))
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
