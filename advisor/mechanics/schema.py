"""Supported assembly facts and validation rules for the deck engine."""

from __future__ import annotations

from typing import Mapping, Optional

SUPPORTED_EFFECTS = frozenset({
    "damage", "block", "draw", "energy", "apply_power", "hp_loss", "heal",
    "exhaust_self", "exhaust_other", "discard", "gain_stars",
    "channel_orb", "evoke_orb", "orb_slots", "orb_passive", "summon", "kill_osty",
    "doom_kill", "enemy_strength_down", "forge", "generate", "upgrade_cards",
    "arrow_slots", "dislodge_arrow", "top_deck", "tutor", "add_keyword",
})
SELF_POWERS = {
    "Strength": "strength", "Dexterity": "dexterity", "Vigor": "vigor", "Focus": "focus",
    "Aim": "aim", "Stretch": "stretch",
}
# Orb names on effects -> orb fact ids (orbs:<ID>).
ORB_TYPES = {"Lightning": "LIGHTNING_ORB", "Frost": "FROST_ORB", "Dark": "DARK_ORB",
             "Plasma": "PLASMA_ORB", "Glass": "GLASS_ORB"}
ENEMY_POWERS = {
    "Vulnerable": "vulnerable", "Weak": "weak", "Poison": "poison", "Doom": "doom",
    "DislikeYou": "dislike_you",
}
DAMAGE_TARGETS = frozenset({"single", "all", "random", "attacker", "evoke_targets", "debuffed enemy"})
EFFECT_KEYS = frozenset({
    "kind", "amount", "upgrade", "hits", "target", "power", "count", "choice", "per_x", "orb", "scope",
    # With ``per_x``: the upgraded card counts X + this (Tempest, Malaise).
    "bonus_if_upgraded",
    # Osty attacks (``source: osty``) and Fool arrow shots (``source: arrow``).
    "source", "aim_multiplier", "aim_multiplier_upgrade", "owner_only", "times", "multiply_if",
    # enemy_strength_down: until the enemy's turn ends, or for the combat.
    "lasting",
    # Power facts scale an effect by the stacks applied; ``powered: false`` and
    # ``unpowered: true`` mark ValueProp.Unpowered effects (no Strength/Vigor/
    # Vulnerable/Weak on damage; no Dexterity/Stretch/Frail on block).
    "amount_per_stack", "unpowered", "powered", "hits_upgrade", "hits_x",
    # Follow-up effect whose amount equals prior damage dealt by the same card.
    "amount_from",
    # generate: a named card a relic/power mechanic creates (resolved profile).
    "profile", "destination",
    # Enemy block is not modeled, so "cannot be blocked" changes nothing here.
    "unblockable",
    # State-dependent amounts (see ``_Engine._resolve``); *_text keeps the
    # reviewer's wording of the same rule.
    "scale", "hits_scale", "count_scale", "times_scale", "condition", "amount_text", "hits_text",
    # Timing notes that do not change per-turn expectations.
    "deferred_to", "timing",
})
AMOUNT_FROM_KINDS = frozenset({"apply_power", "block", "heal", "damage", "hp_loss", "forge"})
# Game-state quantities an amount may scale with, estimated per play.
SCALE_SOURCES = frozenset({
    "exhaust_pile", "block", "enemy_vulnerable", "strength", "strike_cards",
    "hand_size", "hp_loss_events", "non_attack_in_hand", "attack_draw_chain",
    "own_previous_plays", "condition", "osty_current_hp", "osty_max_hp",
    # Estimated from the previous pass and the deck (see ``_estimate``).
    "orb_count", "distinct_orb_types", "ethereal_cards_played_this_combat",
    "stars_gained_this_turn", "cards_drawn_this_turn_outside_hand_draw", "target_doom",
    "target_doom_div_10", "status_cards_in_combat", "discard_pile",
    "cards_generated_this_combat", "prior_hits_on_target_this_turn",
    # Per card (see ``_resolve``).
    "attacks_played_this_turn", "skills_played_this_turn", "osty_attacks_this_turn",
    "other_osty_attack_cards", "times_drawn_this_combat", "star_cost_cards", "x_value",
    "enemies_killed_by_this_card", "energy_after_cost", "own_exhausted_damage",
    # Fool melodies.
    "melodies_this_turn", "melodies_held", "melody_cards_in_combat", "cho_or_ki_cards_in_combat",
    # From the previous pass at an average moment (see ``_estimate``).
    "cards_drawn_this_combat", "draw_pile", "target_debuff_types", "discards_this_turn",
    "hand_space", "enemy_count", "orbs_channeled_this_combat", "lightning_channeled_this_combat",
    "cards_played_this_combat",
    "energy_spent_this_turn", "skills_in_hand",
})
EFFECT_CONDITIONS = frozenset({
    "target_has_power", "exhaust_pile_at_least", "lost_hp_this_turn",
    "card_exhausted_this_turn", "target_alive", "osty_alive",
    "target_impaled", "target_impaled_at_play_start", "has_arrow", "shot_succeeded",
    "melody_played_this_turn", "any_melody_held", "melodies_this_turn_at_least",
    "target_intends_attack", "draw_pile_empty", "drawn_card_type", "cards_played_this_turn_at_most",
})
NUMERIC_EFFECT_KEYS = ("amount", "upgrade", "hits", "count", "amount_per_stack", "hits_upgrade", "aim_multiplier", "aim_multiplier_upgrade", "times")
# Effects that act on a set of cards and may restrict it with ``filter``
# (see ``_card_set_unsupported``); they have no amount, only a count.
CARD_SET_EFFECTS = frozenset({"exhaust_other", "discard", "upgrade_cards"})
# Count sources that only count cards of one type: a filter on that type is
# already part of the count (Flak Cannon: every Status card in combat).
TYPED_COUNT_SOURCES = {"status_cards_in_combat": "Status"}
# get_MaxUpgradeLevel is 0 for every reviewed Status, Curse and Quest card;
# every other card keeps CardModel's default of 1, and IsUpgradable is
# CurrentUpgradeLevel < MaxUpgradeLevel.
NOT_UPGRADABLE_TYPES = frozenset({"Status", "Curse", "Quest"})
# Piles an in-fight upgrade picks from; ``all_combat`` is every pile.
UPGRADE_SCOPES = frozenset({"hand", "draw", "discard", "all_combat"})
# A value written as text needs its structured scale to be counted in full.
VALUE_TEXT_KEYS = {
    "amount_text": "scale", "hits_text": "hits_scale",
    "count_text": "count_scale", "times_text": "times_scale",
}
# Effects that only ever act on the card's owner.
SELF_ONLY_EFFECTS = frozenset({"block", "draw", "energy", "heal", "hp_loss"})
POWER_EFFECT_KEYS = frozenset({"kind", "power", "amount", "upgrade", "target"})
# Keywords the engine accounts for. Eternal (cannot leave the deck) and
# Unplayable (no cost) need nothing more inside a fight.
MODELED_KEYWORDS = frozenset({"Exhaust", "Ethereal", "Sly", "Retain", "Innate", "Eternal", "Unplayable"})
POWER_DURATIONS = frozenset({"combat", "this_turn", "turns_decrement"})
# One-shot powers that fire once at the owner's next turn start.
NEXT_TURN_MARKS = frozenset({"next_own_turn", "next own turn only"})
NEXT_TURN_DROP = ("turns", "limit", "timing", "turns_relative_to")
SUPPORTED_WHEN = frozenset({
    "combat_start", "turn_start", "turn_end", "card_played", "card_exhausted",
    "card_discarded", "shuffle", "damage_received", "enemy_died", "block_gained",
    "card_drawn", "damage_dealt", "orb_evoked",
    "arrow_shot", "arrow_impaled", "arrow_dislodged",
    "card_generated", "power_applied", "stars_gained", "stars_spent",
    "energy_spent",
})
SUPPORTED_CONDITIONS = frozenset({
    "no_block", "per_card_in_hand", "hand_empty", "block_at_least",
    "hp_ratio_at_most", "no_card_type_played_this_turn",
    "cards_played_this_turn_at_most", "no_potions", "turn_at_least",
    "unblocked_damage", "during_own_turn", "caused_by_ethereal", "block_gained_above",
    # Always true for an attack that has a dealer.
    "has_dealer", "attacker_exists",
    # Fool melody and arrow trigger conditions.
    "melodies_played_this_turn", "all_melodies_completion", "exclude_complete_at_application",
    "target_impaled",
})
MECHANIC_KEYS = frozenset({
    "when", "filter", "every", "counter", "limit", "condition", "effect",
    "turns", "every_turns", "turns_from",
    # Order within a turn (before/after the hand draw, before/after the card
    # resolves); per-turn expectations do not depend on it.
    "timing",
})
SCHEDULE_KEYS = frozenset({"turns", "every_turns", "turns_from"})
# Fields each supported modifier understands; anything else is unsupported.
MODIFIER_FIELDS = {
    "hand_draw": {"add", "filter"} | SCHEDULE_KEYS,
    "max_energy": {"add", "filter"} | SCHEDULE_KEYS,
    "damage": {"add", "multiply", "filter"} | SCHEDULE_KEYS,
    "block": {"multiply", "filter", "limit"},
    "energy_cost": {"add", "filter"},
    "retain_hand": set(),
    "card_target": {"filter", "target", "set"},
    "cards_per_turn_limit": {"max"},
    "no_draw_during_turn": set(),
    "keep_block": {"max"},
    "strength": {"add"},  # temporary Strength on the owner
    "focus": {"add"},     # temporary Focus on the owner
    # Extra free plays: ``uses`` matching plays per turn, or every match.
    "card_play_count": {"add", "filter", "uses", "counter", "applies_to"},
    "hp_loss_negate": {"uses", "filter"},
    "card_added_to_deck": {"filter", "upgrade"},
}
# Card-level triggers that fire between fights (quest and curse counters).
RUN_ONLY_WHEN = frozenset({"combat_end", "room_entered", "rest_site", "map_generated", "quest_complete"})
CARD_FILTER_KEYS = frozenset({
    "card_type", "tag", "min_cost", "upgraded", "x_cost", "owner_card", "card",
    "owner",
})
# Filters on an attack: the hit that is dealt or received.
ATTACK_FILTER_KEYS = frozenset({
    "powered_attack", "powered_attack_or_card", "dealer", "from_arrow", "target_has_power",
})
MELODY_TAGS = ("Wah", "Cho", "Ki")
COUNTERS = frozenset({None, "turn", "combat", "run"})
LIMITS = frozenset({None, "once_per_turn", "once_per_combat", "once_per_melody_reset_index"})
# Generated cards: a named card sent to a pile. Pools, chosen copies and
# dynamic counts stay gaps until their distribution is modeled.
ADD_CARD_KEYS = frozenset({
    "kind", "card", "pool", "filter", "choice", "choose_from", "distinct",
    "count", "count_upgrade", "upgrade", "destination", "free", "position",
    "copy_of_self", "upgraded_if_self_upgraded", "upgraded_if_this_upgraded",
    "upgraded_generated", "add_keyword",
})
ADD_KEYWORD_SUPPORTED = frozenset({"Retain", "Sly", "Ethereal"})
ADD_KEYWORD_FILTER_KEYS = frozenset({"card_type", "not_keyword", "not_already_sly_this_turn"})
TUTOR_FILTER_KEYS = frozenset({"card_type", "tag", "cost", "x_cost", "card"})
ADD_CARD_DESTINATIONS = frozenset({"hand", "draw", "discard"})
# Choosing cards from a pile into the hand: at least worth drawing as many.
MOVE_TO_HAND_KEYS = frozenset({
    "kind", "choice", "count", "count_upgrade", "destination", "to", "from", "source", "position",
})
# Transforms (CardCmd.Transform): cards of the hand or draw pile replaced by
# a named card for the rest of the fight (see ``_transformed``).
TRANSFORM_KEYS = frozenset({
    "kind", "choice", "count", "filter", "into", "scope",
    "upgraded_if_self_upgraded", "upgraded_result_if_upgraded",
})


def _is_unpowered_damage(effect: Mapping) -> bool:
    """Whether a damage effect is ValueProp.Unpowered (ignores Strength/Vigor/
    Vulnerable/Weak and damage modifiers)."""

    return effect.get("powered") is False or bool(effect.get("unpowered"))


def effect_unsupported(effect: object) -> Optional[str]:
    """Why the engine cannot convert one effect, or ``None``."""

    if not isinstance(effect, Mapping):
        return "effect:missing"
    kind = effect.get("kind")
    if kind not in SUPPORTED_EFFECTS:
        return f"effect:{kind}"
    # ``*_text`` keys keep the reviewer's wording next to the structured
    # base case; a value given only as text stays non-numeric and is rejected.
    allowed = (
        EFFECT_KEYS
        | ({"filter"} if kind in (CARD_SET_EFFECTS | {"tutor", "add_keyword"}) else frozenset())
        | ({"keyword", "duration", "card"} if kind == "add_keyword" else frozenset())
    )
    extra = {key for key in set(effect) - allowed if not key.endswith("_text")}
    if extra:
        return f"effect_key:{sorted(extra)[0]}"
    if kind in SELF_ONLY_EFFECTS and effect.get("target") not in (None, "self"):
        return f"effect_target:{kind}:{effect.get('target')}"
    if kind in CARD_SET_EFFECTS:
        reason = _card_set_unsupported(effect)
        if reason:
            return reason
    if kind == "tutor":
        reason = _tutor_unsupported(effect)
        if reason:
            return reason
    if kind == "add_keyword":
        reason = _add_keyword_unsupported(effect)
        if reason:
            return reason
    for key in NUMERIC_EFFECT_KEYS:
        value = effect.get(key)
        if key == "hits" and value == "X" and effect.get("per_x"):
            continue  # one hit per energy spent (Whirlwind, Skewer)
        if key == "times" and value == "X" and effect.get("per_x"):
            continue  # repeated X times (Brace)
        if key == "count" and value == "all" and kind in {"upgrade_cards", "dislodge_arrow", "tutor"}:
            continue  # every upgradable card in scope / every owner arrow on target / every matching tutor card
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            return f"effect_value:{key}"
    if "owner_only" in effect and kind != "dislodge_arrow":
        return "effect_key:owner_only"
    if "powered" in effect and (kind != "damage" or not isinstance(effect.get("powered"), bool)):
        return "effect_key:powered"
    if "amount_from" in effect and (
        effect.get("amount_from") != "damage_dealt" or kind not in AMOUNT_FROM_KINDS
    ):
        return "effect_key:amount_from"
    if ("aim_multiplier" in effect or "aim_multiplier_upgrade" in effect) and (
        kind != "damage" or effect.get("source") != "arrow"
    ):
        return "effect_key:aim_multiplier"
    if "times" in effect and not (
        (kind == "block" and isinstance(effect.get("times"), (int, float)) and not isinstance(effect.get("times"), bool))
        or (effect.get("times") == "X" and effect.get("per_x"))
    ):
        return "effect_key:times"
    multiply_if = effect.get("multiply_if")
    if multiply_if is not None:
        if (
            not isinstance(multiply_if, Mapping)
            or set(multiply_if) != {"condition", "multiply"}
            or not isinstance(multiply_if.get("condition"), Mapping)
            or isinstance(multiply_if.get("multiply"), bool)
            or not isinstance(multiply_if.get("multiply"), (int, float))
        ):
            return "effect_key:multiply_if"
    for key in ("scale", "hits_scale", "count_scale"):
        scale = effect.get(key)
        if scale is not None and (not isinstance(scale, Mapping) or scale.get("per") not in SCALE_SOURCES):
            return f"{key}:unsupported"
    times_scale = effect.get("times_scale")
    if times_scale is not None:
        if (
            kind != "block"
            or not isinstance(times_scale, Mapping)
            or set(times_scale) - {"per", "base", "factor", "min"}
            or times_scale.get("per") not in SCALE_SOURCES
            or isinstance(times_scale.get("base", 0), bool)
            or not isinstance(times_scale.get("base", 0), (int, float))
            or isinstance(times_scale.get("factor", 1), bool)
            or not isinstance(times_scale.get("factor", 1), (int, float))
            or ("min" in times_scale and (
                isinstance(times_scale["min"], bool)
                or not isinstance(times_scale["min"], (int, float))
            ))
        ):
            return "times_scale:unsupported"
    for condition in (
        effect.get("condition") or {},
        (effect.get("hits_scale") or {}).get("condition") or {},
        (multiply_if.get("condition") if isinstance(multiply_if, Mapping) else None) or {},
    ):
        for key, value in condition.items():
            if key not in EFFECT_CONDITIONS:
                return f"condition:{key}"
            if key == "drawn_card_type" and (not isinstance(value, str) or not value):
                return f"condition:{key}"
            if key == "cards_played_this_turn_at_most" and (type(value) is not int or value < 0):
                return f"condition:{key}"
            if key == "target_has_power" and value not in {"Vulnerable", "Weak"}:
                return f"condition:{key}:{value}"
            if key in {"melody_played_this_turn", "any_melody_held"}:
                tags = value if isinstance(value, list) else [value]
                if not tags or any(t not in MELODY_TAGS for t in tags):
                    return f"condition:{key}"
            if key in {"target_intends_attack", "draw_pile_empty"} and not isinstance(value, bool):
                return f"condition:{key}"
    if kind == "damage" and (effect.get("target") or "single") not in DAMAGE_TARGETS:
        return f"effect_target:{effect.get('target')}"
    if kind in {"exhaust_other", "discard"} and effect.get("choice") not in {None, "random", "choose"} and not (
        effect.get("choice") == "all" and effect.get("count_scale")
    ):
        # ``all`` needs the count from its source (all cards in hand, every
        # Status card); without one the count would be taken as one card.
        return f"effect_choice:{effect.get('choice')}"
    if kind in {"channel_orb", "orb_passive"}:
        if effect.get("orb") not in ORB_TYPES:
            return f"orb:{effect.get('orb')}"
        if kind == "channel_orb" and effect.get("target") not in {None, "self"}:
            return f"orb_target:{effect.get('target')}"
        if kind == "orb_passive" and effect.get("scope") != "all_of_type":
            return f"orb_scope:{effect.get('scope')}"
    if effect.get("source") not in ({None, "hand"} if kind == "add_keyword" else {None, "osty", "arrow"}):
        return f"effect_source:{effect.get('source')}"
    if kind == "summon" and effect.get("target") not in {None, "self"}:
        return f"summon_target:{effect.get('target')}"
    if kind == "evoke_orb" and (effect.get("orb") != "next" or not (
        isinstance(effect.get("count"), (int, float)) or effect.get("count_scale")
    )):
        return "evoke_orb:unsupported"
    if kind == "apply_power":
        power, target = effect.get("power"), effect.get("target")
        if target in {"damaged_creature", "damaged enemy"}:
            target = "enemy"
        if not ((target == "self" and power in SELF_POWERS)
                or (target in {"enemy", "all_enemies"} and power in ENEMY_POWERS)):
            return f"power:{power}:{target}"
    return None


def _card_set_unsupported(effect: Mapping) -> Optional[str]:
    """Why an effect on a set of cards (exhaust, discard, upgrade) is not
    convertible, or ``None``.

    exhaust_other / discard: ``filter`` may only restrict the card type. A
    fixed count then picks from the matching cards in hand (``random`` or
    ``choose``); a count from a source must be a source that counts that
    type only, so the filter is already in the count.

    upgrade_cards: a pile in ``UPGRADE_SCOPES``, a fixed count or ``all``,
    and at most the ``upgradable`` filter every in-fight upgrade applies
    anyway (IsUpgradable). Counts that follow the fight state, conditions
    and other scopes (the played card, a generated card) stay gaps.
    """

    kind = effect.get("kind")
    flt = effect.get("filter")
    if kind == "upgrade_cards":
        if flt is not None and flt != {"upgradable": True}:
            return "upgrade_cards:filter"
        if effect.get("scope") not in UPGRADE_SCOPES:
            return f"upgrade_cards:scope:{effect.get('scope')}"
        if effect.get("choice") not in {None, "random", "choose", "all"}:
            return f"upgrade_cards:choice:{effect.get('choice')}"
        if any(effect.get(key) for key in ("scale", "hits_scale", "count_scale", "condition")):
            return "upgrade_cards:dynamic"
        count = effect.get("count")
        if effect.get("scope") == "all_combat" and count != "all":
            return "upgrade_cards:count"
        if count != "all" and (isinstance(count, bool) or not isinstance(count, (int, float))):
            return "upgrade_cards:count"
        return None
    if flt is None:
        return None
    if not isinstance(flt, Mapping) or set(flt) != {"card_type"} or not isinstance(flt["card_type"], str):
        return "effect_filter:unsupported"
    scale = effect.get("count_scale")
    if scale:
        if not isinstance(scale, Mapping) or TYPED_COUNT_SOURCES.get(scale.get("per")) != flt["card_type"]:
            return "effect_filter:count_scale"
        return None
    count = effect.get("count")
    if effect.get("choice") not in {"random", "choose"} or isinstance(count, bool) or not isinstance(count, (int, float)):
        return "effect_filter:count"
    return None


def _tutor_unsupported(effect: Mapping) -> Optional[str]:
    scope = effect.get("scope")
    if scope not in {"draw", "discard", "any_non_hand"}:
        return f"tutor:scope:{scope}"
    choice = effect.get("choice")
    if choice not in {None, "choose", "random", "all"}:
        return f"tutor:choice:{choice}"
    count = effect.get("count")
    if choice == "all":
        if count not in {None, "all"}:
            return "tutor:count"
    elif isinstance(count, bool) or not isinstance(count, (int, float)) or count <= 0:
        return "tutor:count"
    flt = effect.get("filter")
    if not isinstance(flt, Mapping) or not flt or set(flt) - TUTOR_FILTER_KEYS:
        return "tutor:filter"
    if "card_type" in flt:
        ct = flt["card_type"]
        if not (isinstance(ct, str) or (isinstance(ct, list) and ct and all(isinstance(x, str) for x in ct))):
            return "tutor:filter:card_type"
    if "tag" in flt and not isinstance(flt["tag"], str):
        return "tutor:filter:tag"
    if "card" in flt and not isinstance(flt["card"], str):
        return "tutor:filter:card"
    if "cost" in flt and (isinstance(flt["cost"], bool) or not isinstance(flt["cost"], (int, float))):
        return "tutor:filter:cost"
    if "x_cost" in flt and not isinstance(flt["x_cost"], bool):
        return "tutor:filter:x_cost"
    return None


def _add_keyword_unsupported(effect: Mapping) -> Optional[str]:
    if effect.get("keyword") not in ADD_KEYWORD_SUPPORTED:
        return f"add_keyword:{effect.get('keyword')}"
    if effect.get("duration") not in {None, "this_turn", "combat"}:
        return f"add_keyword:duration:{effect.get('duration')}"
    if effect.get("card") not in {None, "the played card"}:
        return f"add_keyword:card:{effect.get('card')}"
    if effect.get("choice") not in {None, "choose", "random"}:
        return f"add_keyword:choice:{effect.get('choice')}"
    if effect.get("card") is None:
        if effect.get("source") != "hand":
            return f"add_keyword:source:{effect.get('source')}"
        count = effect.get("count")
        if isinstance(count, bool) or not isinstance(count, (int, float)) or count <= 0:
            return "add_keyword:count"
    flt = effect.get("filter")
    if flt is not None:
        if not isinstance(flt, Mapping) or set(flt) - ADD_KEYWORD_FILTER_KEYS:
            return "add_keyword:filter"
        if "card_type" in flt and not isinstance(flt["card_type"], str):
            return "add_keyword:filter:card_type"
    return None


def _unknowable(fact: Optional[Mapping], entity_key: str) -> tuple[str, ...]:
    """Gaps for the ``unknowable`` notes a reviewed fact carries.

    Notes whose sole uncertainty is already modeled by a supported structured
    condition on the entity's own effects (e.g. ``target_intends_attack`` backed
    by encounter attack-intent facts) are not emitted as false gaps.
    """

    if not fact or not fact.get("unknowable"):
        return ()
    effects = fact.get("effects") or ()
    mechanics = fact.get("mechanics") or ()
    models_attack_intent = any(
        isinstance(e, Mapping)
        and isinstance(e.get("condition"), Mapping)
        and "target_intends_attack" in e["condition"]
        for e in effects
    )
    models_doom_kill = any(
        isinstance(m, Mapping)
        and isinstance(m.get("effect"), Mapping)
        and m["effect"].get("kind") == "doom_kill"
        and isinstance(m.get("condition"), Mapping)
        and "owner_hp_at_most_stacks" in m["condition"]
        for m in mechanics
    )
    remaining = []
    for item in fact["unknowable"]:
        if (
            models_attack_intent
            and isinstance(item, Mapping)
            and "IntendsToAttack" in str(item.get("reason") or "")
        ):
            continue
        if (
            models_doom_kill
            and isinstance(item, Mapping)
            and "enemy dies" in str(item.get("what") or "").lower()
        ):
            continue
        remaining.append(item)
    if not remaining:
        return ()
    return (f"fact_unknowable:{entity_key}",)


def effect_text_only(effect: Mapping) -> Optional[str]:
    """A value written only as text: the structured number is a base case.

    ``amount_text`` / ``hits_text`` / ``count_text`` say the value depends on
    something the structured fields do not carry, unless the matching scale
    is there (a plain remark is written ``note_text``). The effect is still
    scored at its structured value; the caller reports the rest as a gap.

    An effect on a set of cards has no amount: its ``amount_text`` words the
    count, given in full by ``count_scale`` or by ``count: "all"``.
    """

    for text_key, scale_key in VALUE_TEXT_KEYS.items():
        if text_key == "amount_text" and effect.get("kind") in (CARD_SET_EFFECTS | {"dislodge_arrow"}) and "amount" not in effect:
            if effect.get("count") == "all":
                continue
            scale_key = "count_scale"
        if text_key == "amount_text" and (
            effect.get("multiply_if")
            or effect.get("amount_from") == "damage_dealt"
            or ("drawn_card_type" in (effect.get("condition") or {}) and effect.get("amount") is not None)
            or (effect.get("per_x") and effect.get("times") == "X")
        ):
            continue
        if text_key in effect and not effect.get(scale_key) and effect.get("hits") != "X":
            return f"effect_text_only:{text_key}"
    return None


def _filter_unsupported(
    flt: object,
    card_filter_allowed: bool,
    attack_filter_allowed: bool = False,
    first_of_tag_allowed: bool = False,
) -> Optional[str]:
    if flt is None:
        return None
    if not isinstance(flt, Mapping):
        return "filter:invalid"
    allowed = (CARD_FILTER_KEYS if card_filter_allowed else frozenset()) | {"fight_kind"}
    if first_of_tag_allowed:
        allowed = allowed | {"first_of_tag_this_turn", "first_of_tag_since_melody_reset"}
    if attack_filter_allowed:
        allowed = allowed | ATTACK_FILTER_KEYS
        if flt.get("dealer") not in {None, "owner", "owner_or_owner_pet"}:
            return f"filter:dealer:{flt.get('dealer')}"
        if flt.get("powered_attack") is False:
            return "filter:powered_attack"
        if flt.get("from_arrow") not in {None, True}:
            return f"filter:from_arrow:{flt.get('from_arrow')}"
        if flt.get("target_has_power") not in {None, "Impaled"}:
            return f"filter:target_has_power:{flt.get('target_has_power')}"
    if card_filter_allowed:
        if flt.get("owner") not in {None, "self"}:
            return f"filter:owner:{flt.get('owner')}"
    if first_of_tag_allowed:
        if flt.get("first_of_tag_this_turn") not in {None, True}:
            return "filter:first_of_tag_this_turn"
        if flt.get("first_of_tag_since_melody_reset") not in {None, True}:
            return "filter:first_of_tag_since_melody_reset"
    for key, value in flt.items():
        if key not in allowed:
            return f"filter:{key}"
        if isinstance(value, (list, dict)):
            return f"filter_value:{key}"
    return None


def unsupported_reason(mechanic: Mapping) -> Optional[str]:
    """Why the engine cannot convert one relic/power mechanic, or ``None``."""

    if "modifier" in mechanic:
        name = mechanic["modifier"]
        if name not in MODIFIER_FIELDS:
            return str(name)
        extra = set(mechanic) - MODIFIER_FIELDS[name] - {"modifier"}
        if mechanic.get("applies_to") == "self":
            extra.discard("applies_to")  # the power's owner, the player
        if extra:
            return f"key:{sorted(extra)[0]}"
        if name == "card_target":
            flt = mechanic.get("filter") or {}
            if (set(flt) != {"card"} or not flt["card"]
                    or (mechanic.get("target"), mechanic.get("set")) not in {("all", None), (None, "all_enemies")}):
                return "card_target"
        if name == "hp_loss_negate":
            flt = mechanic.get("filter")
            if flt is not None and (not isinstance(flt, Mapping) or set(flt) - {"source_card_not"}):
                return f"filter:{sorted(set(flt) - {'source_card_not'})[0]}" if isinstance(flt, Mapping) else "filter:invalid"
            return None
        card_filter = name not in {"hand_draw", "max_energy"}
        reason = _filter_unsupported(mechanic.get("filter"), card_filter, attack_filter_allowed=(name == "damage"))
        if reason:
            return reason
        if name == "card_added_to_deck":
            if mechanic.get("upgrade") is not True:
                return "card_added_to_deck:without_upgrade"
            extra_filter = set(mechanic.get("filter") or {}) - {"card_type", "tag"}
            if extra_filter:
                return f"filter:{sorted(extra_filter)[0]}"
        if name == "energy_cost" and "min_cost" in (mechanic.get("filter") or {}):
            return "filter:min_cost"
        if name == "block" and mechanic.get("limit") not in {None, "once_per_combat"}:
            return f"limit:{mechanic.get('limit')}"
        return None
    extra = set(mechanic) - MECHANIC_KEYS
    if extra:
        return f"key:{sorted(extra)[0]}"
    when = mechanic.get("when")
    if when not in SUPPORTED_WHEN:
        return str(when)
    if when == "orb_evoked":
        orb_filter = mechanic.get("filter") or {}
        if set(orb_filter) - {"orb"} or orb_filter.get("orb") not in {None, *ORB_TYPES}:
            return "filter:orb"
        reason = None
    elif when in {"arrow_shot", "arrow_impaled", "arrow_dislodged"}:
        arrow_filter = mechanic.get("filter") or {}
        if not isinstance(arrow_filter, Mapping) or set(arrow_filter) - {"owner_only", "from_arrow"}:
            return "filter:arrow"
        reason = None
    elif when == "card_generated":
        gen_filter = mechanic.get("filter") or {}
        if not isinstance(gen_filter, Mapping):
            return "filter:invalid"
        extra_gen = set(gen_filter) - {"creator", "card_type", "card", "fight_kind"}
        if extra_gen:
            return f"filter:{sorted(extra_gen)[0]}"
        if gen_filter.get("creator") not in {None, "owner"}:
            return f"filter:creator:{gen_filter.get('creator')}"
        for key in ("card_type", "card", "fight_kind"):
            if key in gen_filter and not isinstance(gen_filter[key], str):
                return f"filter_value:{key}"
        reason = None
    elif when == "power_applied":
        pa_filter = mechanic.get("filter") or {}
        if not isinstance(pa_filter, Mapping):
            return "filter:invalid"
        extra_pa = set(pa_filter) - {"applier", "power", "power_type", "target", "temporary", "fight_kind"}
        if extra_pa:
            return f"filter:{sorted(extra_pa)[0]}"
        if pa_filter.get("applier") not in {None, "owner"}:
            return f"filter:applier:{pa_filter.get('applier')}"
        if "fight_kind" in pa_filter and not isinstance(pa_filter["fight_kind"], str):
            return "filter_value:fight_kind"
        if "power" in pa_filter:
            if pa_filter["power"] not in ENEMY_POWERS or "power_type" in pa_filter:
                return f"filter:power:{pa_filter['power']}"
            if pa_filter.get("target") not in {None, "enemy"} or "temporary" in pa_filter:
                return "filter:power_applied"
        elif pa_filter.get("power_type") == "Debuff":
            if pa_filter.get("target") not in {None, "enemy"}:
                return f"filter:target:{pa_filter.get('target')}"
            if pa_filter.get("temporary") not in {None, False}:
                return f"filter:temporary:{pa_filter.get('temporary')}"
        else:
            return "filter:power_applied"
        reason = None
    else:
        reason = _filter_unsupported(
            mechanic.get("filter"), when in {"card_played", "card_drawn", "energy_spent"},
            when in {"damage_dealt", "damage_received"},
            first_of_tag_allowed=(when == "card_played"),
        )
    if reason:
        return reason
    if mechanic.get("counter") not in COUNTERS:
        return f"counter:{mechanic.get('counter')}"
    if mechanic.get("limit") not in LIMITS:
        return f"limit:{mechanic.get('limit')}"
    for key, value in (mechanic.get("condition") or {}).items():
        if key == "once_per_card_play_series" and when == "stars_spent" and value is True:
            continue
        if key not in SUPPORTED_CONDITIONS:
            return f"condition:{key}"
        if key in {"all_melodies_completion", "exclude_complete_at_application"} and value is not True:
            return f"condition:{key}"
    effect = mechanic.get("effect")
    if when == "stars_spent" and isinstance(effect, Mapping) and effect.get("per") == "star spent":
        # The event rate already counts paid units for this effect.
        effect = {k: v for k, v in effect.items() if k != "per"}
    if isinstance(effect, Mapping) and effect.get("kind") in {"exhaust_other", "discard"} and effect.get("filter"):
        # Mechanic effects are not resolved per event (``_apply_events``): a
        # filtered pick from hand would count as always finding a card.
        return "effect_filter:mechanic"
    if isinstance(effect, Mapping):
        for dynamic_key in ("scale", "hits_scale", "count_scale", "times_scale", "multiply_if", "condition", "amount_from"):
            if effect.get(dynamic_key):
                return f"effect_{dynamic_key}:mechanic"
    return effect_unsupported(effect) or effect_text_only(effect)
