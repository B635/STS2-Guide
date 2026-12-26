"""Build immutable combat profiles from assembly facts and card instance data."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Iterable, Mapping, Optional

from advisor.mechanics.helpers import (
    _needs_resolution,
    _only_kill_repeats,
)
from advisor.mechanics.schema import (
    ADD_CARD_DESTINATIONS,
    ADD_CARD_KEYS,
    CARD_SET_EFFECTS,
    MELODY_TAGS,
    MODELED_KEYWORDS,
    MOVE_TO_HAND_KEYS,
    NEXT_TURN_DROP,
    NEXT_TURN_MARKS,
    NOT_UPGRADABLE_TYPES,
    POWER_DURATIONS,
    POWER_EFFECT_KEYS,
    RUN_ONLY_WHEN,
    SELF_POWERS,
    TRANSFORM_KEYS,
    VALUE_TEXT_KEYS,
    _unknowable,
    effect_text_only,
    effect_unsupported,
    unsupported_reason,
)
from storage.assembly_facts import class_to_entity_id
from storage.relational import RelationalRepository


@dataclass(frozen=True)
class PowerUse:
    """A non-generic power a card applies to its owner, resolved to mechanics."""

    power_id: str
    duration: str                   # combat | this_turn | turns_decrement
    stacks: float
    mechanics: tuple
    per_stack: tuple = ()           # per mechanic: does its amount follow the stacks?


@dataclass(frozen=True)
class Generated:
    """Copies of a named card one play of the source card creates.

    A transform (``targets`` set) replaces cards instead of adding them: the
    deck keeps its size, and the copies made per play are the cards found to
    replace, estimated by the engine under the ``targets`` key, at most
    ``count`` (``None``: all of them).
    """

    profile: "CardProfile"
    count: Optional[float]
    destination: str                # hand | draw | discard
    targets: Optional[str] = None


@dataclass(frozen=True)
class CardProfile:
    """One card instance with its effects resolved for its upgrade state."""

    card_id: str
    cost: Optional[float]           # None: unplayable
    x_cost: bool
    card_type: str
    tags: frozenset
    upgraded: bool
    exhausts_self: bool
    effects: tuple
    powers: tuple = ()
    ethereal: bool = False
    generates: tuple = ()           # Generated
    star_cost: Optional[float] = None
    cost_rule: Optional[tuple] = None   # (kind, value[, card_type]) see ``_cost_rule``
    sly: bool = False               # played for free when discarded by an effect
    retain: bool = False            # stays in hand until played
    # After a play the card goes back to the hand ("hand") or onto the draw
    # pile ("top") instead of the discard pile: once drawn, it is there again
    # every turn (Particle Wall, Shining Strike).
    returns: Optional[str] = None
    innate: bool = False            # starts every fight in the opening hand
    # The same card upgraded, for upgrades made during a fight (Drain Power,
    # Armaments...); None when it cannot be upgraded (already upgraded, or a
    # Status, Curse or Quest card) or is a generated card.
    upgraded_profile: Optional["CardProfile"] = None
    star_x: bool = False            # variable X star cost (e.g. Stardust)
    held_hp_loss: float = 0.0       # unplayable card still in hand at turn end
    draw_energy_loss: float = 0.0   # only when this card itself was drawn
    held_weak: float = 0.0          # Weak applied to owner if held at turn end
    held_frail: float = 0.0         # Frail applied to owner if held at turn end
    rarity: str = ""                # lowercase rarity_key when available (e.g. "basic")

    @cached_property
    def uses_stars(self) -> bool:
        return self.star_x or (self.star_cost is not None and self.star_cost > 0.0)

    @cached_property
    def once_per_fight(self) -> bool:
        # An unplayable Ethereal drain can fire only once per copy.
        return self.exhausts_self or self.card_type == "Power" or (
            self.ethereal and self.draw_energy_loss > 0.0
        )

    @cached_property
    def uses_damage(self) -> bool:
        return any(effect.get("amount_from") == "damage_dealt" for effect in self.effects)

    @cached_property
    def shoots_arrow(self) -> bool:
        return any(effect.get("kind") == "damage" and effect.get("source") == "arrow" for effect in self.effects)

    @cached_property
    def play_effects(self) -> tuple:
        return tuple(
            (effect, effect.get("kind"), _needs_resolution(effect))
            for effect in self.effects
        )

    @cached_property
    def needs_estimates(self) -> bool:
        return bool(self.cost_rule or self.uses_damage or any(
            effect.get("source") == "osty" or (_needs_resolution(effect) and not _only_kill_repeats(effect))
            for effect in self.effects
        ))

    @cached_property
    def block_effects(self) -> tuple:
        return tuple(effect for effect in self.effects if effect.get("kind") == "block")


@dataclass(frozen=True)
class RelicProfile:
    relic_id: str
    category: str
    mechanics: tuple
    powers: tuple = ()
    # Analytic-only effects. A single-fight simulator without counter state
    # must not grant them at full strength every fight or every turn.
    projections: tuple = ()

    @property
    def combat_mechanics(self) -> tuple:
        return self.mechanics + self.projections


@dataclass(frozen=True)
class Situation:
    """Fight context the engine needs; derived from needs and run state."""

    fight_turns: float
    extra_enemies: float
    incoming_attack: float
    fight_mix: Mapping[str, float]
    hp_ratio: float
    potion_count: Optional[int]
    orb_slots: float = 0.0            # character base slots (0: one is added on first channel)
    arrow_slots: float = 0.0          # Fool base arrow slots (1 for Fool, 0 otherwise)
    orbs: Mapping[str, Mapping] = field(default_factory=dict)   # reviewed orb facts by ORB_TYPES id
    sovereign_blade: Optional["CardProfile"] = None   # the card a first forge creates
    # From encounter/monster facts; None/0 when they are not available.
    enemy_hits: Optional[float] = None    # attack hits aimed at the player per turn
    enemy_hp: Optional[float] = None      # total HP of a fight's enemies
    player_weak: float = 0.0              # share of turns the player is Weak
    player_frail: float = 0.0             # share of turns the player is Frail
    status_cards: float = 0.0             # cards enemies add to the player's piles per turn


_CHARACTER_COLORS = frozenset({"ironclad", "silent", "defect", "necrobinder", "regent", "fool"})


def _parse_pool_spec(
    effect: Mapping,
    owner_color: Optional[str],
    upgraded: bool,
) -> Optional[tuple[str, Optional[str], Optional[str], object, bool, int, Optional[str]]]:
    """Parse a structured ``add_card`` ``pool`` spec into
    ``(color, card_type, rarity, free_mode, gen_upgraded, choose_from, exclude_card)``.

    Returns ``None`` when the pool uses filters, recipients, or sources the
    engine does not conservatively model.
    """

    pool = effect.get("pool")
    if pool is None or effect.get("recipient") == "ally":
        return None
    if effect.get("count_from") or effect.get("count_scale"):
        return None
    flt = effect.get("filter")
    if flt is not None:
        if not isinstance(flt, Mapping) or set(flt) - {"card_type", "rarity", "exclude_card"}:
            return None
    else:
        flt = {}
    card_type: Optional[str] = flt.get("card_type") if isinstance(flt.get("card_type"), str) else None
    rarity: Optional[str] = str(flt["rarity"]).lower() if isinstance(flt.get("rarity"), str) else None
    exclude_card: Optional[str] = str(flt["exclude_card"]).upper() if isinstance(flt.get("exclude_card"), str) else None

    if isinstance(pool, Mapping):
        if set(pool) - {"source", "distinct", "card_type", "rarity", "allowed_in_run"}:
            return None
        source = str(pool.get("source") or "").lower()
        if source == "colorless":
            color = "colorless"
        elif source == "character":
            color = owner_color if owner_color in _CHARACTER_COLORS else None
        else:
            return None
        if isinstance(pool.get("card_type"), str):
            card_type = pool["card_type"]
        if isinstance(pool.get("rarity"), str):
            rarity = pool["rarity"].lower()
    elif isinstance(pool, str):
        low = pool.lower()
        # Reject complex pool predicates not represented by (color, card_type, rarity).
        if any(tok in low for tok in ("energycost", "tags contain", "other_characters", "remove the owner")):
            return None
        if "colorless" in low:
            color = "colorless"
        elif "character" in low:
            color = owner_color if owner_color in _CHARACTER_COLORS else None
        else:
            return None
        if card_type is None:
            if any(tok in low for tok in ("power card", "power type", ": power")):
                card_type = "Power"
            elif any(tok in low for tok in ("attack card", "attack type", ": attack")):
                card_type = "Attack"
            elif any(tok in low for tok in ("skill card", "skill type", ": skill")):
                card_type = "Skill"
        if rarity is None:
            if "common rarity" in low:
                rarity = "common"
            elif "uncommon rarity" in low:
                rarity = "uncommon"
            elif "rare rarity" in low:
                rarity = "rare"
    else:
        return None
    if not color:
        return None
    free_mode = effect.get("free")
    follows_upgrade = any(effect.get(k) for k in (
        "upgraded_if_self_upgraded", "upgraded_if_this_upgraded", "upgraded_result_if_upgraded",
    ))
    gen_upgraded = bool(effect.get("upgraded_generated") or (follows_upgrade and upgraded))
    choose_from = int(effect.get("choose_from") or 0)
    choice = str(effect.get("choice") or "")
    if choose_from <= 1 and choice.startswith("choose_1_of_"):
        tail = choice.rsplit("_", 1)[-1]
        if tail.isdigit():
            choose_from = int(tail)
    return color, card_type, rarity, free_mode, gen_upgraded, choose_from, exclude_card


def _pool_mean_profile(
    repository: RelationalRepository,
    color: str,
    card_type: Optional[str],
    rarity: Optional[str],
    free_mode: object,
    gen_upgraded: bool,
    choose_from: int,
    exclude_card: Optional[str] = None,
    add_keyword: Optional[str] = None,
) -> Optional[CardProfile]:
    """Conservative average-card profile over an unlocked IL-verified pool.

    Cached on the repository because release facts do not change within a run.
    """

    cache = repository.__dict__.setdefault("_pool_mean_profile_cache", {})
    key = (color, card_type, rarity, str(free_mode), gen_upgraded, choose_from >= 3, exclude_card, add_keyword)
    if key in cache:
        return cache[key]
    in_progress = repository.__dict__.setdefault("_pool_mean_in_progress", set())
    if key in in_progress:
        return None
    in_progress.add(key)
    try:
        if color in _CHARACTER_COLORS:
            entries = repository.card_reward_pool(color.upper())
        else:
            entries = [
                (cid, r) for cid, r in repository.character_cards(color)
                if r in {"common", "uncommon", "rare"}
            ]
        profiles: list[CardProfile] = []
        for cid, card_rarity in entries:
            if rarity is not None and card_rarity != rarity:
                continue
            if exclude_card and cid.upper() == exclude_card:
                continue
            fact = repository.find_assembly_fact("cards", cid)
            if fact is None or fact.get("status") != "converted" or fact.get("multiplayer_only"):
                continue
            if card_type is not None and str(fact.get("card_type") or "") != card_type:
                continue
            prof, _ = card_profile(repository, cid, 1 if gen_upgraded else 0, _depth=1)
            if prof is not None and prof.card_type not in NOT_UPGRADABLE_TYPES:
                profiles.append(prof)
    finally:
        in_progress.discard(key)
    if not profiles:
        cache[key] = None
        return None

    n = float(len(profiles))
    # Random pool picks fit a deck worse than drafted cards; choose-1-of-3 filters duds.
    discount = 0.85 if choose_from >= 3 else 0.75
    costs = [c.cost for c in profiles if c.cost is not None and not c.x_cost]
    avg_cost = 0.0 if free_mode in (True, "this_turn", "combat") else (
        sum(costs) / len(costs) if costs else 1.0
    )

    dmg = unpowered_dmg = block = draw = energy = 0.0
    self_powers: dict[str, float] = {}
    enemy_powers: dict[str, float] = {}
    orbs: dict[str, float] = {}
    orb_slots = summon = forge = stars = 0.0
    power_turn_dmg = power_turn_block = power_turn_draw = power_turn_energy = 0.0
    power_turn_str = power_turn_focus = power_turn_poison = 0.0

    for prof in profiles:
        for e in prof.effects:
            if e.get("per_x") or e.get("hits_x") or e.get("scale") or e.get("hits_scale") or e.get("condition"):
                continue
            kind = e.get("kind")
            amt = float(e.get("amount") or 0.0)
            if kind == "damage" and amt > 0:
                hits = float(e.get("hits") or 1.0)
                if e.get("powered") is False or e.get("unpowered"):
                    unpowered_dmg += amt * hits
                elif e.get("source") not in {"osty", "arrow"}:
                    dmg += amt * hits
            elif kind == "block" and amt > 0:
                reps = float(e.get("times") or 1.0) if isinstance(e.get("times"), (int, float)) else 1.0
                block += amt * reps
            elif kind == "draw" and amt > 0:
                draw += amt
            elif kind == "energy" and amt > 0:
                energy += amt
            elif kind == "apply_power" and amt > 0:
                p, t = e.get("power"), e.get("target")
                if t == "self" and p in SELF_POWERS:
                    self_powers[p] = self_powers.get(p, 0.0) + amt
                elif t in {"enemy", "all_enemies"} and p in {"Vulnerable", "Weak", "Poison", "Doom"}:
                    enemy_powers[p] = enemy_powers.get(p, 0.0) + amt
            elif kind == "channel_orb" and amt > 0 and e.get("orb"):
                orbs[e["orb"]] = orbs.get(e["orb"], 0.0) + amt
            elif kind == "orb_slots" and amt > 0:
                orb_slots += amt
            elif kind == "summon" and amt > 0:
                summon += amt
            elif kind == "forge" and amt > 0:
                forge += amt
            elif kind == "gain_stars" and amt > 0:
                stars += amt
        # Summarize persistent combat powers so Power-only pools (Creative AI, White Noise)
        # carry their real per-turn value instead of collapsing to empty cards.
        for use in prof.powers:
            if use.duration != "combat":
                continue
            for m in use.mechanics:
                if m.get("modifier") == "hand_draw" and float(m.get("add") or 0.0) > 0:
                    power_turn_draw += float(m["add"])
                elif m.get("modifier") == "max_energy" and float(m.get("add") or 0.0) > 0:
                    power_turn_energy += float(m["add"])
                elif m.get("when") in {"turn_start", "turn_end"} and not m.get("condition") and not m.get("turns"):
                    eff = m.get("effect") or {}
                    e_amt = float(eff.get("amount") or 0.0)
                    if e_amt <= 0:
                        continue
                    e_kind = eff.get("kind")
                    if e_kind == "damage":
                        power_turn_dmg += e_amt
                    elif e_kind == "block":
                        power_turn_block += e_amt
                    elif e_kind == "draw":
                        power_turn_draw += e_amt
                    elif e_kind == "energy":
                        power_turn_energy += e_amt
                    elif e_kind == "apply_power" and eff.get("target") == "self" and eff.get("power") == "Strength":
                        power_turn_str += e_amt
                    elif e_kind == "apply_power" and eff.get("target") == "self" and eff.get("power") == "Focus":
                        power_turn_focus += e_amt
                    elif e_kind == "apply_power" and eff.get("power") == "Poison":
                        power_turn_poison += e_amt

    effects: list[dict] = []
    if dmg > 0:
        effects.append({"kind": "damage", "amount": round(dmg / n * discount, 4), "hits": 1.0, "target": "single"})
    if unpowered_dmg > 0:
        effects.append({"kind": "damage", "amount": round(unpowered_dmg / n * discount, 4), "hits": 1.0, "target": "single", "unpowered": True})
    if block > 0:
        effects.append({"kind": "block", "amount": round(block / n * discount, 4)})
    if draw > 0:
        effects.append({"kind": "draw", "amount": round(draw / n * discount, 4)})
    if energy > 0:
        effects.append({"kind": "energy", "amount": round(energy / n * discount, 4)})
    for p, val in sorted(self_powers.items()):
        if val > 0:
            effects.append({"kind": "apply_power", "power": p, "target": "self", "amount": round(val / n * discount, 4)})
    for p, val in sorted(enemy_powers.items()):
        if val > 0:
            effects.append({"kind": "apply_power", "power": p, "target": "enemy", "amount": round(val / n * discount, 4)})
    for orb_name, val in sorted(orbs.items()):
        if val > 0:
            effects.append({"kind": "channel_orb", "orb": orb_name, "amount": round(val / n * discount, 4)})
    if orb_slots > 0:
        effects.append({"kind": "orb_slots", "amount": round(orb_slots / n * discount, 4)})
    if summon > 0:
        effects.append({"kind": "summon", "amount": round(summon / n * discount, 4)})
    if forge > 0:
        effects.append({"kind": "forge", "amount": round(forge / n * discount, 4)})
    if stars > 0:
        effects.append({"kind": "gain_stars", "amount": round(stars / n * discount, 4)})

    power_mechanics: list[dict] = []
    if power_turn_dmg > 0:
        power_mechanics.append({"when": "turn_end", "effect": {"kind": "damage", "amount": round(power_turn_dmg / n * discount, 4), "hits": 1.0, "target": "single", "unpowered": True}})
    if power_turn_block > 0:
        power_mechanics.append({"when": "turn_end", "effect": {"kind": "block", "amount": round(power_turn_block / n * discount, 4)}})
    if power_turn_draw > 0:
        power_mechanics.append({"modifier": "hand_draw", "add": round(power_turn_draw / n * discount, 4)})
    if power_turn_energy > 0:
        power_mechanics.append({"modifier": "max_energy", "add": round(power_turn_energy / n * discount, 4)})
    if power_turn_str > 0:
        power_mechanics.append({"when": "turn_start", "effect": {"kind": "apply_power", "power": "Strength", "target": "self", "amount": round(power_turn_str / n * discount, 4)}})
    if power_turn_focus > 0:
        power_mechanics.append({"when": "turn_start", "effect": {"kind": "apply_power", "power": "Focus", "target": "self", "amount": round(power_turn_focus / n * discount, 4)}})
    if power_turn_poison > 0:
        power_mechanics.append({"when": "turn_start", "effect": {"kind": "apply_power", "power": "Poison", "target": "all_enemies", "amount": round(power_turn_poison / n * discount, 4)}})

    powers = (
        (PowerUse(f"__POOL_POWER_{color.upper()}_{(card_type or 'ANY').upper()}__", "combat", 1.0, tuple(power_mechanics)),)
        if power_mechanics else ()
    )
    resolved_type = card_type or "Skill"
    synthetic = CardProfile(
        card_id=f"__POOL_MEAN_{color.upper()}_{resolved_type.upper()}_{(rarity or 'ANY').upper()}__",
        cost=round(avg_cost, 4),
        x_cost=False,
        card_type=resolved_type,
        tags=frozenset(),
        upgraded=gen_upgraded,
        exhausts_self=False,
        effects=tuple(effects),
        powers=powers,
        ethereal=(add_keyword == "Ethereal"),
    )
    cache[key] = synthetic
    return synthetic


def _mechanic_cards(
    repository: RelationalRepository,
    mechanic: Mapping,
    *,
    owner_color: Optional[str] = None,
    _depth: int = 0,
) -> tuple[dict, tuple]:
    """Resolve a mechanic's ``add_card`` of a named card or class pool to a
    ``generate`` effect carrying the resolved card profile."""

    effect = mechanic.get("effect") if isinstance(mechanic, Mapping) else None
    if not isinstance(effect, Mapping) or effect.get("kind") != "add_card":
        return dict(mechanic), ()
    if effect.get("destination") not in ADD_CARD_DESTINATIONS:
        return dict(mechanic), ()
    name = effect.get("card")
    if name:
        extra = {k for k in effect if not k.endswith("_text")} - {
            "kind", "card", "count", "count_per_stack", "amount_per_stack", "destination", "free", "position",
        }
        if extra or str(name).lower().startswith("copy"):
            return dict(mechanic), ()
        card_id = class_to_entity_id(str(name)) if not str(name).isupper() else str(name)
        profile, gaps = card_profile(repository, card_id, 0, _depth=1)
        if profile is None:
            return dict(mechanic), (f"generated_card_fact_missing:{card_id}",)
        if effect.get("free") in (True, "this_turn") and profile.cost is not None:
            profile = replace(profile, cost=0.0)
        generated = {"kind": "generate", "profile": profile, "destination": effect["destination"]}
        for key in ("count", "count_per_stack", "amount_per_stack"):
            if key in effect:
                generated["amount_per_stack" if key != "count" else "amount"] = effect[key]
        return {**mechanic, "effect": generated}, tuple(f"generated:{card_id}:{g}" for g in gaps)
    if "pool" in effect:
        if _depth > 0:
            return dict(mechanic), ()
        extra = {k for k in effect if not k.endswith("_text")} - {
            "kind", "pool", "filter", "choice", "choose_from", "distinct", "add_keyword",
            "count", "count_per_stack", "amount_per_stack", "destination", "free", "position", "upgraded",
        }
        if extra:
            return dict(mechanic), ()
        spec = _parse_pool_spec(effect, owner_color, bool(effect.get("upgraded")))
        if spec is None:
            return dict(mechanic), ()
        color, card_type, rarity, free_mode, gen_upgraded, choose_from, exclude_card = spec
        profile = _pool_mean_profile(
            repository, color, card_type, rarity, free_mode, gen_upgraded, choose_from,
            exclude_card=exclude_card, add_keyword=effect.get("add_keyword"),
        )
        if profile is None:
            return dict(mechanic), ()
        generated = {"kind": "generate", "profile": profile, "destination": effect["destination"]}
        for key in ("count", "count_per_stack", "amount_per_stack"):
            if key in effect:
                generated["amount_per_stack" if key != "count" else "amount"] = effect[key]
        return {**mechanic, "effect": generated}, ()
    return dict(mechanic), ()


def _resolve_stacks(mechanic: Mapping, stacks: float) -> dict:
    """Replace ``amount_per_stack`` by the amount for ``stacks`` stacks."""

    resolved = {k: v for k, v in mechanic.items() if v is not None}
    effect = dict(resolved.get("effect") or {})
    if "amount_per_stack" in effect:
        effect["amount"] = float(effect.pop("amount_per_stack")) * stacks
    if effect:
        resolved["effect"] = effect
    for key in ("amount_per_stack", "add_per_stack"):
        if key in resolved:
            resolved["add"] = float(resolved.pop(key)) * stacks
    if "multiply_percent_per_stack" in resolved:
        resolved["multiply"] = 1.0 + float(resolved.pop("multiply_percent_per_stack")) * stacks / 100.0
    for key in ("limit_per_stack", "count_per_stack"):
        if key in resolved and resolved.get("modifier") in {"card_play_count", "hp_loss_negate"}:
            resolved["uses"] = float(resolved.pop(key)) * stacks
    return resolved


def _next_turn_once(mechanic: Mapping) -> Optional[dict]:
    """A mechanic that fires once at the owner's next turn start, as the same
    mechanic firing on the turn the card is played (one turn early)."""

    turns, limit = mechanic.get("turns"), mechanic.get("limit")
    next_turn = isinstance(turns, str) and turns in NEXT_TURN_MARKS
    if not (next_turn or (isinstance(limit, str) and limit in {"once", "once_per_combat"})):
        return None
    if mechanic.get("when") == "turn_start" or (
        mechanic.get("modifier") in {"hand_draw", "max_energy"} and next_turn
    ):
        return {k: v for k, v in mechanic.items() if k not in NEXT_TURN_DROP}
    return None


def power_use(
    repository: RelationalRepository,
    power: str,
    stacks: float,
    *,
    owner_color: Optional[str] = None,
    _depth: int = 0,
) -> tuple[Optional[PowerUse], tuple[str, ...]]:
    """Resolve a self-applied non-generic power through its reviewed fact."""

    power_id = class_to_entity_id(power)
    fact = repository.find_assembly_fact("powers", power_id)
    if fact is None or fact.get("status") != "converted":
        return None, (f"power_fact_missing:{power_id}",)
    duration = (fact.get("duration") or {}).get("kind")
    next_turn = duration == "until_triggered" and all(
        _next_turn_once(m) is not None for m in fact.get("mechanics") or ()
    ) and bool(fact.get("mechanics"))
    consumable = duration == "until_triggered" and bool(fact.get("mechanics")) and all(
        m.get("modifier") == "hp_loss_negate" for m in fact.get("mechanics") or ()
    )
    if next_turn:
        # Active once, on the turn after each play: weighted like "this turn".
        duration = "this_turn"
    elif consumable:
        duration = "combat"  # held until its uses are spent
    elif duration not in POWER_DURATIONS:
        return None, (f"power_duration_unsupported:{power_id}:{duration}",)
    if owner_color is None:
        card_row = repository.find_card(power_id)
        if card_row and card_row.get("color"):
            owner_color = str(card_row["color"]).lower()
    mechanics, gaps, per_stack = [], [], []
    for raw in fact.get("mechanics") or ():
        raw, generated_gaps = _mechanic_cards(repository, raw, owner_color=owner_color, _depth=_depth)
        gaps.extend(generated_gaps)
        source = _next_turn_once(raw) if next_turn else raw
        mechanic = _resolve_stacks(source, stacks)
        if (mechanic.get("effect") or {}).get("kind") == "move_card":
            as_draw, rider_gaps = _move_as_draw(mechanic["effect"])
            if as_draw is not None:
                mechanic = {**mechanic, "effect": as_draw}
                gaps.extend(f"power_mechanic_unsupported:{power_id}:{gap}" for gap in rider_gaps)
        # Resolve only the reviewed first-k pattern. Other set-cost powers
        # have different limits and must keep their original gaps.
        if (mechanic.get("modifier") in {"energy_cost", "star_cost"}
                and set(mechanic) == {"modifier", "set", "filter", "turns_from"}
                and mechanic["set"] == 0 and mechanic["turns_from"] == "next own turn"
                and mechanic["filter"] == {"first_n_cards_each_turn_per_stack": 1, "pile": ["Hand", "Play"]}):
            mechanics.append({"modifier": "free_" + mechanic["modifier"], "uses": max(0.0, stacks)})
            per_stack.append(True)
            continue
        reason = unsupported_reason(mechanic)
        if reason:
            gaps.append(f"power_mechanic_unsupported:{power_id}:{reason}")
        else:
            if mechanic.get("modifier") == "retain_hand":
                mechanic = {**mechanic, "uses": max(0.0, stacks)}
            mechanics.append(mechanic)
            per_stack.append(
                "amount_per_stack" in (source.get("effect") or {})
                or any(key in source for key in ("amount_per_stack", "add_per_stack", "multiply_percent_per_stack"))
            )
    return PowerUse(power_id, duration, stacks, tuple(mechanics), tuple(per_stack)), tuple(gaps)


def _amount(effect: Mapping, upgraded: bool) -> float:
    value = float(effect.get("amount") or 0.0)
    if upgraded:
        value += float(effect.get("upgrade") or 0.0)
    return value


def _cost_rule(modifier: object) -> Optional[tuple]:
    """A cost change driven by the card's own plays/draws or same-turn plays.

    ``("after_first", v)``: costs ``v`` after its first play this combat;
    ``("per_own_play", a)`` / ``("per_own_draw", a)``: ``a`` per earlier play
    or draw this combat; ``("per_type_this_turn", a, type)``: ``a`` per card
    of that type already played this turn. Anything else stays a gap.
    """

    if not isinstance(modifier, Mapping):
        return None
    m = {k: v for k, v in modifier.items() if not str(k).endswith("text")}
    if m.get("kind") == "set_this_combat" and m.get("after") == "first_play" and isinstance(m.get("value"), (int, float)):
        return ("after_first", float(m["value"]))
    flt = m.get("filter") or {}
    add = m.get("add")
    if isinstance(add, (int, float)) and m.get("duration") == "combat" and flt == {"self": True}:
        if m.get("when") == "card_played":
            return ("per_own_play", float(add))
        if m.get("when") == "card_drawn":
            return ("per_own_draw", float(add))
    if (isinstance(add, (int, float)) and m.get("duration") == "this_turn" and m.get("counter") == "turn"
            and m.get("when") == "card_played" and set(flt) == {"card_type"}):
        return ("per_type_this_turn", float(add), str(flt["card_type"]))
    per = str(m.get("per") or "")
    if m.get("duration") == "combat" and isinstance(m.get("amount"), (int, float)) and per.startswith("each play of this card"):
        # The recorded IL call carries the sign (AddThisCombat(1) / (-1)).
        if "AddThisCombat(1)" in per:
            return ("per_own_play", abs(float(m["amount"])))
        if "AddThisCombat(-1)" in per:
            return ("per_own_play", -abs(float(m["amount"])))
    if m.get("kind") == "set_this_turn" and m.get("when") == "osty_attacked_this_turn" and m.get("value") == 0:
        return ("free_if_osty_attacked",)
    if (m.get("duration") == "until_played" and isinstance(m.get("amount"), (int, float))
            and per.startswith("Status card generated")):
        return ("per_status_generated", float(m["amount"]))
    if isinstance(add, (int, float)) and m.get("when") == "in_combat" and per in {"melodies_this_turn", "melodies_held"}:
        return ("per_melodies_this_turn", float(add))
    cond = m.get("condition")
    if (isinstance(add, (int, float)) and m.get("when") == "in_combat"
            and isinstance(cond, Mapping) and len(cond) == 1
            and set(cond) <= {"melody_played_this_turn", "any_melody_held"}):
        raw_tags = next(iter(cond.values()))
        tags = tuple(raw_tags if isinstance(raw_tags, list) else [raw_tags])
        if tags and all(t in MELODY_TAGS for t in tags):
            return ("if_melody_played_this_turn", float(add), tags)
    return None


def _enemy_strength_down(
    repository: RelationalRepository, effect: Mapping, upgraded: bool,
) -> Optional[dict]:
    """Strength an enemy loses: a negative ``Strength`` (for the combat) or a
    reviewed power that is only a temporary negative Strength modifier on its
    owner until that enemy's turn ends (Piercing Wail, Dark Shackles...)."""

    target = effect.get("target")
    if effect.get("kind") != "apply_power" or target not in {"enemy", "all_enemies"}:
        return None
    if set(k for k in effect if not k.endswith("_text")) - {"kind", "power", "amount", "upgrade", "target"}:
        return None
    amount = _amount(effect, upgraded)
    power = effect.get("power")
    if power == "Strength":
        if amount >= 0:
            return None
        return {"kind": "enemy_strength_down", "amount": -amount, "target": target, "lasting": "combat"}
    fact = repository.find_assembly_fact("powers", class_to_entity_id(str(power)))
    if fact is None or fact.get("status") != "converted":
        return None
    if (fact.get("duration") or {}).get("kind") != "this_turn":
        return None
    mechanics = fact.get("mechanics") or []
    if len(mechanics) != 1:
        return None
    m = mechanics[0]
    per_stack = m.get("add_per_stack")
    if m.get("modifier") != "strength" or not isinstance(per_stack, (int, float)) or per_stack >= 0:
        return None
    if set(k for k in m if not k.endswith("_text")) - {"modifier", "add_per_stack", "applies_to"}:
        return None
    return {"kind": "enemy_strength_down", "amount": -per_stack * amount, "target": target, "lasting": "turn"}


def _returns_after_play(effect: Mapping) -> Optional[str]:
    """``hand`` / ``top`` for a card whose play result goes back to the hand
    or onto the top of the draw pile, else ``None``.

    The fact's text explains the redirection (``GetResultLocationForCardPlay``);
    the structure (the card itself, from play, the destination) is complete.
    A random position or a move to another player is not this case.
    """

    if effect.get("card") != "self" or effect.get("from") != "play":
        return None
    if set(k for k in effect if not k.endswith("_text")) - {"kind", "card", "from", "destination", "position"}:
        return None
    destination = effect.get("destination")
    if destination == "hand" and effect.get("position") in (None, "top"):
        return "hand"
    if destination == "draw" and effect.get("position") == "top":
        return "top"
    return None


def _normalize_tutor_filter(flt: object) -> Optional[dict]:
    if not isinstance(flt, Mapping) or not flt:
        return None
    if set(flt) - {"card_type", "tag", "cost", "x_cost", "card"}:
        return None
    normalized: dict = {}
    if "card_type" in flt:
        ct = flt["card_type"]
        if isinstance(ct, str):
            normalized["card_type"] = ct
        elif isinstance(ct, list) and ct and all(isinstance(x, str) for x in ct):
            normalized["card_type"] = list(ct)
        else:
            return None
    if "tag" in flt:
        if not isinstance(flt["tag"], str):
            return None
        normalized["tag"] = flt["tag"]
    if "card" in flt:
        if not isinstance(flt["card"], str):
            return None
        c = flt["card"]
        normalized["card"] = c if c.isupper() else class_to_entity_id(c)
    if "cost" in flt:
        if isinstance(flt["cost"], bool) or not isinstance(flt["cost"], (int, float)):
            return None
        normalized["cost"] = float(flt["cost"])
    if "x_cost" in flt:
        if not isinstance(flt["x_cost"], bool):
            return None
        normalized["x_cost"] = bool(flt["x_cost"])
    return normalized


def _move_as_draw(effect: Mapping) -> tuple[Optional[dict], tuple[str, ...]]:
    """A power's move of cards from the draw or discard pile into the hand.

    Unfiltered moves convert to a draw; filtered moves (e.g. Aggression: a
    random Attack from the discard pile) convert to a filtered ``tutor``
    resolved against the actual matching deck share in the target pile.
    Riders the engine does not value are disclosed as gaps.
    """

    destination = effect.get("destination") or effect.get("to")
    origin = effect.get("from") or effect.get("source")
    amount = effect.get("amount", effect.get("count"))
    if destination != "hand" or origin not in {"draw", "discard"}:
        return None, ()
    if effect.get("choice") not in {None, "choose", "random"}:
        return None, ()
    if not isinstance(amount, (int, float)) or isinstance(amount, bool):
        return None, ()
    known = {"kind", "from", "source", "to", "destination", "amount", "count", "choice", "filter", "upgrade_moved"}
    if set(k for k in effect if not k.endswith("_text")) - known:
        return None, ()
    gaps = ("move_rider:upgrade_moved",) if effect.get("upgrade_moved") else ()
    if effect.get("filter"):
        flt = _normalize_tutor_filter(effect.get("filter"))
        if flt is None:
            return None, ()
        return {
            "kind": "tutor",
            "scope": origin,
            "choice": effect.get("choice") or "random",
            "count": float(amount),
            "filter": flt,
        }, gaps
    return {"kind": "draw", "amount": float(amount)}, gaps


def _move_to_hand(effect: Mapping, upgraded: bool) -> Optional[dict]:
    """A chosen move from the draw or discard pile into the hand, as a draw.

    The choice makes it worth at least a random draw of the same count, so
    this is a lower bound. Moves onto the draw pile, of the card itself, or
    of filtered/unbounded sets are not converted.
    """

    if set(k for k in effect if not k.endswith("_text")) - MOVE_TO_HAND_KEYS:
        return None
    if effect_text_only(effect):
        return None  # the count depends on something the structure does not carry
    destination = effect.get("destination") or effect.get("to")
    origin = effect.get("from") or effect.get("source")
    count = effect.get("count")
    if destination != "hand" or origin not in {"draw", "discard"}:
        return None
    if effect.get("choice") not in {None, "choose"}:
        return None
    if not isinstance(count, (int, float)) or isinstance(count, bool):
        return None
    amount = float(count) + (float(effect.get("count_upgrade") or 0.0) if upgraded else 0.0)
    return {"kind": "draw", "amount": amount}


def _move_to_draw_top(effect: Mapping, upgraded: bool) -> Optional[dict]:
    """A chosen move of fixed count from discard or hand onto the top of the
    draw pile (Cosmic Indifference, Headbutt, Wah Ki, Photon Cut, Glimmer,
    Thinking Ahead). Unstructured or text-counted moves stay gaps."""

    if set(k for k in effect if not k.endswith("_text")) - MOVE_TO_HAND_KEYS:
        return None
    if "count_text" in effect or "hits_text" in effect:
        return None
    destination = effect.get("destination") or effect.get("to")
    origin = effect.get("from") or effect.get("source")
    count = effect.get("count")
    if destination != "draw" or effect.get("position") != "top" or origin not in {"discard", "hand"}:
        return None
    if effect.get("choice") != "choose":
        return None
    if isinstance(count, bool) or not isinstance(count, (int, float)) or count <= 0:
        return None
    amount = float(count) + (float(effect.get("count_upgrade") or 0.0) if upgraded else 0.0)
    return {"kind": "top_deck", "scope": origin, "count": amount}


def _filtered_draw_to_hand(effect: Mapping, upgraded: bool) -> Optional[dict]:
    """Filtered moves from draw, discard, or any non-hand pile into hand
    (Locked In, Secret Technique, Secret Weapon, All For One, Summon Forth)."""

    if set(k for k in effect if not k.endswith("_text")) - (MOVE_TO_HAND_KEYS | {"filter", "card"}):
        return None
    destination = effect.get("destination") or effect.get("to")
    origin = effect.get("from") or effect.get("source")
    choice = effect.get("choice")
    count = effect.get("count")
    if destination != "hand":
        return None
    # Named card fetch from any non-hand pile into hand (e.g. Summon Forth).
    named_card = effect.get("card")
    if (
        origin == "any_non_hand"
        and isinstance(named_card, str)
        and named_card != "self"
        and choice == "all"
        and count in {None, "all"}
        and not effect.get("filter")
    ):
        card_id = named_card if named_card.isupper() else class_to_entity_id(named_card)
        return {"kind": "tutor", "scope": "any_non_hand", "choice": "all", "count": "all", "filter": {"card": card_id}}
    if origin not in {"draw", "discard"} or named_card is not None:
        return None
    flt = _normalize_tutor_filter(effect.get("filter"))
    if flt is None:
        return None
    if choice == "all" and count in {None, "all"}:
        return {"kind": "tutor", "scope": origin, "choice": "all", "count": "all", "filter": flt}
    if choice not in {"choose", "random"} or effect_text_only(effect) or "count_text" in effect:
        return None
    if isinstance(count, bool) or not isinstance(count, (int, float)) or count <= 0:
        return None
    amount = float(count) + (float(effect.get("count_upgrade") or 0.0) if upgraded else 0.0)
    return {"kind": "tutor", "scope": origin, "choice": choice, "count": amount, "filter": flt}


def _generated(
    repository: RelationalRepository,
    effect: Mapping,
    upgraded: bool,
    card_id: str,
    depth: int,
    *,
    owner_color: Optional[str] = None,
) -> tuple[Optional[Generated], tuple[str, ...]]:
    """Resolve one ``add_card`` effect to a named card or conservative pool mean."""

    extra = {key for key in set(effect) - ADD_CARD_KEYS if not key.endswith("_text")}
    if extra:
        return None, (f"card_effect_unsupported:{card_id}:add_card:{sorted(extra)[0]}",)
    if effect.get("destination") not in ADD_CARD_DESTINATIONS:
        return None, (f"card_effect_unsupported:{card_id}:add_card:destination",)
    count = effect.get("count")
    if not isinstance(count, (int, float)) or isinstance(count, bool):
        return None, (f"card_effect_unsupported:{card_id}:add_card:unnamed_or_dynamic",)
    if depth > 0:
        # A generated card that generates again (e.g. Anger's copies) is
        # followed one level only.
        return None, (f"card_effect_unsupported:{card_id}:add_card:generated_chain_truncated",)
    target = effect.get("card")
    amount = float(count) + (
        float(effect.get("count_upgrade") or 0.0) + float(effect.get("upgrade") or 0.0) if upgraded else 0.0
    )
    if target:
        follows_upgrade = any(effect.get(k) for k in (
            "upgraded_if_self_upgraded", "upgraded_if_this_upgraded", "copy_of_self",
        ))
        upgrade = 1 if effect.get("upgraded_generated") or (follows_upgrade and upgraded) else 0
        profile, gaps = card_profile(repository, str(target).upper(), upgrade, _depth=depth + 1)
        if profile is None:
            return None, (f"generated_card_fact_missing:{card_id}:{target}", *gaps)
        if effect.get("free") in (True, "this_turn"):
            profile = replace(profile, cost=0.0) if profile.cost is not None else profile
        return Generated(profile, amount, str(effect["destination"])), tuple(
            f"generated:{card_id}:{gap}" for gap in gaps
        )
    if "pool" in effect:
        spec = _parse_pool_spec(effect, owner_color, upgraded)
        if spec is None:
            return None, (f"card_effect_unsupported:{card_id}:add_card:pool",)
        color, card_type, rarity, free_mode, gen_upgraded, choose_from, exclude_card = spec
        profile = _pool_mean_profile(
            repository, color, card_type, rarity, free_mode, gen_upgraded, choose_from,
            exclude_card=exclude_card, add_keyword=effect.get("add_keyword"),
        )
        if profile is None:
            return None, (f"card_effect_unsupported:{card_id}:add_card:pool",)
        return Generated(profile, amount, str(effect["destination"])), ()
    return None, (f"card_effect_unsupported:{card_id}:add_card:unnamed_or_dynamic",)


def _transformed(
    repository: RelationalRepository,
    effect: Mapping,
    upgraded: bool,
    card_id: str,
    depth: int,
) -> tuple[Optional[Generated], tuple[str, ...]]:
    """Resolve one ``transform_cards`` effect to the card it turns cards into.

    CardCmd.Transform puts a newly created card in the place of the chosen
    one for the rest of the fight. It is scored as copies of the result card
    made where the replaced cards sit (the hand: playable this turn; the
    draw pile: drawn later), like ``add_card``.

    Approximation: the replaced cards are not taken out of the deck; the
    results that stay in the fight dilute every card's draws instead, which
    amounts to each result replacing an average card. The player gives up
    the card they need least (a Status, a Curse, a card the turn cannot pay
    for), so this leans low. A result that exhausts (all the Minion cards)
    leaves the fight after its play and is not diluting; its replaced card is
    simply gone, and the thinner deck that follows is not counted, nor are
    the removed cards taken out of other estimates (Status cards in combat).
    Every card is taken to be transformable (``IsTransformable`` is not
    recorded in the facts).

    How many cards one play replaces (estimates of the engine, ``_estimate``):

    * choose N in hand: N, at most the other cards of the turn's hand;
    * choose N in the draw pile: N, at most the average draw pile;
    * all Status cards in hand (Compact): the Status cards drawn per turn;
    * any number in hand (Guards): the cards the turn leaves unplayed. Each
      of them would do nothing this turn, so a player gives them up for a
      free result card at least; playable cards worse than the result are
      not counted, which leans low.

    The result is upgraded when this card is and the fact says it follows.
    Random results (Entropy), whole card types the turn would have played
    (Primal Force: every Attack in hand) and other shapes stay gaps.
    """

    def gap(reason: str) -> tuple[None, tuple[str, ...]]:
        return None, (f"card_effect_unsupported:{card_id}:transform_cards:{reason}",)

    extra = {key for key in set(effect) - TRANSFORM_KEYS if not key.endswith("_text")}
    if extra:
        return gap(f"key:{sorted(extra)[0]}")
    into, scope = str(effect.get("into") or ""), effect.get("scope")
    choice, count, flt = effect.get("choice"), effect.get("count"), effect.get("filter") or {}
    fixed = isinstance(count, (int, float)) and not isinstance(count, bool)
    if not into or into == "random":
        return gap(f"into:{into or 'missing'}")
    if choice == "choose" and fixed and not flt and scope in {"hand", "draw"}:
        targets = "other_cards_in_hand" if scope == "hand" else "draw_pile"
    elif choice == "choose" and count == "any" and not flt and scope == "hand":
        targets = "unplayed_cards_in_hand"
    elif choice == "all" and count is None and flt == {"card_type": "Status"} and scope == "hand":
        targets = "status_cards_in_hand"
    else:
        shape = f"filter:{flt.get('card_type')}" if flt else f"{choice or count}"
        return gap(f"{scope}:{shape}")
    if depth > 0:
        return gap("generated_chain_truncated")
    follows = effect.get("upgraded_if_self_upgraded") or effect.get("upgraded_result_if_upgraded")
    result_id = into if into.isupper() else class_to_entity_id(into)
    profile, gaps = card_profile(repository, result_id, 1 if follows and upgraded else 0, _depth=depth + 1)
    if profile is None:
        return None, (f"generated_card_fact_missing:{card_id}:{result_id}", *gaps)
    return Generated(profile, float(count) if fixed else None, str(scope), targets), tuple(
        f"generated:{card_id}:{g}" for g in gaps
    )


def _keeps_exhausted_damage(effect: Mapping) -> bool:
    """The reviewed ``then`` of an exhaust says this card's own Damage grows
    by the exhausted card's damage for its later plays.

    Thrash (OnPlay): after its attack it exhausts a random Attack from the
    hand and adds that card's damage (through Hook.ModifyDamage) to its own
    Damage.BaseValue for the rest of the fight. Any other ``then`` stays a
    gap (``effect_key:then``).
    """

    then = str(effect.get("then") or "")
    return "Damage base value increases by the exhausted card's damage" in then and "later plays" in then


def _upgrade_branch(effect: Mapping, upgraded: bool) -> dict:
    """An upgrade effect whose upgraded card takes another branch, recorded
    as ``upgraded`` overrides (Armaments: ``if IsUpgraded`` every upgradable
    card in hand, else one chosen card)."""

    branch = {k: v for k, v in effect.items() if k != "upgraded"}
    if upgraded:
        branch.update(effect["upgraded"])
    return branch


def _choice_branch(effect: Mapping, upgraded: bool) -> Mapping:
    """Resolve ``choice_upgraded`` on card-set / move effects (e.g. True Grit:
    random unupgraded, choose upgraded)."""

    if "choice_upgraded" not in effect or effect.get("kind") not in (CARD_SET_EFFECTS | {"move_card"}):
        return effect
    upgraded_choice = effect.get("choice_upgraded")
    if not isinstance(upgraded_choice, str):
        return effect
    if effect.get("kind") in CARD_SET_EFFECTS and upgraded_choice not in {"random", "choose", "all"}:
        return effect
    branch = {k: v for k, v in effect.items() if k != "choice_upgraded"}
    if upgraded:
        branch["choice"] = upgraded_choice
    return branch


def _hand_replacement(effects: list) -> bool:
    """Recognize the complete hand -> draw, shuffle, draw sequence only."""

    if len(effects) != 3:
        return False
    move, shuffle, draw = effects
    return (
        move == {"kind": "move_card", "from": "hand", "to": "draw",
                 "count": None, "count_scale": {"per": "hand_size"}}
        and shuffle.get("kind") == "shuffle" and not set(shuffle) - {"kind", "amount_text"}
        and draw.get("kind") == "draw" and not set(draw) - {"kind", "amount", "upgrade"}
        and draw.get("amount") is not None and not effect_unsupported(draw)
    )


def _unplayable_penalty(mechanic: Mapping, upgraded: bool) -> Optional[tuple[float, float, float, float]]:
    """Fixed HP, energy, Weak and Frail losses for one exposure to the card."""

    if set(mechanic) - {"when", "effect", "condition", "filter", "limit", "note"} or mechanic.get("limit") is not None:
        return None
    effect = mechanic.get("effect") or {}
    if (mechanic.get("when") == "turn_end" and not mechanic.get("filter")
            and mechanic.get("condition") == {"this_card_in_pile": "Hand"}
            and effect.get("kind") == "apply_power"
            and effect.get("target") == "self"
            and effect.get("power") in {"Weak", "Frail"}
            and not (set(effect) - {"kind", "power", "target", "amount", "upgrade"})):
        amount = _amount(effect, upgraded)
        if amount > 0:
            if effect["power"] == "Weak":
                return 0.0, 0.0, amount, 0.0
            return 0.0, 0.0, 0.0, amount
    if set(effect) - {"kind", "amount", "upgrade", "unblockable"} or effect_unsupported(effect):
        return None
    amount = _amount(effect, upgraded)
    if (mechanic.get("when") == "turn_end" and not mechanic.get("filter")
            and mechanic.get("condition") == {"this_card_in_pile": "Hand"}
            and effect.get("kind") == "hp_loss" and amount > 0):
        return amount, 0.0, 0.0, 0.0
    if (mechanic.get("when") == "card_drawn" and not mechanic.get("condition")
            and mechanic.get("filter") == {"self": True}
            and effect.get("kind") == "energy" and amount < 0):
        return 0.0, -amount, 0.0, 0.0
    return None


def card_profile(
    repository: RelationalRepository,
    card_id: str,
    upgrades: int,
    _depth: int = 0,
) -> tuple[Optional[CardProfile], tuple[str, ...]]:
    """Resolve one card instance.

    Without a reviewed fact there is nothing to score (``None``). With one,
    effects the engine cannot convert yet are left out and returned as gaps,
    so the rest of the card is still scored and the omission is disclosed.
    """

    fact = repository.find_assembly_fact("cards", card_id)
    if fact is None or fact.get("status") != "converted":
        return None, (f"card_fact_missing:{card_id}",)
    if upgrades > 1:
        return None, (f"card_upgrade_count_unmodeled:{card_id}",)
    upgraded = upgrades == 1
    card_row = repository.find_card(card_id)
    owner_color = str(card_row.get("color") or "").lower() if card_row else None
    rarity = str(card_row.get("rarity_key") or "").lower() if card_row else ""
    effects, powers, generates, gaps = [], [], [], []
    returns: Optional[str] = None
    growth: Optional[Mapping] = None    # an exhaust whose card's damage this card keeps
    # What the review registered as impossible to know is disclosed with the
    # card, for itself and for every power it applies.
    gaps.extend(_unknowable(fact, f"cards:{card_id}"))
    raw_effects = fact.get("effects") or []
    if _hand_replacement(raw_effects):
        effects.append({"kind": "redraw", "amount": _amount(raw_effects[2], upgraded)})
        raw_effects = []
    for effect in raw_effects:
        if isinstance(effect, Mapping) and effect.get("kind") == "apply_power" and effect.get("power"):
            power_id = class_to_entity_id(str(effect["power"]))
            gaps.extend(_unknowable(repository.find_assembly_fact("powers", power_id), f"powers:{power_id}"))
    for effect in raw_effects:
        if isinstance(effect, Mapping):
            effect = _choice_branch(effect, upgraded)
            override = effect.get("condition_upgrade")
            if (isinstance(override, Mapping) and override
                    and override.keys() == (effect.get("condition") or {}).keys()):
                effect = dict(effect)
                del effect["condition_upgrade"]
                if upgraded:
                    effect["condition"] = override
        weakened = _enemy_strength_down(repository, effect, upgraded) if isinstance(effect, Mapping) else None
        if weakened is not None:
            effects.append(weakened)
            continue
        if isinstance(effect, Mapping) and effect.get("kind") == "move_card":
            back = _returns_after_play(effect)
            if back == "hand":
                # Back in the hand it is still discarded at the end of the
                # turn: the gain is replays within the turn, not modeled.
                gaps.append(f"card_effect_unsupported:{card_id}:returns_to_hand_replays")
                continue
            if back is not None:
                returns = back
                continue
            moved = (
                _move_to_hand(effect, upgraded)
                or _move_to_draw_top(effect, upgraded)
                or _filtered_draw_to_hand(effect, upgraded)
            )
            if moved is not None:
                effects.append(moved)
                continue
        if isinstance(effect, Mapping) and effect.get("kind") in {"add_card", "transform_cards"}:
            if effect["kind"] == "add_card":
                generated, generated_gaps = _generated(
                    repository, effect, upgraded, card_id, _depth, owner_color=owner_color,
                )
            else:
                generated, generated_gaps = _transformed(repository, effect, upgraded, card_id, _depth)
            gaps.extend(generated_gaps)
            if generated is not None:
                generates.append(generated)
            continue
        power = effect.get("power")
        if (
            effect.get("kind") == "apply_power" and effect.get("target") == "self"
            and power not in SELF_POWERS
        ):
            extra = sorted(
                key for key in effect
                if key not in POWER_EFFECT_KEYS and not key.endswith("_text") or key in VALUE_TEXT_KEYS
            )
            if extra:
                gaps.append(f"card_effect_unsupported:{card_id}:power_effect_key:{extra[0]}")
                continue
            use, use_gaps = power_use(
                repository, str(power), _amount(effect, upgraded),
                owner_color=owner_color, _depth=_depth,
            )
            gaps.extend(use_gaps)
            if use is not None:
                powers.append(use)
            continue
        if effect.get("kind") == "exhaust_other" and _keeps_exhausted_damage(effect):
            # Thrash: the ``then`` is valued on the damage below.
            effect = growth = {k: v for k, v in effect.items() if k != "then"}
        if effect.get("kind") == "upgrade_cards" and isinstance(effect.get("upgraded"), Mapping):
            effect = _upgrade_branch(effect, upgraded)
        reason = effect_unsupported({k: v for k, v in effect.items() if k != "count_upgrade"})
        if reason:
            gaps.append(f"card_effect_unsupported:{card_id}:{reason}")
            continue
        if "drawn_card_type" in (effect.get("condition") or {}) and not (
            effects and effects[-1]["kind"] == "draw" and effects[-1]["amount"] > 0
            and not effects[-1].get("condition")
        ):
            gaps.append(f"card_effect_unsupported:{card_id}:condition:drawn_card_type")
            continue
        if effect.get("amount_from") == "damage_dealt" and not any(
            e.get("kind") == "damage" for e in effects
        ):
            gaps.append(f"card_effect_unsupported:{card_id}:effect_key:amount_from")
            continue
        partial = effect_text_only(effect)
        if partial:
            # Counted at its structured base value; the rest is disclosed.
            gaps.append(f"card_effect_unsupported:{card_id}:{partial}")
        resolved = {**effect, "amount": _amount(effect, upgraded)}
        if "bonus_if_upgraded" in effect:
            bonus = resolved.pop("bonus_if_upgraded")
            if not effect.get("per_x") or isinstance(bonus, bool) or not isinstance(bonus, (int, float)):
                gaps.append(f"card_effect_unsupported:{card_id}:effect_value:bonus_if_upgraded")
                continue
            resolved["x_bonus"] = float(bonus) if upgraded else 0.0
        if effect.get("hits") == "X":
            # X counts hits, not damage: the engine sets hits to the X spent.
            resolved.pop("per_x", None)
            resolved["hits"] = 1.0
            resolved["hits_x"] = True
        if "count_upgrade" in effect:
            resolved.pop("count_upgrade")
            if upgraded and isinstance(effect.get("count"), (int, float)):
                resolved["count"] = float(effect["count"]) + float(effect["count_upgrade"] or 0.0)
        if effect.get("kind") == "evoke_orb" and upgraded:
            resolved["count"] = float(effect.get("count") or 0.0) + float(effect.get("upgrade") or 0.0)
        if upgraded and "scale" in effect:
            scale = dict(effect["scale"])
            scale["factor"] = float(scale.get("factor") or 0.0) + float(scale.get("factor_upgrade") or 0.0)
            resolved["scale"] = scale
        if upgraded and effect.get("hits_upgrade"):
            # Some upgrades add hits rather than damage (e.g. Sword Boomerang).
            resolved["hits"] = float(effect.get("hits") or 1) + float(effect["hits_upgrade"])
        if upgraded and effect.get("aim_multiplier_upgrade"):
            # Some upgrades raise the arrow Aim multiplier (e.g. Heavy Shot v0.114.0).
            resolved["aim_multiplier"] = float(effect.get("aim_multiplier") or 1.0) + float(effect["aim_multiplier_upgrade"])
        if effect is growth:
            resolved["grows_own_damage"] = True
        effects.append(resolved)
    if any(e.get("grows_own_damage") for e in effects):
        damage = [e for e in effects if e.get("kind") == "damage"]
        if len(damage) == 1 and "scale" not in damage[0]:
            # The kept damage is added to Damage.BaseValue: every hit of the
            # card's later plays (see ``_Engine._exhausted_damage``).
            damage[0]["scale"] = {"per": "own_exhausted_damage", "factor": 1.0}
        else:
            gaps.append(f"card_effect_unsupported:{card_id}:exhaust_growth")
    cost_rule = _cost_rule(fact.get("cost_modifier")) if fact.get("cost_modifier") else None
    if fact.get("cost_modifier") and cost_rule is None:
        gaps.append(f"card_effect_unsupported:{card_id}:cost_modifier")
    raw_stars = fact.get("star_cost")
    star_x = raw_stars == "X"
    if star_x:
        gaps.append(f"card_effect_unsupported:{card_id}:star_cost:X")
        star_cost = None
    elif isinstance(raw_stars, dict):
        star_cost = float(raw_stars.get("upgraded" if upgraded else "base") or 0.0)
    else:
        star_cost = None
    raw_cost = fact.get("cost")
    # X-cost cards record their cost as "X" rather than a base/upgraded pair.
    cost = raw_cost if not isinstance(raw_cost, dict) else raw_cost.get("upgraded" if upgraded else "base")
    keywords = set(fact.get("keywords") or ())
    if upgraded:
        changes = fact.get("upgrade_keywords") or {}
        keywords -= set(changes.get("remove") or ())
        keywords |= set(changes.get("add") or ())
    for keyword in sorted(keywords - MODELED_KEYWORDS):
        gaps.append(f"card_keyword_unmodeled:{card_id}:{keyword}")
    hp_loss = energy_loss = held_weak = held_frail = 0.0
    for mechanic in fact.get("mechanics") or ():
        if mechanic.get("when") in RUN_ONLY_WHEN:
            continue
        penalty = _unplayable_penalty(mechanic, upgraded) if cost is None and "Unplayable" in keywords else None
        if penalty is None:
            gaps.append(f"card_effect_unsupported:{card_id}:mechanics")
        else:
            hp_loss += penalty[0]
            energy_loss += penalty[1]
            held_weak += penalty[2]
            held_frail += penalty[3]
    upgraded_profile = None
    if not upgraded and _depth == 0 and str(fact.get("card_type") or "") not in NOT_UPGRADABLE_TYPES:
        # Used when an in-fight upgrade picks this card. What only the
        # upgraded card cannot convert is disclosed with it.
        upgraded_profile, upgraded_gaps = card_profile(repository, card_id, 1)
        gaps.extend(f"upgraded:{gap}" for gap in upgraded_gaps if gap not in gaps)
    return CardProfile(
        card_id=card_id,
        cost=None if cost is None or cost == "X" else float(cost),
        x_cost=cost == "X",
        card_type=str(fact.get("card_type") or ""),
        tags=frozenset(fact.get("tags") or ()),
        upgraded=upgraded,
        exhausts_self="Exhaust" in keywords or any(e.get("kind") == "exhaust_self" for e in effects),
        ethereal="Ethereal" in keywords,
        sly="Sly" in keywords,
        retain="Retain" in keywords,
        innate="Innate" in keywords,
        returns=None if "Exhaust" in keywords else returns,
        effects=tuple(effects),
        powers=tuple(powers),
        generates=tuple(generates),
        star_cost=star_cost,
        cost_rule=cost_rule,
        upgraded_profile=upgraded_profile,
        star_x=star_x,
        held_hp_loss=hp_loss,
        draw_energy_loss=energy_loss,
        held_weak=held_weak,
        held_frail=held_frail,
        rarity=rarity,
    ), tuple(dict.fromkeys(gaps))  # a card may repeat one unsupported effect


def enchant(profile: CardProfile, fact: Optional[Mapping], amount: float) -> tuple[CardProfile, tuple[str, ...]]:
    """Apply an enchantment that changes this card's own numbers.

    Supported: flat or multiplied damage/block on the enchanted card and
    effects added to each of its plays. Once-per-combat riders, replays and
    keyword changes are returned as a gap.
    """

    if fact is None or fact.get("status") != "converted":
        return profile, (f"enchantment_fact_missing:{profile.card_id}",)
    effects = [dict(e) for e in profile.effects]
    gaps = []
    if fact.get("adds_keywords") or fact.get("removes_keywords"):
        gaps.append(f"enchantment_unsupported:{profile.card_id}:keywords")
    for mechanic in fact.get("mechanics") or ():
        m = {k: v for k, v in mechanic.items() if v is not None and k not in {"scope", "applies_to"}}
        if mechanic.get("scope") != "enchanted_card" or m.get("limit"):
            gaps.append(f"enchantment_unsupported:{profile.card_id}:{m.get('modifier') or m.get('when')}")
            continue
        name = m.get("modifier")
        if name in {"damage", "block"} and set(m) <= {"modifier", "add", "add_per_stack", "multiply", "filter"} \
                and set(m.get("filter") or {}) <= {"powered_attack"}:
            add = float(m.get("add") or 0.0) + float(m.get("add_per_stack") or 0.0) * amount
            for effect in effects:
                if effect.get("kind") == name and effect.get("source") != "osty":
                    effect["amount"] = (float(effect.get("amount") or 0.0) + add) * float(m.get("multiply") or 1.0)
            continue
        effect = m.get("effect") or {}
        if m.get("when") == "card_played" and (m.get("filter") or {}) == {"self": True} \
                and set(m) <= {"when", "filter", "effect"}:
            added = {k: v for k, v in effect.items() if k not in {"amount_per_stack", "upgrade"}}
            added["amount"] = float(effect.get("amount") or 0.0) + float(effect.get("amount_per_stack") or 0.0) * amount
            if effect_unsupported(added) is None:
                effects.append(added)
                continue
        gaps.append(f"enchantment_unsupported:{profile.card_id}:{name or m.get('when')}")
    # An in-fight upgrade keeps the enchantment on the card.
    upgraded = enchant(profile.upgraded_profile, fact, amount)[0] if profile.upgraded_profile else None
    return replace(profile, effects=tuple(effects), upgraded_profile=upgraded), tuple(gaps)


def _relic_projection(mechanic: Mapping) -> bool:
    """Validate the period/window separately, then the ordinary combat effect."""
    base = dict(mechanic)
    if base.get("counter") == "run" and "modifier" in base:
        period = {"damage": "every", "hand_draw": "every_turns"}.get(base["modifier"])
        if not period or type(base.get(period)) is not int or base[period] <= 0:
            return False
        del base["counter"], base[period]
        if set(base) & {"turns", "turns_from", "every_turns"}:
            return False
    elif base.get("when") in {"combat_start", "turn_start"}:
        if base.get("limit") == "next_combat_only":
            del base["limit"]
        else:
            uses = base.pop("uses", None)
            if not isinstance(uses, Mapping) or set(uses) != {"combats"}:
                return False
            if type(uses["combats"]) is not int or uses["combats"] <= 0:
                return False
    else:
        return False
    return unsupported_reason(base) is None


def relic_profile(
    repository: RelationalRepository,
    relic_id: str,
) -> tuple[Optional[RelicProfile], tuple[str, ...]]:
    fact = repository.find_assembly_fact("relics", relic_id)
    if fact is None or fact.get("status") != "converted":
        return None, (f"relic_fact_missing:{relic_id}",)
    supported, relic_powers, gaps = [], [], list(_unknowable(fact, f"relics:{relic_id}"))
    projections = []
    for mechanic in fact.get("mechanics") or ():
        # SongBow (starter relic) uses AfterRoomEntered gated on CombatRoom
        # (all three combat room types), firing once on entering every fight.
        if isinstance(mechanic, Mapping) and mechanic.get("when") == "room_entered":
            flt = mechanic.get("filter")
            rt = flt.get("room_type") if isinstance(flt, Mapping) and set(flt) == {"room_type"} else None
            if rt == "CombatRoom" or (isinstance(rt, list) and set(rt) == {"Monster", "Elite", "Boss"}):
                mechanic = {k: v for k, v in mechanic.items() if k != "filter"}
                mechanic["when"] = "combat_start"
        mechanic, generated_gaps = _mechanic_cards(repository, mechanic)
        gaps.extend(generated_gaps)
        effect = mechanic.get("effect") or {}
        if (
            mechanic.get("when") == "combat_start" and set(mechanic) <= {"when", "effect"}
            and effect.get("kind") == "apply_power" and effect.get("target") == "self"
            and effect.get("power") not in SELF_POWERS
            and not ({k for k in effect if not k.endswith("_text")} - POWER_EFFECT_KEYS)
        ):
            # A power held from the start of every fight (e.g. Bronze Scales'
            # Thorns, or Gorget's Plating): its own mechanics apply over the fight.
            use, use_gaps = power_use(repository, str(effect["power"]), float(effect.get("amount") or 0.0))
            if use is not None and use.duration == "combat":
                supported.extend(use.mechanics)
                gaps.extend(use_gaps)
                continue
            if use is not None and use.duration == "turns_decrement" and use.mechanics:
                relic_powers.append(use)
                gaps.extend(use_gaps)
                continue
        reason = unsupported_reason(mechanic)
        if reason and _relic_projection(mechanic):
            projections.append(mechanic)
        elif reason:
            gaps.append(f"relic_mechanic_unsupported:{relic_id}:{reason}")
        else:
            supported.append(mechanic)
    for mechanic in fact.get("mechanics") or ():
        effect = mechanic.get("effect") if isinstance(mechanic, Mapping) else None
        if isinstance(effect, Mapping) and effect.get("kind") == "apply_power" and effect.get("power"):
            power_id = class_to_entity_id(str(effect["power"]))
            gaps.extend(_unknowable(repository.find_assembly_fact("powers", power_id), f"powers:{power_id}"))
    return RelicProfile(
        relic_id, str(fact.get("category") or ""), tuple(supported), tuple(relic_powers), tuple(projections),
    ), tuple(dict.fromkeys(gaps))


def adjust_added_card(
    card: CardProfile,
    relics: Iterable[RelicProfile],
    repository: RelationalRepository,
) -> CardProfile:
    """Apply ``card_added_to_deck`` upgrade modifiers to a newly taken card."""

    for relic in relics:
        for mechanic in relic.mechanics:
            if mechanic.get("modifier") != "card_added_to_deck" or card.upgraded:
                continue
            flt = mechanic.get("filter") or {}
            if "card_type" in flt and card.card_type != flt["card_type"]:
                continue
            if "tag" in flt and flt["tag"] not in card.tags:
                continue
            upgraded, _ = card_profile(repository, card.card_id, 1)
            if upgraded is not None:
                card = upgraded
    return card
