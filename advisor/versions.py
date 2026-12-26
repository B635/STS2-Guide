"""Version identities emitted by the shipped deterministic policy code."""

POLICY_BUNDLE_VERSION = "extended-decision-policy-v15"
# The previous card-reward policy: an evaluation baseline only, never shipped.
CARD_REWARD_POLICY_VERSION = "card_reward:contextual_mechanics_v5"
DECK_FITNESS_POLICY_VERSION = "card_reward:deck_fitness_3_3"
# The version the shipped host answers card rewards with.
ACTIVE_CARD_REWARD_POLICY_VERSION = DECK_FITNESS_POLICY_VERSION
ROUTE_POLICY_VERSION = "route:mode_aware_risk_v7"
MERCHANT_POLICY_VERSION = "merchant_deck_fitness_v11"
CAMPFIRE_POLICY_VERSION = "campfire_structured_v10"
NEOW_POLICY_VERSION = "neow_relic_choice_v9"
EVENT_POLICY_VERSION = "event_structured_allowlist_v9"
DECK_EDIT_POLICY_VERSION = "deck_edit:structured_targets_v9"
