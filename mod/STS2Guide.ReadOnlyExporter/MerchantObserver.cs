using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;

namespace STS2Guide.ReadOnlyExporter;

internal static class MerchantObserver
{
    private static readonly object Gate = new();
    private static readonly Dictionary<
        NMerchantInventory,
        MerchantSession
    > Sessions = new(ReferenceEqualityComparer.Instance);
    private static NMerchantInventory? _owner;

    internal static void TryObserve(NMerchantInventory owner)
    {
        lock (Gate)
        {
            if (!ReleaseCapabilityGate.IsEnabled("merchant"))
            {
                Sessions.Remove(owner);
                GenericAdviceController.Hide(owner);
                return;
            }
            if (!owner.IsOpen || owner.Inventory is null)
            {
                return;
            }
            RunStateReader.Observe(owner.Inventory.Player);
            if (!TryBuildCandidates(
                owner.Inventory,
                out var candidates,
                out var orderedEntries,
                out var byEntry
            ))
            {
                Sessions.Remove(owner);
                GenericAdviceController.Hide(owner);
                return;
            }
            var pending = StateEventWriter.EmitGenericDecision(
                "merchant",
                candidates,
                new DecisionContext
                {
                    CanSkip = false,
                    CanReroll = false,
                    RewardSource = "MERCHANT",
                },
                owner.Inventory
            );
            if (pending is null)
            {
                Sessions.Remove(owner);
                GenericAdviceController.Hide(owner);
                return;
            }
            _owner = owner;
            Sessions[owner] = new MerchantSession(
                pending.DecisionId,
                owner.Inventory,
                orderedEntries,
                byEntry
            );
            GenericAdviceController.Show(
                owner,
                pending,
                "商店建议"
            );
        }
    }

    internal static void OnInventoryUpdated(MerchantEntry entry)
    {
        lock (Gate)
        {
            var owner = _owner;
            var inventory = owner?.Inventory;
            if (owner is null
                || inventory is null
                || !owner.IsOpen
                || !inventory.AllEntries.Any(candidate =>
                    ReferenceEquals(candidate, entry)
                ))
            {
                return;
            }
            TryObserve(owner);
        }
    }

    internal static void OnClosed(NMerchantInventory owner)
    {
        lock (Gate)
        {
            StateEventWriter.EmitGenericOwnerClosed(owner);
            GenericAdviceController.Hide(owner);
            Sessions.Remove(owner);
            if (ReferenceEquals(owner, _owner))
            {
                _owner = null;
            }
        }
    }

    internal static IReadOnlyList<InPlaceBadgeTarget> ResolveBadges(
        NMerchantInventory owner,
        string decisionId,
        IReadOnlyDictionary<string, GenericCandidateAdvice> adviceById,
        double? leaveScore)
    {
        lock (Gate)
        {
            if (!InPlaceBadgeBinding.IsLive(owner)
                || !owner.IsOpen
                || owner.Inventory is null
                || !Sessions.TryGetValue(owner, out var session)
                || session.DecisionId != decisionId
                || !ReferenceEquals(session.Inventory, owner.Inventory))
            {
                return [];
            }
            var liveEntries = owner.Inventory.AllEntries.ToList();
            if (!InPlaceBadgeBinding.SequencesMatch(
                session.OrderedEntries,
                liveEntries,
                (entry, index) => TryReadEntryIdentity(entry, out var liveIdentity)
                    && liveIdentity == session.OrderedIdentities[index]))
            {
                return [];
            }
            if (!InPlaceBadgeBinding.TryResolveKeyed(
                owner.GetAllSlots(),
                slot => InPlaceBadgeBinding.IsLive(slot),
                slot => slot.IsVisibleInTree(),
                slot => slot.Entry,
                allowNullKey: true,
                checkHiddenKeys: true,
                (slot, entry) =>
                {
                    if (!session.ByEntry.TryGetValue(entry, out var binding)
                        || !TryReadEntryIdentity(entry, out var liveIdentity)
                        || liveIdentity != binding.Identity)
                    {
                        return (KeyedAnchorCheck.FailClosed, default(InPlaceBadgeTarget));
                    }
                    if (slot.Entry is null
                        || !slot.Entry.IsStocked
                        || !slot.Entry.EnoughGold)
                    {
                        return (KeyedAnchorCheck.Skip, default(InPlaceBadgeTarget));
                    }
                    if (!adviceById.TryGetValue(binding.CandidateId, out var advice)
                        || !advice.Eligible)
                    {
                        return (KeyedAnchorCheck.FailClosed, default(InPlaceBadgeTarget));
                    }
                    return (
                        KeyedAnchorCheck.Emit,
                        new InPlaceBadgeTarget(
                            slot,
                            slot.Hitbox,
                            advice.Score,
                            advice.Recommended,
                            leaveScore
                        )
                    );
                },
                out var targets))
            {
                return [];
            }
            return targets;
        }
    }

    private static bool TryBuildCandidates(
        MerchantInventory inventory,
        out List<DecisionCandidateEnvelope> candidates,
        out List<MerchantSlotBinding> orderedEntries,
        out Dictionary<MerchantEntry, MerchantSlotBinding> byEntry)
    {
        candidates = [];
        orderedEntries = [];
        byEntry = new Dictionary<MerchantEntry, MerchantSlotBinding>(
            ReferenceEqualityComparer.Instance
        );
        var entries = inventory.AllEntries.ToList();
        for (var index = 0; index < entries.Count; index++)
        {
            var entry = entries[index];
            if (!TryBuildCandidate(
                entry,
                index,
                inventory,
                out var candidate,
                out var identity
            ))
            {
                Log.Error(
                    "[STS2-Guide] Merchant observation stopped: "
                    + "an entry did not expose a supported public model."
                );
                candidates = [];
                orderedEntries = [];
                byEntry = [];
                return false;
            }
            candidates.Add(candidate);
            var binding = new MerchantSlotBinding(
                entry,
                candidate.CandidateId,
                identity
            );
            orderedEntries.Add(binding);
            byEntry[entry] = binding;
        }
        candidates.Add(new DecisionCandidateEnvelope
        {
            CandidateId = "leave",
            Kind = "leave",
            EntityId = null,
            Label = "离开",
            Eligible = true,
            UnavailableReason = null,
            Costs = [],
            Payload = new CandidatePayload(),
        });
        return true;
    }

    private static bool TryBuildCandidate(
        MerchantEntry entry,
        int index,
        MerchantInventory inventory,
        out DecisionCandidateEnvelope candidate,
        out MerchantEntryIdentity identity)
    {
        var stocked = entry.IsStocked;
        var eligible = stocked && entry.EnoughGold;
        var unavailableReason = eligible
            ? null
            : stocked
                ? "insufficient_gold"
                : "sold_out";
        string offerKind;
        string? entityId;
        int? upgrades = null;
        string label;
        ChoiceEffect effect;

        switch (entry)
        {
            case MerchantCardEntry cardEntry
                when cardEntry.CreationResult?.Card is not null:
            {
                var model = cardEntry.CreationResult.Card;
                upgrades = model.CurrentUpgradeLevel;
                offerKind = "card";
                entityId = StableIds.FromType(
                    model.GetType(),
                    "Model",
                    "Card"
                );
                label = string.IsNullOrWhiteSpace(model.Title)
                    ? entityId
                    : model.Title;
                effect = EntityEffect(
                    "add_card",
                    "cards",
                    entityId,
                    "game_api:merchant_card_entry"
                );
                break;
            }
            case MerchantRelicEntry relicEntry
                when relicEntry.Model is not null:
            {
                var model = relicEntry.Model;
                offerKind = "relic";
                entityId = StableIds.FromType(
                    model.GetType(),
                    "Model",
                    "Relic"
                );
                label = LocalizedLabel(
                    model.Title.GetFormattedText(),
                    entityId
                );
                effect = EntityEffect(
                    "add_relic",
                    "relics",
                    entityId,
                    "game_api:merchant_relic_entry"
                );
                break;
            }
            case MerchantPotionEntry potionEntry
                when potionEntry.Model is not null:
            {
                var model = potionEntry.Model;
                offerKind = "potion";
                entityId = StableIds.FromType(
                    model.GetType(),
                    "Model",
                    "Potion"
                );
                label = LocalizedLabel(
                    model.Title.GetFormattedText(),
                    entityId
                );
                effect = EntityEffect(
                    "add_potion",
                    "potions",
                    entityId,
                    "game_api:merchant_potion_entry"
                );
                break;
            }
            case MerchantCardRemovalEntry:
                offerKind = "card_removal";
                entityId = null;
                label = "移除一张牌";
                effect = new ChoiceEffect
                {
                    Kind = "remove_card",
                    EntityType = "cards",
                    EntityId = null,
                    TargetMode = "choose",
                    Certainty = "exact",
                    SourceCode =
                        "game_api:merchant_card_removal_entry",
                };
                break;
            default:
                candidate = null!;
                identity = default;
                return false;
        }

        var cost = Math.Max(0, entry.Cost);
        var slotId = $"merchant:{offerKind}:{index}";
        identity = new MerchantEntryIdentity(
            offerKind,
            entityId,
            upgrades,
            cost,
            stocked,
            eligible
        );
        candidate = new DecisionCandidateEnvelope
        {
            CandidateId = entityId is null
                ? slotId
                : $"{slotId}:{entityId}",
            Kind = "merchant_offer",
            EntityId = entityId,
            Label = label,
            Eligible = eligible,
            UnavailableReason = unavailableReason,
            Costs =
            [
                new DecisionCost
                {
                    Kind = "gold",
                    Amount = cost,
                    ResourceId = null,
                },
            ],
            Payload = new CandidatePayload
            {
                SlotId = slotId,
                OfferKind = offerKind,
                IsStocked = stocked,
                Upgrades = upgrades,
                Effects = [effect],
                DeckEditTargets = offerKind == "card_removal"
                    ? DeckEditTargetReader.Read(inventory.Player, "remove") : null,
            },
        };
        return true;
    }

    private static bool TryReadEntryIdentity(
        MerchantEntry entry,
        out MerchantEntryIdentity identity)
    {
        try
        {
            var stocked = entry.IsStocked;
            var eligible = stocked && entry.EnoughGold;
            var cost = Math.Max(0, entry.Cost);
            switch (entry)
            {
                case MerchantCardEntry cardEntry
                    when cardEntry.CreationResult?.Card is { } card:
                    identity = new MerchantEntryIdentity(
                        "card",
                        StableIds.FromType(card.GetType(), "Model", "Card"),
                        card.CurrentUpgradeLevel,
                        cost,
                        stocked,
                        eligible
                    );
                    return true;
                case MerchantRelicEntry relicEntry
                    when relicEntry.Model is { } relic:
                    identity = new MerchantEntryIdentity(
                        "relic",
                        StableIds.FromType(relic.GetType(), "Model", "Relic"),
                        null,
                        cost,
                        stocked,
                        eligible
                    );
                    return true;
                case MerchantPotionEntry potionEntry
                    when potionEntry.Model is { } potion:
                    identity = new MerchantEntryIdentity(
                        "potion",
                        StableIds.FromType(potion.GetType(), "Model", "Potion"),
                        null,
                        cost,
                        stocked,
                        eligible
                    );
                    return true;
                case MerchantCardRemovalEntry:
                    identity = new MerchantEntryIdentity(
                        "card_removal",
                        null,
                        null,
                        cost,
                        stocked,
                        eligible
                    );
                    return true;
                default:
                    identity = default;
                    return false;
            }
        }
        catch
        {
            identity = default;
            return false;
        }
    }

    private readonly record struct MerchantEntryIdentity(
        string OfferKind,
        string? EntityId,
        int? Upgrades,
        int Cost,
        bool IsStocked,
        bool Eligible
    );

    private sealed record MerchantSlotBinding(
        MerchantEntry Entry,
        string CandidateId,
        MerchantEntryIdentity Identity
    );

    private sealed class MerchantSession(
        string decisionId,
        MerchantInventory inventory,
        IReadOnlyList<MerchantSlotBinding> bindings,
        Dictionary<MerchantEntry, MerchantSlotBinding> byEntry)
    {
        internal string DecisionId { get; } = decisionId;
        internal MerchantInventory Inventory { get; } = inventory;
        internal IReadOnlyList<MerchantEntry> OrderedEntries { get; } =
            bindings.Select(binding => binding.Entry).ToList();
        internal IReadOnlyList<MerchantEntryIdentity> OrderedIdentities { get; } =
            bindings.Select(binding => binding.Identity).ToList();
        internal Dictionary<MerchantEntry, MerchantSlotBinding> ByEntry { get; } = byEntry;
    }

    private static ChoiceEffect EntityEffect(
        string kind,
        string entityType,
        string entityId,
        string sourceCode)
        => new()
        {
            Kind = kind,
            EntityType = entityType,
            EntityId = entityId,
            TargetMode = "specific",
            Certainty = "exact",
            SourceCode = sourceCode,
        };

    private static string LocalizedLabel(
        string? label,
        string fallback)
        => string.IsNullOrWhiteSpace(label) ? fallback : label;
}

[HarmonyPatch(
    typeof(NMerchantInventory),
    nameof(NMerchantInventory.Open)
)]
internal static class MerchantOpenedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(NMerchantInventory __instance)
        => ObserverSafety.Run(
            "merchant.open",
            () => MerchantObserver.TryObserve(__instance)
        );
}

[HarmonyPatch(
    typeof(MerchantEntry),
    nameof(MerchantEntry.OnMerchantInventoryUpdated)
)]
internal static class MerchantUpdatedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(MerchantEntry __instance)
        => ObserverSafety.Run(
            "merchant.inventory_updated",
            () => MerchantObserver.OnInventoryUpdated(__instance)
        );
}

[HarmonyPatch(
    typeof(MerchantEntry),
    nameof(MerchantEntry.InvokePurchaseCompleted)
)]
internal static class MerchantPurchaseCompletedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(MerchantEntry entry)
        => ObserverSafety.Run(
            "merchant.purchase_completed",
            () => MerchantObserver.OnInventoryUpdated(entry)
        );
}

[HarmonyPatch(
    typeof(NMerchantInventory),
    nameof(NMerchantInventory.OnCardRemovalUsed)
)]
internal static class MerchantRemovalUpdatedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(NMerchantInventory __instance)
        => ObserverSafety.Run(
            "merchant.removal_updated",
            () => MerchantObserver.TryObserve(__instance)
        );
}

[HarmonyPatch(typeof(NMerchantInventory), "Close")]
internal static class MerchantClosingObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(NMerchantInventory __instance)
        => ObserverSafety.Run(
            "merchant.close",
            () => MerchantObserver.OnClosed(__instance)
        );
}

[HarmonyPatch(
    typeof(NMerchantInventory),
    nameof(NMerchantInventory._ExitTree)
)]
internal static class MerchantExitedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(NMerchantInventory __instance)
        => ObserverSafety.Run(
            "merchant.exit_tree",
            () => MerchantObserver.OnClosed(__instance)
        );
}
