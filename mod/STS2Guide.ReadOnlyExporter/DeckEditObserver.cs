using System.Reflection;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Runs;

namespace STS2Guide.ReadOnlyExporter;

internal static class DeckEditObserver
{
    private static readonly object Gate = new();
    private static readonly FieldInfo? GridField =
        typeof(NCardGridSelectionScreen).GetField(
            "_grid",
            BindingFlags.NonPublic | BindingFlags.Instance
        );
    private static readonly FieldInfo? UpgradeSinglePreviewField =
        typeof(NDeckUpgradeSelectScreen).GetField(
            "_upgradeSinglePreviewContainer",
            BindingFlags.NonPublic | BindingFlags.Instance
        );
    private static readonly FieldInfo? UpgradeMultiPreviewField =
        typeof(NDeckUpgradeSelectScreen).GetField(
            "_upgradeMultiPreviewContainer",
            BindingFlags.NonPublic | BindingFlags.Instance
        );
    private static readonly FieldInfo? CardSelectPreviewField =
        typeof(NDeckCardSelectScreen).GetField(
            "_previewContainer",
            BindingFlags.NonPublic | BindingFlags.Instance
        );
    private static readonly FieldInfo? TransformPreviewField =
        typeof(NDeckTransformSelectScreen).GetField(
            "_previewContainer",
            BindingFlags.NonPublic | BindingFlags.Instance
        );
    private static readonly Dictionary<
        NCardGridSelectionScreen,
        DeckEditSession
    > Sessions = new(ReferenceEqualityComparer.Instance);

    internal static void TryObserve(
        NCardGridSelectionScreen owner,
        IReadOnlyList<CardModel> cards,
        CardSelectorPrefs preferences,
        string operation)
    {
        lock (Gate)
        {
            if (!ReleaseCapabilityGate.IsEnabled("deck_edit"))
            {
                GenericAdviceController.Hide(owner);
                return;
            }
            if (operation is not ("upgrade" or "remove" or "transform")
                || cards.Count == 0
                || preferences.MinSelect != 1
                || preferences.MaxSelect != 1)
            {
                // Combination scoring is not implemented.  Multi-card
                // operations must not masquerade as independent choices.
                return;
            }
            var parent = StateEventWriter.PeekDecisionParent(
                $"deck_edit:{operation}",
                "rest_site",
                "merchant",
                "event_choice",
                "neow_choice"
            ) ?? StateEventWriter.ResolveDeckEditParent(operation);
            if (parent is null)
            {
                Log.Info(
                    "[STS2-Guide] Deck edit ignored because no verified "
                    + "parent decision is active."
                );
                return;
            }
            var candidates = new List<DecisionCandidateEnvelope>();
            var byCard = new Dictionary<CardModel, DeckEditCardIdentity>(
                ReferenceEqualityComparer.Instance
            );
            for (var index = 0; index < cards.Count; index++)
            {
                var card = cards[index];
                var cardId = ReadCardId(card);
                var upgrades = Math.Clamp(card.CurrentUpgradeLevel, 0, 9);
                var candidateId =
                    $"{operation}:{index}:{cardId}:"
                    + upgrades;
                var eligible = IsCardEligible(card, operation);
                candidates.Add(new DecisionCandidateEnvelope
                {
                    CandidateId = candidateId,
                    Kind = "deck_edit",
                    EntityId = cardId,
                    Label = string.IsNullOrWhiteSpace(card.Title)
                        ? cardId
                        : card.Title,
                    Eligible = eligible,
                    UnavailableReason = eligible
                        ? null
                        : "unavailable",
                    Costs = [],
                    Payload = new CandidatePayload
                    {
                        Operation = operation,
                        Upgrades = upgrades,
                        TargetCandidateIds = [],
                    },
                });
                byCard[card] = new DeckEditCardIdentity(
                    candidateId,
                    cardId,
                    upgrades,
                    eligible
                );
            }
            if (!candidates.Any(candidate => candidate.Eligible))
            {
                Sessions.Remove(owner);
                return;
            }
            var pending = StateEventWriter.EmitGenericDecision(
                "deck_edit",
                candidates,
                new DecisionContext
                {
                    CanSkip = preferences.Cancelable,
                    CanReroll = false,
                    RewardSource = operation.ToUpperInvariant(),
                },
                owner,
                parent
            );
            if (pending is null)
            {
                Sessions.Remove(owner);
                return;
            }
            Sessions[owner] = new DeckEditSession(
                pending.DecisionId,
                operation,
                parent.SourceType,
                byCard
            );
            GenericAdviceController.Show(
                owner,
                pending,
                operation switch
                {
                    "upgrade" => "升级建议",
                    "remove" => "移除建议",
                    _ => "变化建议",
                }
            );
        }
    }

    internal static void ObserveSelectionTask(
        NCardGridSelectionScreen owner,
        Task<IEnumerable<CardModel>> selection)
    {
        lock (Gate)
        {
            if (Sessions.TryGetValue(owner, out var session))
            {
                session.SelectionTask = selection;
            }
        }
        _ = ObserveSelectionAsync(
            owner,
            selection
        );
    }

    private static async Task ObserveSelectionAsync(
        NCardGridSelectionScreen owner,
        Task<IEnumerable<CardModel>> selection)
    {
        try
        {
            var selected = (await selection).ToList();
            ScheduleSelectionCompletion(owner, selected);
        }
        catch (Exception exception)
        {
            Log.Error(
                "[STS2-Guide] Deck-edit selection observation failed: "
                + exception.Message
            );
            ScheduleSelectionCompletion(owner, null);
        }
    }

    private static void ScheduleSelectionCompletion(
        NCardGridSelectionScreen owner,
        IReadOnlyList<CardModel>? selected)
        => Callable.From(() => ObserverSafety.Run(
            "deck_edit.selection_completed",
            () => CompleteSelection(owner, selected)
        )).CallDeferred();

    private static void CompleteSelection(
        NCardGridSelectionScreen owner,
        IReadOnlyList<CardModel>? selected)
    {
        var shouldRestoreMerchant = false;
        lock (Gate)
        {
            if (!Sessions.TryGetValue(owner, out var session))
            {
                return;
            }
            shouldRestoreMerchant = CompleteSelectionLocked(
                owner,
                session,
                selected
            );
        }
        if (shouldRestoreMerchant)
        {
            MerchantObserver.TryRestoreIfOpen();
        }
    }

    private static bool CompleteSelectionLocked(
        NCardGridSelectionScreen owner,
        DeckEditSession session,
        IReadOnlyList<CardModel>? selected)
    {
        var wasCancelled = false;
        if (selected?.Count == 1
            && session.Candidates.TryGetValue(
                selected[0],
                out var identity
            ))
        {
            StateEventWriter.EmitGenericSelected(owner, identity.CandidateId);
        }
        else
        {
            StateEventWriter.EmitGenericOwnerClosed(owner);
            wasCancelled = true;
        }
        GenericAdviceController.Hide(owner);
        Sessions.Remove(owner);
        return wasCancelled
            && string.Equals(
                session.ParentSourceType,
                "merchant",
                StringComparison.Ordinal
            );
    }

    internal static void OnExited(NCardGridSelectionScreen owner)
    {
        lock (Gate)
        {
            // Hide the deck-edit drawer immediately, but defer closing and
            // removing the session so a deferred CompleteSelection can still
            // commit the player's actual choice when _ExitTree runs first.
            GenericAdviceController.Hide(owner);
            if (!Sessions.ContainsKey(owner))
            {
                return;
            }
        }
        ScheduleExitClose(owner);
    }

    private static void ScheduleExitClose(NCardGridSelectionScreen owner)
        => Callable.From(() => ObserverSafety.Run(
            "deck_edit.deferred_exit_close",
            () => CompleteExitClose(owner)
        )).CallDeferred();

    private static void CompleteExitClose(NCardGridSelectionScreen owner)
    {
        var shouldReschedule = false;
        var shouldRestoreMerchant = false;
        lock (Gate)
        {
            if (!Sessions.TryGetValue(owner, out var session))
            {
                return;
            }
            var task = session.SelectionTask;
            if (task is { IsCompletedSuccessfully: true })
            {
                IReadOnlyList<CardModel>? selected = null;
                try
                {
                    selected = task.Result is { } cards ? cards.ToList() : null;
                }
                catch
                {
                    selected = null;
                }
                shouldRestoreMerchant = CompleteSelectionLocked(
                    owner,
                    session,
                    selected
                );
            }
            else if (task is { IsCompleted: false }
                && session.ExitDeferralsRemaining > 0)
            {
                session.ExitDeferralsRemaining--;
                shouldReschedule = true;
            }
            else
            {
                shouldRestoreMerchant = CompleteSelectionLocked(
                    owner,
                    session,
                    null
                );
            }
        }
        if (shouldReschedule)
        {
            ScheduleExitClose(owner);
            return;
        }
        if (shouldRestoreMerchant)
        {
            MerchantObserver.TryRestoreIfOpen();
        }
    }

    internal static void ClearSessions()
    {
        lock (Gate)
        {
            Sessions.Clear();
        }
    }

    internal static (IReadOnlyList<InPlaceBadgeTarget> Targets, Control? ClipControl) ResolveBadges(
        NCardGridSelectionScreen owner,
        string decisionId,
        IReadOnlyDictionary<string, GenericCandidateAdvice> adviceById)
    {
        lock (Gate)
        {
            if (!InPlaceBadgeBinding.IsLive(owner)
                || !Sessions.TryGetValue(owner, out var session)
                || session.DecisionId != decisionId
                || IsPreviewVisible(owner))
            {
                return ([], null);
            }
            if (GridField?.GetValue(owner) is not NCardGrid grid
                || !InPlaceBadgeBinding.IsLive(grid)
                || !grid.IsVisibleInTree())
            {
                return ([], null);
            }
            if (!InPlaceBadgeBinding.TryResolveKeyed(
                grid.CurrentlyDisplayedCardHolders,
                holder => InPlaceBadgeBinding.IsLive(holder),
                holder => holder.IsVisibleInTree(),
                holder => holder.CardModel,
                allowNullKey: false,
                checkHiddenKeys: false,
                (holder, card) =>
                {
                    if (!session.Candidates.TryGetValue(card, out var expected)
                        || !CardMatchesSnapshot(card, session.Operation, expected))
                    {
                        return (KeyedAnchorCheck.FailClosed, default(InPlaceBadgeTarget));
                    }
                    if (!expected.Eligible)
                    {
                        return (KeyedAnchorCheck.Skip, default(InPlaceBadgeTarget));
                    }
                    if (!adviceById.TryGetValue(expected.CandidateId, out var advice)
                        || !advice.Eligible)
                    {
                        return (KeyedAnchorCheck.FailClosed, default(InPlaceBadgeTarget));
                    }
                    return (
                        KeyedAnchorCheck.Emit,
                        new InPlaceBadgeTarget(
                            holder,
                            holder.Hitbox,
                            advice.Score,
                            advice.Recommended
                        )
                    );
                },
                out var targets))
            {
                return ([], null);
            }
            return (targets, grid);
        }
    }

    private static string ReadCardId(CardModel card)
        => StableIds.FromType(card.GetType(), "Model", "Card");

    private static bool IsCardEligible(CardModel card, string operation)
        => operation switch
        {
            "upgrade" => card.IsUpgradable,
            "remove" => card.IsRemovable,
            "transform" => card.IsTransformable,
            _ => false,
        };

    private static bool CardMatchesSnapshot(
        CardModel card,
        string operation,
        DeckEditCardIdentity expected)
    {
        try
        {
            return ReadCardId(card) == expected.CardId
                && Math.Clamp(card.CurrentUpgradeLevel, 0, 9) == expected.Upgrades
                && IsCardEligible(card, operation) == expected.Eligible;
        }
        catch
        {
            return false;
        }
    }

    private static bool IsPreviewVisible(NCardGridSelectionScreen owner)
        => owner switch
        {
            NDeckUpgradeSelectScreen => IsControlVisible(UpgradeSinglePreviewField?.GetValue(owner))
                || IsControlVisible(UpgradeMultiPreviewField?.GetValue(owner)),
            NDeckCardSelectScreen => IsControlVisible(CardSelectPreviewField?.GetValue(owner)),
            NDeckTransformSelectScreen => IsControlVisible(TransformPreviewField?.GetValue(owner)),
            _ => false,
        };

    private static bool IsControlVisible(object? candidate)
        => candidate is Control control
            && GodotObject.IsInstanceValid(control)
            && control.IsVisibleInTree();

    internal static string? InferBaseOperation(
        NDeckCardSelectScreen owner,
        CardSelectorPrefs preferences)
    {
        if (owner.GetType() != typeof(NDeckCardSelectScreen))
        {
            return null;
        }
        var removePrompt = CardSelectorPrefs.RemoveSelectionPrompt;
        if (
            preferences.Prompt.LocTable == removePrompt.LocTable
            && preferences.Prompt.LocEntryKey
                == removePrompt.LocEntryKey
        )
        {
            return "remove";
        }
        return null;
    }

    private readonly record struct DeckEditCardIdentity(
        string CandidateId,
        string CardId,
        int Upgrades,
        bool Eligible
    );

    private sealed class DeckEditSession(
        string decisionId,
        string operation,
        string parentSourceType,
        Dictionary<CardModel, DeckEditCardIdentity> candidates)
    {
        internal string DecisionId { get; } = decisionId;
        internal string Operation { get; } = operation;
        internal string ParentSourceType { get; } = parentSourceType;
        internal Dictionary<CardModel, DeckEditCardIdentity> Candidates { get; } = candidates;
        internal Task<IEnumerable<CardModel>>? SelectionTask { get; set; }
        internal int ExitDeferralsRemaining { get; set; } = 2;
    }
}

[HarmonyPatch(
    typeof(NDeckUpgradeSelectScreen),
    nameof(NDeckUpgradeSelectScreen.ShowScreen)
)]
internal static class DeckUpgradeOpenedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(
        IReadOnlyList<CardModel> cards,
        CardSelectorPrefs prefs,
        NDeckUpgradeSelectScreen __result)
        => ObserverSafety.Run(
            "deck_edit.upgrade_open",
            () => DeckEditObserver.TryObserve(
                __result,
                cards,
                prefs,
                "upgrade"
            )
        );
}

[HarmonyPatch(
    typeof(NDeckTransformSelectScreen),
    nameof(NDeckTransformSelectScreen.ShowScreen)
)]
internal static class DeckTransformOpenedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(
        IReadOnlyList<CardModel> cards,
        CardSelectorPrefs prefs,
        NDeckTransformSelectScreen __result)
        => ObserverSafety.Run(
            "deck_edit.transform_open",
            () => DeckEditObserver.TryObserve(
                __result,
                cards,
                prefs,
                "transform"
            )
        );
}

[HarmonyPatch(
    typeof(NDeckCardSelectScreen),
    nameof(NDeckCardSelectScreen.Create)
)]
internal static class DeckRemoveOpenedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(
        IReadOnlyList<CardModel> cards,
        CardSelectorPrefs prefs,
        NDeckCardSelectScreen __result)
        => ObserverSafety.Run(
            "deck_edit.remove_open",
            () =>
            {
                var operation = DeckEditObserver.InferBaseOperation(
                    __result,
                    prefs
                );
                if (operation is not null)
                {
                    DeckEditObserver.TryObserve(
                        __result,
                        cards,
                        prefs,
                        operation
                    );
                }
            }
        );
}

[HarmonyPatch(
    typeof(NCardGridSelectionScreen),
    nameof(NCardGridSelectionScreen.CardsSelected)
)]
internal static class DeckEditSelectedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(
        NCardGridSelectionScreen __instance,
        Task<IEnumerable<CardModel>> __result)
        => ObserverSafety.Run(
            "deck_edit.cards_selected",
            () => DeckEditObserver.ObserveSelectionTask(
                __instance,
                __result
            )
        );
}

[HarmonyPatch(
    typeof(NCardGridSelectionScreen),
    nameof(NCardGridSelectionScreen._ExitTree)
)]
internal static class DeckEditExitedObservationPatch
{
    [HarmonyPostfix]
    private static void Postfix(
        NCardGridSelectionScreen __instance)
        => ObserverSafety.Run(
            "deck_edit.exit_tree",
            () => DeckEditObserver.OnExited(__instance)
        );
}
