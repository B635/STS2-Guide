using System.Reflection;
using System.Text.Json;
using Godot;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;

namespace STS2Guide.ReadOnlyExporter;

/// <summary>
/// Card Reward adapter for the canonical recommendation envelope.
/// </summary>
internal static class CardRewardAdvicePanel
{
    private static readonly object Gate = new();
    private static readonly FieldInfo? CardRowField =
        typeof(NCardRewardSelectionScreen).GetField(
            "_cardRow",
            BindingFlags.NonPublic | BindingFlags.Instance
        );

    private static NCardRewardSelectionScreen? _screen;
    private static Godot.Timer? _timer;
    private static PendingDecisionView? _pending;
    private static List<string> _captions = [];
    private static List<NGridCardHolder> _cardHolders = [];
    private static IReadOnlyList<ContextDrawerRow>? _lastRows;
    private static ContextDrawerHandle _drawerHandle;
    private static long _lastWriteTicks;
    private static readonly BackendLiveness Backend = new();
    private static readonly InPlaceScoreBadges Badges = new();
    private static SpecialRewardExpectation? _specialExpectation;

    internal static void PrepareSpecialReward(
        string capability,
        string sourceType)
    {
        lock (Gate)
        {
            _specialExpectation = new SpecialRewardExpectation(
                capability,
                sourceType
            );
        }
    }

    internal static void ClearSpecialRewardExpectation()
    {
        lock (Gate)
        {
            _specialExpectation = null;
        }
    }

    internal static void Show(NCardRewardSelectionScreen screen)
        => ShowCore(screen, allowDeferredSpecialRetry: true);

    private static void ShowCore(
        NCardRewardSelectionScreen screen,
        bool allowDeferredSpecialRetry)
    {
        lock (Gate)
        {
            HideInternal();
            if (!GodotObject.IsInstanceValid(screen)
                || !ReleaseCapabilityGate.IsEnabled("card_reward"))
            {
                return;
            }
            var special = _specialExpectation;
            if (special is not null
                && (string.IsNullOrWhiteSpace(special.Capability)
                    || string.IsNullOrWhiteSpace(special.SourceType)
                    || !ReleaseCapabilityGate.IsEnabled(
                        special.Capability
                    )
                    || !StateEventWriter.HasPendingCardRewardParent(
                        special.SourceType
                    )))
            {
                if (allowDeferredSpecialRetry
                    && ReleaseCapabilityGate.IsEnabled(
                        special.Capability
                    ))
                {
                    Callable.From(() => ObserverSafety.Run(
                        "card_reward.deferred_panel",
                        () => ShowCore(
                            screen,
                            allowDeferredSpecialRetry: false
                        )
                    )).CallDeferred();
                }
                else
                {
                    _specialExpectation = null;
                }
                return;
            }
            _specialExpectation = null;
            try
            {
                _pending = StateEventWriter.GetPendingDecision();
                if (_pending is null || _pending.Options.Count == 0)
                {
                    Log.Info(
                        "[STS2-Guide] Advice panel skipped: no pending card options."
                    );
                    return;
                }
                if (!PendingMatchesScreen(screen, _pending, out var captions))
                {
                    Log.Info(
                        "[STS2-Guide] Advice panel skipped: pending decision "
                        + "does not match visible screen candidates."
                    );
                    _pending = null;
                    return;
                }
                if (!StateEventWriter.BindCardRewardScreen(
                    screen,
                    _pending.DecisionId
                ))
                {
                    Log.Info(
                        "[STS2-Guide] Advice panel skipped: pending "
                        + "decision changed before screen binding."
                    );
                    _pending = null;
                    return;
                }

                _pending = StateEventWriter.RefreshCardRewardScreen(
                    screen,
                    _pending.DecisionId
                );
                if (_pending is null)
                {
                    StateEventWriter.UnbindCardRewardScreen(screen);
                    Log.Info(
                        "[STS2-Guide] Advice panel skipped: fresh card "
                        + "snapshot could not be committed."
                    );
                    return;
                }

                _screen = screen;
                _cardHolders = CollectVerifiedCardHolders(
                    screen,
                    _pending.Options,
                    requireInTree: false
                );
                _lastRows = null;
                if (_pending.CanSkip)
                {
                    captions.Add("跳过");
                }
                _captions = captions;
                _drawerHandle = ContextDrawer.Show(
                    screen,
                    CardRowField?.GetValue(screen) as Control,
                    "选牌建议",
                    captions
                );
                if (!_drawerHandle.IsValid)
                {
                    HideInternal();
                    return;
                }
                _timer = new Godot.Timer
                {
                    WaitTime = 0.1,
                    OneShot = false,
                    Autostart = true,
                };
                _timer.Timeout += PollAdvice;
                screen.AddChild(_timer);
                _lastWriteTicks = 0;
                Invalidate();
            }
            catch (Exception exception)
            {
                Log.Error(
                    "[STS2-Guide] Advice panel show failed: "
                    + exception.Message
                );
                HideInternal();
            }
        }
    }

    internal static void Hide(NCardRewardSelectionScreen? owner = null)
    {
        lock (Gate)
        {
            if (owner is not null && !ReferenceEquals(owner, _screen))
            {
                return;
            }
            HideInternal();
            _specialExpectation = null;
        }
    }

    private static void HideInternal()
    {
        if (_timer is not null && GodotObject.IsInstanceValid(_timer))
        {
            _timer.Stop();
            _timer.Timeout -= PollAdvice;
            _timer.QueueFree();
        }
        ContextDrawer.Hide(_drawerHandle);
        Badges.Hide();
        _screen = null;
        _timer = null;
        _pending = null;
        _captions = [];
        _cardHolders = [];
        _lastRows = null;
        _drawerHandle = default;
        _lastWriteTicks = 0;
    }

    private sealed record SpecialRewardExpectation(
        string Capability,
        string SourceType
    );

    private static void PollAdvice()
    {
        lock (Gate)
        {
            if (_screen is null
                || _pending is null
                || !GodotObject.IsInstanceValid(_screen)
                || !_screen.IsInsideTree()
                || !ContextDrawer.IsVisible(_drawerHandle))
            {
                HideInternal();
                return;
            }
            ContextDrawer.Reposition(_drawerHandle);
            if (!LiveHoldersMatchPending())
            {
                _lastWriteTicks = 0;
                if (!TrySyncRerolledPending())
                {
                    Invalidate();
                    return;
                }
            }
            var backendStatus = Backend.Read(ProjectSettings.GlobalizePath(
                "user://STS2Guide/runtime-status.json"), StateEvent.ReleaseFingerprint);
            if (backendStatus != AdviceAvailability.Ready)
            {
                _lastWriteTicks = 0;
                Invalidate(backendStatus);
                return;
            }
            var advicePath = ProjectSettings.GlobalizePath(
                "user://STS2Guide/advice-event.json"
            );
            if (!File.Exists(advicePath))
            {
                _lastWriteTicks = 0;
                Invalidate();
                return;
            }
            long writeTicks;
            try
            {
                writeTicks = File.GetLastWriteTimeUtc(advicePath).Ticks;
            }
            catch
            {
                _lastWriteTicks = 0;
                Invalidate(AdviceAvailability.Unavailable);
                return;
            }
            if (writeTicks == _lastWriteTicks)
            {
                if (_lastRows is not null && !SyncBadges())
                {
                    _lastWriteTicks = 0;
                    if (!TrySyncRerolledPending())
                    {
                        Invalidate();
                    }
                }
                return;
            }
            try
            {
                string? confidence = null;
                var result = AdviceFileReader.Read(
                    advicePath,
                    root => ReadMatchingRows(root, _pending, out confidence)
                );
                var rows = result.Value;
                if (rows is null)
                {
                    _lastWriteTicks = 0; // transient read failures must retry even with unchanged mtime
                    Invalidate(result.Availability);
                    return;
                }
                _lastRows = rows;
                ContextDrawer.Render(
                    _drawerHandle,
                    rows,
                    result.Availability,
                    confidence: confidence
                );
                SyncBadges();
                _lastWriteTicks = writeTicks;
            }
            catch (Exception exception)
            {
                _lastWriteTicks = 0;
                Log.Error(
                    "[STS2-Guide] Advice panel read failed: "
                    + exception.Message
                );
                Invalidate(AdviceAvailability.Unavailable);
            }
        }
    }

    private static IReadOnlyList<ContextDrawerRow>? ReadMatchingRows(
        JsonElement root,
        PendingDecisionView pending,
        out string? confidence)
    {
        confidence = null;
        if (!AdviceCompatibilityReader.MatchesCurrentRuntime(root)
            || !GuidePreferencesMatch(root, pending.RouteMode)
            || !TryReadString(root, "run_id", out var runId)
            || !TryReadString(root, "event_id", out var eventId)
            || !TryReadString(root, "decision_id", out var rootDecisionId)
            || runId != pending.RunId
            || eventId != pending.EventId
            || rootDecisionId != pending.DecisionId
            || !root.TryGetProperty("sequence", out var sequenceElement)
            || !sequenceElement.TryGetInt64(out var sequence)
            || sequence != pending.Sequence
            || !TryReadString(root, "event_type", out var eventType)
            || eventType != "card_reward"
            || !TryReadString(root, "status", out var status)
            || status != "processed"
            || !root.TryGetProperty(
                "advice_disposition",
                out var disposition
            )
            || disposition.ValueKind != JsonValueKind.Object
            || !TryReadString(disposition, "action", out var action)
            || action != "publish"
            || !TryReadString(
                disposition,
                "run_id",
                out var dispositionRunId
            )
            || dispositionRunId != pending.RunId
            || !TryReadString(
                disposition,
                "decision_id",
                out var dispositionDecisionId
            )
            || dispositionDecisionId != pending.DecisionId
            || !root.TryGetProperty("recommendation", out var recommendation)
            || recommendation.ValueKind != JsonValueKind.Object
            || !AdviceContractReader.HasRecommendationMetadata(
                recommendation
            )
            || !recommendation.TryGetProperty(
                "contract_version",
                out var contractVersion
            )
            || !contractVersion.TryGetInt32(out var version)
            || (version != 1 && version != 2)
            || !TryReadString(
                recommendation,
                "decision_id",
                out var recommendationDecisionId
            )
            || recommendationDecisionId != pending.DecisionId
            || !TryReadString(
                recommendation,
                "decision_type",
                out var decisionType
            )
            || decisionType != "card_reward"
            || !recommendation.TryGetProperty(
                "world_sequence",
                out var worldSequenceElement
            )
            || !worldSequenceElement.TryGetInt64(out var worldSequence)
            || worldSequence != pending.Sequence
            || !recommendation.TryGetProperty("candidates", out var candidates)
            || candidates.ValueKind != JsonValueKind.Array)
        {
            return null;
        }

        var expected = pending.Options
            .Select(option => option.CandidateId)
            .ToList();
        if (pending.CanSkip)
        {
            expected.Add("skip");
        }
        if (candidates.GetArrayLength() != expected.Count)
        {
            return null;
        }
        if (!TryReadNullableString(
            recommendation,
            "recommended_candidate_id",
            out var recommendedId
        ) || !AdviceContractReader.StatusMatchesRecommendation(
            recommendation,
            recommendedId
        ) || (recommendedId is not null
            && !expected.Contains(recommendedId)))
        {
            return null;
        }
        var rows = new ContextDrawerRow[expected.Count];
        var matched = new bool[expected.Count];
        var recommendedMatched = recommendedId is null;
        foreach (var candidate in candidates.EnumerateArray())
        {
            if (!TryReadString(candidate, "candidate_id", out var candidateId)
                || !TryReadString(candidate, "label", out var label)
                || !candidate.TryGetProperty(
                    "display_index",
                    out var indexElement
                )
                || !indexElement.TryGetInt32(out var displayIndex)
                || displayIndex < 0
                || displayIndex >= expected.Count
                || expected[displayIndex] != candidateId
                || matched[displayIndex]
                || !AdviceContractReader.HasCandidateMetadata(candidate)
                || !candidate.TryGetProperty("eligible", out var eligibleElement)
                || eligibleElement.ValueKind != JsonValueKind.True)
            {
                return null;
            }
            double? score = null;
            if (!candidate.TryGetProperty("score", out var scoreElement))
            {
                return null;
            }
            if (scoreElement.ValueKind == JsonValueKind.Number)
            {
                if (!scoreElement.TryGetDouble(out var numericScore)
                    || !double.IsFinite(numericScore)
                    || numericScore < 0
                    || numericScore > 100)
                {
                    return null;
                }
                score = numericScore;
            }
            else if (scoreElement.ValueKind != JsonValueKind.Null)
            {
                return null;
            }
            var isRecommended = candidateId == recommendedId;
            if (isRecommended)
            {
                if (!score.HasValue)
                {
                    return null;
                }
                recommendedMatched = true;
            }
            rows[displayIndex] = new ContextDrawerRow(
                label,
                score,
                isRecommended,
                AdviceReasonReader.Read(candidate)
            );
            matched[displayIndex] = true;
        }
        if (!matched.All(value => value) || !recommendedMatched)
            return null;
        var skipIndex = pending.CanSkip ? expected.Count - 1 : -1;
        double? skipBaseline = skipIndex >= 0
            && expected[skipIndex] == "skip"
            && ScoreText.IsValid(rows[skipIndex].Score)
            ? rows[skipIndex].Score
            : null;
        if (skipIndex >= 0)
        {
            for (var index = 0; index < rows.Length; index++)
            {
                rows[index] = rows[index] with
                {
                    BaselineScore = skipBaseline,
                    IsBaseline = index == skipIndex,
                };
            }
        }
        confidence = AdviceContractReader.ReadConfidence(recommendation);
        return rows;
    }

    private static bool GuidePreferencesMatch(
        JsonElement root,
        string expectedMode)
        => root.TryGetProperty(
                "guide_preferences",
                out var preferences
            )
            && preferences.ValueKind == JsonValueKind.Object
            && preferences.EnumerateObject().Count() == 1
            && TryReadString(
                preferences,
                "route_mode",
                out var routeMode
            )
            && routeMode == expectedMode;

    private static void Invalidate(AdviceAvailability availability = AdviceAvailability.Waiting)
    {
        if (_pending is null || !_drawerHandle.IsValid)
        {
            return;
        }
        _lastRows = null;
        Badges.Clear();
        var rows = _captions
            .Select(caption => new ContextDrawerRow(
                caption,
                null,
                false
            ))
            .ToList();
        ContextDrawer.Render(_drawerHandle, rows, availability);
    }

    private static List<NGridCardHolder> CollectCardHolders(
        NCardRewardSelectionScreen screen,
        int expectedCount,
        bool requireInTree)
    {
        var holders = new List<NGridCardHolder>();
        if (!GodotObject.IsInstanceValid(screen)
            || (requireInTree && !screen.IsInsideTree()))
        {
            return holders;
        }
        if (CardRowField?.GetValue(screen) is not Control cardRow
            || !GodotObject.IsInstanceValid(cardRow)
            || (requireInTree && !cardRow.IsInsideTree()))
        {
            return holders;
        }
        foreach (var child in cardRow.GetChildren())
        {
            if (child is NGridCardHolder holder)
            {
                if (!GodotObject.IsInstanceValid(holder)
                    || (requireInTree && !holder.IsInsideTree())
                    || holder.CardModel is null)
                {
                    return [];
                }
                holders.Add(holder);
            }
        }
        return holders.Count == expectedCount ? holders : [];
    }

    private static List<NGridCardHolder> CollectVerifiedCardHolders(
        NCardRewardSelectionScreen screen,
        IReadOnlyList<PendingDecisionOptionView> options,
        bool requireInTree)
    {
        var holders = CollectCardHolders(screen, options.Count, requireInTree);
        if (holders.Count != options.Count)
        {
            return [];
        }
        for (var index = 0; index < holders.Count; index++)
        {
            if (!HolderShowsOption(holders[index], options[index], index))
            {
                return [];
            }
        }
        return holders;
    }

    private static bool LiveHoldersMatchPending()
    {
        if (_screen is null || _pending is null || !InPlaceBadgeBinding.IsLive(_screen))
        {
            return false;
        }
        var pending = _pending;
        var live = CollectCardHolders(_screen, pending.Options.Count, requireInTree: true);
        return InPlaceBadgeBinding.CanAttach(
            _cardHolders,
            live,
            pending.Options.Count,
            pending.Options.Count,
            InPlaceBadgeBinding.IsLive,
            (holder, index) => HolderShowsOption(holder, pending.Options[index], index));
    }

    private static bool TrySyncRerolledPending()
    {
        if (_screen is null || _pending is null || !GodotObject.IsInstanceValid(_screen))
        {
            return false;
        }
        var latest = StateEventWriter.GetPendingDecision();
        if (latest is null
            || latest.EventType != "card_reward"
            || latest.Options.Count == 0
            || latest.EventId == _pending.EventId
            || !PendingMatchesScreen(_screen, latest, out var captions)
            || !StateEventWriter.BindCardRewardScreen(_screen, latest.DecisionId))
        {
            return false;
        }
        _pending = latest;
        _cardHolders = CollectVerifiedCardHolders(
            _screen,
            _pending.Options,
            requireInTree: false
        );
        if (_pending.CanSkip)
        {
            captions.Add("跳过");
        }
        _captions = captions;
        Invalidate();
        return true;
    }

    private static bool SyncBadges()
    {
        if (_screen is null || _pending is null || _lastRows is null
            || !InPlaceBadgeBinding.IsLive(_screen))
        {
            Badges.Clear();
            return false;
        }
        // Re-verify the bound holders on every refresh: same-count candidate
        // replacement, reroll, reorder or a freed/detached holder must clear
        // all badges until the live holders match the advice again.
        var pending = _pending;
        var live = CollectCardHolders(_screen, pending.Options.Count, requireInTree: true);
        if (!InPlaceBadgeBinding.CanAttach(
            _cardHolders,
            live,
            pending.Options.Count,
            _lastRows.Count,
            InPlaceBadgeBinding.IsLive,
            (holder, index) => HolderShowsOption(holder, pending.Options[index], index)))
        {
            Badges.Clear();
            return false;
        }
        var targets = new List<InPlaceBadgeTarget>(_cardHolders.Count);
        for (var index = 0; index < _cardHolders.Count; index++)
        {
            var holder = _cardHolders[index];
            var row = _lastRows[index];
            targets.Add(new InPlaceBadgeTarget(
                holder,
                holder.Hitbox,
                row.Score,
                row.Recommended,
                row.BaselineScore
            ));
        }
        Badges.Sync(_screen, targets);
        return true;
    }

    private static bool HolderShowsOption(
        NGridCardHolder holder,
        PendingDecisionOptionView expected,
        int index)
    {
        try
        {
            return holder.CardModel is { } model
                && OptionMatches(RunStateReader.ReadDecisionOption(model), expected, index);
        }
        catch
        {
            return false;
        }
    }

    private static bool OptionMatches(
        DecisionOption actual,
        PendingDecisionOptionView expected,
        int index)
        => expected.CandidateId == $"{index}:{actual.Card}"
            && actual.Card == expected.CardId
            && actual.Upgrades == expected.Upgrades
            && actual.Enchantment == expected.Enchantment
            && actual.EnchantmentAmount == expected.EnchantmentAmount
            && actual.Affliction == expected.Affliction
            && actual.AfflictionAmount == expected.AfflictionAmount;

    private static bool TryReadString(
        JsonElement element,
        string property,
        out string value)
    {
        value = "";
        if (!element.TryGetProperty(property, out var child)
            || child.ValueKind != JsonValueKind.String)
        {
            return false;
        }
        value = child.GetString() ?? "";
        return value.Length > 0;
    }

    private static bool TryReadNullableString(
        JsonElement element,
        string property,
        out string? value)
    {
        value = null;
        if (!element.TryGetProperty(property, out var child))
        {
            return false;
        }
        if (child.ValueKind == JsonValueKind.Null)
        {
            return true;
        }
        if (child.ValueKind != JsonValueKind.String)
        {
            return false;
        }
        value = child.GetString();
        return !string.IsNullOrWhiteSpace(value);
    }

    private static bool PendingMatchesScreen(
        NCardRewardSelectionScreen screen,
        PendingDecisionView pending,
        out List<string> captions)
    {
        captions = [];
        var visible = new List<DecisionOption>();
        try
        {
            var cardRow = CardRowField?.GetValue(screen) as Control;
            if (cardRow is null || !GodotObject.IsInstanceValid(cardRow))
            {
                return false;
            }
            foreach (var child in cardRow.GetChildren())
            {
                if (child is NGridCardHolder holder)
                {
                    if (!GodotObject.IsInstanceValid(holder)
                        || holder.CardModel is not { } model)
                    {
                        return false;
                    }
                    visible.Add(RunStateReader.ReadDecisionOption(model));
                    // The visible game model owns the localized title even
                    // when the backend has never produced an advice file.
                    captions.Add(string.IsNullOrWhiteSpace(model.Title)
                        ? $"卡牌 {visible.Count}"
                        : model.Title);
                }
            }
            if (visible.Count != pending.Options.Count)
            {
                return false;
            }
            for (var index = 0; index < visible.Count; index++)
            {
                if (!OptionMatches(visible[index], pending.Options[index], index))
                {
                    return false;
                }
            }
            return true;
        }
        catch (Exception exception)
        {
            Log.Info(
                "[STS2-Guide] PendingMatchesScreen failed: "
                + exception.Message
            );
            return false;
        }
    }
}
