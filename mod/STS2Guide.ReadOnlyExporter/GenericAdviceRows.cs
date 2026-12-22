namespace STS2Guide.ReadOnlyExporter;

internal sealed record PendingDecisionCandidateView(
    string CandidateId,
    string Label,
    int DisplayIndex,
    bool Eligible,
    string? EntityId = null,
    int? Upgrades = null,
    string? UnavailableReason = null,
    string? WireLabel = null,
    string? CandidateKind = null,
    string? OfferKind = null,
    int? GoldCost = null
);

internal readonly record struct GenericCandidateAdvice(
    string CandidateId,
    double? Score,
    bool Recommended,
    bool Eligible
);

internal readonly record struct DrawerRowPlan(
    IReadOnlyList<ContextDrawerRow> AllRows,
    IReadOnlyList<ContextDrawerRow>? CollapsedRows
)
{
    internal IReadOnlyList<ContextDrawerRow> DefaultRows => CollapsedRows ?? AllRows;
    internal int HiddenCount => CollapsedRows is null ? 0 : Math.Max(0, AllRows.Count - CollapsedRows.Count);
}

internal static class GenericAdviceRows
{
    internal const int CompactLimit = 5;
    internal const int CollapseThreshold = 6;

    // The controller supplies the complete, display-index-ordered rows after matching.
    internal static IReadOnlyList<ContextDrawerRow> Map(
        string eventType,
        IReadOnlyList<PendingDecisionCandidateView> candidates,
        IReadOnlyList<ContextDrawerRow> rows)
        => BuildPlan(eventType, candidates, rows).AllRows;

    internal static DrawerRowPlan BuildPlan(
        string eventType,
        IReadOnlyList<PendingDecisionCandidateView> candidates,
        IReadOnlyList<ContextDrawerRow> rows)
    {
        if (eventType == "deck_edit")
            return BuildDeckEditPlan(candidates, rows);
        if (eventType == "merchant")
            return BuildMerchantPlan(candidates, rows);
        return new DrawerRowPlan(rows, null);
    }

    internal static string FormatMerchantCaption(PendingDecisionCandidateView candidate)
    {
        var baseName = string.IsNullOrWhiteSpace(candidate.WireLabel)
            ? candidate.Label
            : candidate.WireLabel;
        if (IsLeaveCandidate(candidate))
            return baseName;

        var prefix = candidate.OfferKind switch
        {
            "card" => "[牌] ",
            "relic" => "[遗] ",
            "potion" => "[药] ",
            "card_removal" => "[删] ",
            _ => "",
        };
        var price = candidate.GoldCost is > 0 ? $" · {candidate.GoldCost.Value}g" : "";
        var unavailable = candidate.Eligible
            ? ""
            : candidate.UnavailableReason switch
            {
                "sold_out" => "（已售）",
                "insufficient_gold" => "（金币不足）",
                _ => "（不可用）",
            };
        return $"{prefix}{baseName}{price}{unavailable}";
    }

    private static DrawerRowPlan BuildDeckEditPlan(
        IReadOnlyList<PendingDecisionCandidateView> candidates,
        IReadOnlyList<ContextDrawerRow> rows)
    {
        var folded = candidates.Zip(rows)
            .GroupBy(pair => (
                Instance: pair.First.EntityId is not null && pair.First.Upgrades.HasValue
                    ? null : pair.First.CandidateId,
                pair.First.EntityId,
                pair.First.Upgrades,
                pair.First.Eligible,
                pair.First.UnavailableReason,
                pair.Second.Caption,
                pair.Second.Score,
                Reasons: string.Join("\0", pair.Second.Reasons ?? [])
            ))
            .Select(group =>
            {
                var row = group.First().Second;
                var count = group.Count();
                return count == 1 ? row : row with
                {
                    Caption = $"{row.Caption} ×{count}",
                    Recommended = group.Any(pair => pair.Second.Recommended),
                };
            })
            .OrderByDescending(row => row.Score)
            .ToList();

        var collapsed = folded.Count > CollapseThreshold
            ? folded.Take(CompactLimit).ToList()
            : null;
        return new DrawerRowPlan(folded, collapsed);
    }

    private static DrawerRowPlan BuildMerchantPlan(
        IReadOnlyList<PendingDecisionCandidateView> candidates,
        IReadOnlyList<ContextDrawerRow> rows)
    {
        var entries = candidates.Zip(rows)
            .Select(pair => (
                Candidate: pair.First,
                IsLeave: IsLeaveCandidate(pair.First),
                Row: pair.Second with { Caption = FormatMerchantCaption(pair.First) }
            ))
            .ToList();

        var ordered = entries
            .OrderBy(item => MerchantBucket(item.Candidate, item.Row.Score))
            .ThenByDescending(item => item.Candidate.Eligible ? item.Row.Score : null)
            .ToList();

        var allRows = ordered.Select(item => item.Row).ToList();
        var eligibleEntries = ordered.Where(item => item.Candidate.Eligible).ToList();
        var hasIneligible = eligibleEntries.Count < ordered.Count;

        if (allRows.Count <= CollapseThreshold && !hasIneligible)
            return new DrawerRowPlan(allRows, null);

        List<ContextDrawerRow> collapsed;
        if (eligibleEntries.Count <= CompactLimit)
        {
            collapsed = eligibleEntries.Select(item => item.Row).ToList();
        }
        else
        {
            var chosen = eligibleEntries.Take(CompactLimit).ToList();
            var leaveIndex = eligibleEntries.FindIndex(item => item.IsLeave);
            if (leaveIndex >= CompactLimit)
                chosen[CompactLimit - 1] = eligibleEntries[leaveIndex];

            var recommendedIndex = eligibleEntries.FindIndex(item => item.Row.Recommended);
            if (recommendedIndex >= CompactLimit
                && !chosen.Any(item => item.Row.Recommended))
            {
                var replaceAt = chosen.FindLastIndex(item => !item.IsLeave);
                if (replaceAt >= 0)
                    chosen[replaceAt] = eligibleEntries[recommendedIndex];
            }
            collapsed = chosen.Select(item => item.Row).ToList();
        }

        return collapsed.Count < allRows.Count
            ? new DrawerRowPlan(allRows, collapsed)
            : new DrawerRowPlan(allRows, null);
    }

    internal static bool IsLeaveCandidate(PendingDecisionCandidateView candidate)
        => candidate.CandidateKind == "leave" || candidate.CandidateId == "leave";

    private static int MerchantBucket(PendingDecisionCandidateView candidate, double? score)
    {
        if (candidate.Eligible)
            return ScoreText.IsValid(score) ? 0 : 1;
        return candidate.UnavailableReason switch
        {
            "insufficient_gold" => 2,
            "sold_out" => 3,
            _ => 4,
        };
    }
}
