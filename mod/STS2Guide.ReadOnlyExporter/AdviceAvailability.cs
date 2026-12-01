using System.Text.Json;

namespace STS2Guide.ReadOnlyExporter;

internal enum AdviceAvailability { Ready, Waiting, Partial, DataMissing, Unavailable }

/// <summary>Presentation only; callers must validate identity and the full advice first.</summary>
internal static class AdviceAvailabilityText
{
    internal static string Message(AdviceAvailability state) => state switch
    {
        AdviceAvailability.Ready => "",
        AdviceAvailability.Waiting => "等待当前建议",
        AdviceAvailability.Partial => "部分候选暂缺估值",
        AdviceAvailability.DataMissing => "评分所需数据不足",
        _ => "建议暂不可用",
    };

    internal static AdviceAvailability FromValidatedRecommendation(JsonElement recommendation)
    {
        var candidates = recommendation.GetProperty("candidates").EnumerateArray()
            .Where(candidate => !candidate.TryGetProperty("eligible", out var eligible)
                || eligible.ValueKind != JsonValueKind.False).ToArray();
        var scored = candidates.Count(candidate => candidate.GetProperty("score").ValueKind == JsonValueKind.Number);
        if (scored > 0)
            return scored == candidates.Length ? AdviceAvailability.Ready : AdviceAvailability.Partial;
        var hasGap = HasBlockingDataGap(recommendation) || candidates.Any(HasBlockingDataGap);
        return hasGap ? AdviceAvailability.DataMissing : AdviceAvailability.Unavailable;
    }

    private static bool HasBlockingDataGap(JsonElement value) =>
        value.TryGetProperty("data_gaps", out var gaps)
        && gaps.ValueKind == JsonValueKind.Array
        && gaps.EnumerateArray().Any(gap => gap.GetString() is string code
            && (code is "hp_missing" or "max_hp_missing" or "map_context_missing"
                or "map_nodes_missing" or "origin_missing" or "route_candidates_missing"
                or "boss_nodes_missing"
                || code.StartsWith("risk_profile_missing:", StringComparison.Ordinal)
                || code.StartsWith("unknown_card:", StringComparison.Ordinal)
                || code.StartsWith("deck_edit:", StringComparison.Ordinal)));
}
