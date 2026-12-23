using System.Text.Json;

namespace STS2Guide.ReadOnlyExporter;

/// <summary>
/// Explicit key-set validator for active-run.json child_expectation objects.
/// Allows the exact 7 core keys plus optional deck_edit_targets (8 keys).
/// </summary>
internal static class ChildExpectationValidator
{
    private static readonly HashSet<string> RequiredKeys = new(StringComparer.Ordinal)
    {
        "parent_decision_id",
        "parent_candidate_id",
        "source_type",
        "source_id",
        "parent_close_sequence",
        "child_decision_type",
        "operation",
    };

    private const string OptionalDeckEditTargetsKey = "deck_edit_targets";

    internal static bool HasValidKeySet(JsonElement expectation)
    {
        if (expectation.ValueKind != JsonValueKind.Object)
        {
            return false;
        }
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var hasDeckEditTargets = false;
        JsonElement deckEditTargets = default;
        foreach (var property in expectation.EnumerateObject())
        {
            if (!seen.Add(property.Name))
            {
                return false;
            }
            if (RequiredKeys.Contains(property.Name))
            {
                continue;
            }
            if (property.Name == OptionalDeckEditTargetsKey)
            {
                hasDeckEditTargets = true;
                deckEditTargets = property.Value;
                continue;
            }
            return false;
        }
        if (!RequiredKeys.IsSubsetOf(seen))
        {
            return false;
        }
        if (hasDeckEditTargets)
        {
            if (deckEditTargets.ValueKind != JsonValueKind.Object)
            {
                return false;
            }
            if (!expectation.TryGetProperty("child_decision_type", out var childType)
                || childType.ValueKind != JsonValueKind.String
                || childType.GetString() != "deck_edit")
            {
                return false;
            }
        }
        return true;
    }
}
