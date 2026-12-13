namespace STS2Guide.ReadOnlyExporter;

internal static class RestSiteEffects
{
    internal static List<ChoiceEffect> Copies(IEnumerable<Type> cards)
    {
        var effects = new List<ChoiceEffect>();
        foreach (var type in cards)
        {
            // Never truncate a snapshot at the v9 limit.
            if (effects.Count == 50 || type.Namespace != "MegaCrit.Sts2.Core.Models.Cards")
                return Unknown();
            var id = StableIds.FromType(type);
            if (string.IsNullOrWhiteSpace(id) || id.Length > 200)
                return Unknown();
            effects.Add(new ChoiceEffect
            {
                Kind = "add_card", EntityType = "cards", EntityId = id,
                TargetMode = "specific", Certainty = "exact",
                SourceCode = "game_api:rest_clone_option",
            });
        }
        return effects.Count > 0 ? effects : Unknown();
    }

    internal static List<ChoiceEffect> Restore(IEnumerable<(int Max, int Current)> pets)
    {
        var missing = pets.Sum(pet => Math.Max(0L, (long)pet.Max - pet.Current));
        if (missing <= 0 || missing > int.MaxValue)
            return Unknown();
        return [new ChoiceEffect
        {
            Kind = "hp_delta", Amount = (int)missing,
            TargetMode = "none", Certainty = "exact",
            SourceCode = "game_api:rest_wuppy_restore",
        }];
    }

    private static List<ChoiceEffect> Unknown() => [new ChoiceEffect
    {
        Kind = "followup_choice", TargetMode = "none", Certainty = "unknown",
        SourceCode = "game_api:rest_action_unmodeled",
    }];
}
