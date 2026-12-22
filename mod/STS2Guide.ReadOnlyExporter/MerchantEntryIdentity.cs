namespace STS2Guide.ReadOnlyExporter;

// Compare the same immutable card facts we publish, even if the slot object is reused.
internal readonly record struct MerchantEntryIdentity(
    string OfferKind,
    string? EntityId,
    int Cost,
    bool IsStocked,
    bool Eligible
)
{
    internal int? Upgrades { get; }
    internal string? Enchantment { get; }
    internal int? EnchantmentAmount { get; }
    internal string? Affliction { get; }
    internal int? AfflictionAmount { get; }

    internal MerchantEntryIdentity(DecisionOption card, int cost, bool stocked, bool eligible)
        : this("card", card.Card, cost, stocked, eligible)
    {
        Upgrades = card.Upgrades;
        Enchantment = card.Enchantment;
        EnchantmentAmount = card.EnchantmentAmount;
        Affliction = card.Affliction;
        AfflictionAmount = card.AfflictionAmount;
    }

    internal CandidatePayload ToPayload(string slotId, ChoiceEffect effect, DeckEditTargetSet? targets)
        => new()
        {
            SlotId = slotId,
            OfferKind = OfferKind,
            IsStocked = IsStocked,
            Upgrades = Upgrades,
            Enchantment = Enchantment,
            EnchantmentAmount = EnchantmentAmount,
            Affliction = Affliction,
            AfflictionAmount = AfflictionAmount,
            Effects = [effect],
            DeckEditTargets = targets,
        };
}
