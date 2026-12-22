using System.Text.Json;
using STS2Guide.ReadOnlyExporter;

internal static class MerchantEntryIdentityTests
{
    internal static void Run()
    {
        static MerchantEntryIdentity Card(
            string enchantment = "SHARP", int stacks = 3,
            string affliction = "ENTANGLED", int amount = 0)
            => new(new DecisionOption
            {
                Card = "BASH", Upgrades = 1,
                Enchantment = enchantment, EnchantmentAmount = stacks,
                Affliction = affliction, AfflictionAmount = amount,
            }, 50, true, true);

        var snapshot = Card();
        if (snapshot != Card() || snapshot == Card(enchantment: "OTHER")
            || snapshot == Card(stacks: 4) || snapshot == Card(affliction: "OTHER")
            || snapshot == Card(amount: 1))
            throw new Exception("Merchant identity must compare each modifier by value.");

        var effect = new ChoiceEffect
        {
            Kind = "add_card", TargetMode = "specific", EntityType = "cards",
            EntityId = snapshot.EntityId, Certainty = "exact", SourceCode = "test:merchant",
        };
        var payload = JsonSerializer.SerializeToElement(snapshot.ToPayload("merchant:card:0", effect, null));
        if (payload.GetProperty("upgrades").GetInt32() != 1
            || payload.GetProperty("enchantment").GetString() != "SHARP"
            || payload.GetProperty("enchantment_amount").GetInt32() != 3
            || payload.GetProperty("affliction").GetString() != "ENTANGLED"
            || payload.GetProperty("affliction_amount").GetInt32() != 0)
            throw new Exception("Merchant card modifiers lost during export.");

        foreach (var kind in new[] { "relic", "potion", "card_removal" })
        {
            var other = new MerchantEntryIdentity(kind, kind == "card_removal" ? null : "ITEM", 50, true, true);
            if (other.ToPayload("slot", effect, null) is not
                { Upgrades: null, Enchantment: null, EnchantmentAmount: null, Affliction: null, AfflictionAmount: null })
                throw new Exception($"Unexpected card fields on {kind}.");
        }
    }
}
