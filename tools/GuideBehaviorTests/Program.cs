using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using STS2Guide.ReadOnlyExporter;

// Pure managed validation against the local assembly. No Godot host or game is started.
var directory = Path.GetFullPath(args[0]);
AdviceAvailabilityTests.Run();
AdviceReasonTests.Run();
BackendLivenessTests.Run();
ChildExpectationValidatorTests.Run();
GenericAdviceRowsTests.Run();
InPlaceBadgeLayoutTests.Run();
MerchantEntryIdentityTests.Run();
ScoreTextTests.Run();
AssemblyLoadContext.Default.Resolving += (context, name) =>
{
    var path = Path.Combine(directory, name.Name + ".dll");
    return File.Exists(path) ? context.LoadFromAssemblyPath(path) : null;
};
var game = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.Combine(directory, "sts2.dll"));
var cloneType = game.GetType("MegaCrit.Sts2.Core.Models.Cards.ExpectAFight", true)!;
var copies = RestSiteEffects.Copies([cloneType, cloneType]);
if (copies.Count != 2 || copies.Any(e => e is not { Kind: "add_card", EntityType: "cards",
    EntityId: "EXPECT_A_FIGHT", TargetMode: "specific", Certainty: "exact", SourceCode: "game_api:rest_clone_option" })
    || RestSiteEffects.Copies([cloneType, typeof(object)]).Single().Certainty != "unknown"
    || RestSiteEffects.Copies(Enumerable.Repeat(cloneType, 51)).Single().Certainty != "unknown"
    || RestSiteEffects.Copies([]).Single().Certainty != "unknown")
    throw new Exception("Clone snapshot invalid");
if (RestSiteEffects.Restore([(60, 20), (60, 65), (60, 55)]).Single() is not
    { Kind: "hp_delta", Amount: 45, TargetMode: "none", Certainty: "exact", SourceCode: "game_api:rest_wuppy_restore" }
    || RestSiteEffects.Restore([]).Single().Certainty != "unknown"
    || RestSiteEffects.Restore([(60, 60)]).Single().Certainty != "unknown")
    throw new Exception("Restore snapshot invalid");
DeckEditTargetTests.Run(game);
VerifiedEventEffectTests.Run(game);
var cases = new Dictionary<string, string>
{
    ["Potions.SpeedPotion"] = "SPEED_POTION",
    ["Potions.FairyInABottle"] = "FAIRY_IN_A_BOTTLE",
    ["Cards.ExpectAFight"] = "EXPECT_A_FIGHT",
    ["Cards.IAmInvincible"] = "I_AM_INVINCIBLE",
};
foreach (var (name, expected) in cases)
{
    var type = game.GetType("MegaCrit.Sts2.Core.Models." + name, true)!;
    var actual = StableIds.FromType(type, "Potion", "Card", "Model");
    if (actual != expected)
        throw new Exception($"Production identity {name}: expected {expected}, got {actual}");
}
var model = game.GetType("MegaCrit.Sts2.Core.Models.AbstractModel", true)!;
var entries = game.GetTypes()
    .Where(type => !type.IsAbstract && !type.IsNested && model.IsAssignableFrom(type))
    .Where(type => new[] { "Cards", "Potions", "Relics", "Characters" }
        .Any(kind => type.Namespace == "MegaCrit.Sts2.Core.Models." + kind))
    .Select(type => new
    {
        kind = type.Namespace!.Split('.').Last().ToLowerInvariant(),
        type = type.Name,
        id = StableIds.FromType(type, "Potion", "Card", "Relic", "Character", "Model"),
    }).ToArray();
Console.WriteLine(JsonSerializer.Serialize(entries));
