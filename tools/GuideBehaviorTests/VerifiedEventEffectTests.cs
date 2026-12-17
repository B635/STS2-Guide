using System.Reflection;
using System.Text.Json;
using STS2Guide.ReadOnlyExporter;

internal static class VerifiedEventEffectTests
{
    internal static void Run(Assembly game)
    {
        const string pearl = "NEOW.pages.INITIAL.options.GOLDEN_PEARL";
        const string abstain = "ABYSSAL_BATHS.pages.INITIAL.options.ABSTAIN";
        const string exit = "ABYSSAL_BATHS.pages.ALL.options.EXIT_BATHS";
        void Check(bool condition, string message)
        {
            if (!condition) throw new Exception("Verified event effects: " + message);
        }

        // Legacy single-effect projection checks
        var gold = VerifiedEventEffectReader.FromObservedFacts("NEOW", pearl, "GOLDEN_PEARL", 173m);
        Check(gold.Kind == "gold_delta" && gold.Amount == 173 && gold.Certainty == "exact",
            "use observed gold rather than a hard-coded catalog amount");
        var heal = VerifiedEventEffectReader.FromObservedFacts("ABYSSAL_BATHS", abstain, null, 12m);
        Check(heal.Kind == "hp_delta" && heal.Amount == 12, "use observed event healing");
        var leave = VerifiedEventEffectReader.FromObservedFacts("ABYSSAL_BATHS", exit, null, null);
        Check(leave.Kind == "no_op" && leave.Amount is null, "only verified exit is no-op");
        foreach (var effect in new[]
        {
            VerifiedEventEffectReader.FromObservedFacts("OTHER", pearl, "GOLDEN_PEARL", 150m),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", pearl, "NUTRITIOUS_OYSTER", 150m),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", pearl + ".EXTRA", "GOLDEN_PEARL", 150m),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", "NEOW.pages.UNKNOWN.options.GOLDEN_PEARL", "GOLDEN_PEARL", 150m),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", pearl, null, 150m),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", pearl, "GOLDEN_PEARL", null),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", pearl, "GOLDEN_PEARL", -1m),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", pearl, "GOLDEN_PEARL", 1.5m),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", pearl, "GOLDEN_PEARL", decimal.MaxValue),
            VerifiedEventEffectReader.FromObservedFacts("ABYSSAL_BATHS", abstain, "GOLDEN_PEARL", 10m),
            VerifiedEventEffectReader.FromObservedFacts("ABYSSAL_BATHS", "ABYSSAL_BATHS.pages.INITIAL.options.IMMERSE", null, 2m),
            VerifiedEventEffectReader.FromObservedFacts("ABYSSAL_BATHS", exit, null, 3m),
            VerifiedEventEffectReader.FromObservedFacts("NEOW", "NEOW.pages.INITIAL.options.NUTRITIOUS_OYSTER", "NUTRITIOUS_OYSTER", 11m),
        })
        {
            Check(effect.Certainty == "unknown" && effect.Amount is null
                && effect.ChildDecisionType is null, "unverified option/effect must remain unknown");
        }
        using var wire = JsonDocument.Parse(JsonSerializer.Serialize(gold));
        Check(wire.RootElement.GetProperty("amount").GetDouble() == 173
            && wire.RootElement.GetProperty("child_decision_type").ValueKind == JsonValueKind.Null,
            "effect wire shape must preserve actual amount and no invented child");

        // Ancient relic option: PreciseScissors -> choose exactly 1 card to remove,
        // with no deck_edit_targets (neow_blessing payload does not allow them).
        var scissors = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            VerifiedEventEffectReader.AncientRelicOptionEventId,
            "NEOW.pages.INITIAL.options.PRECISE_SCISSORS", "PRECISE_SCISSORS", Count: 1));
        Check(scissors.Costs.Count == 0 && scissors.DeckEditTargets is null
            && scissors.Effects.Count == 1 && scissors.Effects[0].Kind == "remove_card"
            && scissors.Effects[0].TargetMode == "choose" && scissors.Effects[0].Amount == 1
            && scissors.Effects[0].EntityType == "cards" && scissors.Effects[0].Certainty == "exact"
            && scissors.Effects[0].ChildDecisionType is null,
            "PreciseScissors ancient option must emit exact remove_card/choose/1");
        using (var scissorsWire = JsonDocument.Parse(JsonSerializer.Serialize(scissors.Effects[0])))
        {
            Check(scissorsWire.RootElement.GetProperty("kind").GetString() == "remove_card"
                && scissorsWire.RootElement.GetProperty("target_mode").GetString() == "choose"
                && scissorsWire.RootElement.GetProperty("amount").GetDouble() == 1
                && scissorsWire.RootElement.GetProperty("entity_type").GetString() == "cards"
                && scissorsWire.RootElement.GetProperty("certainty").GetString() == "exact"
                && scissorsWire.RootElement.GetProperty("child_decision_type").ValueKind == JsonValueKind.Null,
                "PreciseScissors wire effect must be exact remove_card/choose/1");
        }
        foreach (var other in new[]
        {
            new ObservedEventFacts(VerifiedEventEffectReader.AncientRelicOptionEventId, "K", "PRESERVED_FOG", Count: 3),
            new ObservedEventFacts(VerifiedEventEffectReader.AncientRelicOptionEventId, "K", null, Count: 1),
            new ObservedEventFacts(VerifiedEventEffectReader.AncientRelicOptionEventId, "K", "PRECISE_SCISSORS"),
            new ObservedEventFacts(VerifiedEventEffectReader.AncientRelicOptionEventId, "K", "PRECISE_SCISSORS", Count: 0),
            new ObservedEventFacts(VerifiedEventEffectReader.AncientRelicOptionEventId, "K", "PRECISE_SCISSORS", Count: 2),
            new ObservedEventFacts(VerifiedEventEffectReader.AncientRelicOptionEventId, "K", "PRECISE_SCISSORS", PrimaryAmount: 1m, Count: 1),
            new ObservedEventFacts(VerifiedEventEffectReader.AncientRelicOptionEventId, "K", "PRECISE_SCISSORS", Count: 1,
                DeckEditTargets: DeckEditTargetReader.Build([("STRIKE_IRONCLAD", 0, true)], "remove")),
            new ObservedEventFacts("NEOW", "NEOW.pages.INITIAL.options.PRECISE_SCISSORS", "PRECISE_SCISSORS", Count: 1),
        })
        {
            var bundle = VerifiedEventEffectReader.BundleFromObservedFacts(other);
            Check(bundle.Effects.Count == 1 && bundle.Effects[0].Certainty == "unknown"
                && bundle.DeckEditTargets is null,
                "unverified ancient relic option must remain unknown");
        }

        // Multi-effect & cost bundle projections (v0.114.0 batch coverage)
        var upgradeTargets = DeckEditTargetReader.Build([("STRIKE_IRONCLAD", 0, true)], "upgrade")!;
        var removeTargets = DeckEditTargetReader.Build([("STRIKE_IRONCLAD", 0, true)], "remove")!;

        // Composite cost + reward: DenseVegetation.TRUDGE_ON
        var trudge = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "DENSE_VEGETATION", "DENSE_VEGETATION.pages.INITIAL.options.TRUDGE_ON",
            PrimaryAmount: 8m, SecondaryAmount: 84m));
        Check(trudge.Costs.Count == 1 && trudge.Costs[0].Kind == "hp" && trudge.Costs[0].Amount == 8
            && trudge.Effects.Count == 1 && trudge.Effects[0].Kind == "gold_delta"
            && trudge.Effects[0].Amount == 84 && trudge.DeckEditTargets is null,
            "DenseVegetation.TRUDGE_ON must emit hp cost + observed gold");

        // Forced combat: DenseVegetation.REST.FIGHT
        var denseFight = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "DENSE_VEGETATION", "DENSE_VEGETATION.pages.REST.options.FIGHT"));
        Check(denseFight.Costs.Count == 0 && denseFight.Effects.Count == 1
            && denseFight.Effects[0].Kind == "start_combat" && denseFight.Effects[0].Certainty == "exact",
            "DenseVegetation.REST.FIGHT must emit exact start_combat");

        // Float truncation matching PlayerCmd.GainGold: JungleMazeAdventure
        var jungleSolo = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "JUNGLE_MAZE_ADVENTURE", "JUNGLE_MAZE_ADVENTURE.pages.INITIAL.options.SOLO_QUEST",
            PrimaryAmount: 18m, SecondaryAmount: 142.87m, TruncateSecondary: true));
        Check(jungleSolo.Costs.Count == 1 && jungleSolo.Costs[0].Kind == "hp" && jungleSolo.Costs[0].Amount == 18
            && jungleSolo.Effects.Count == 1 && jungleSolo.Effects[0].Kind == "gold_delta"
            && jungleSolo.Effects[0].Amount == 142,
            "JungleMazeAdventure.SOLO_QUEST must truncate fractional gold toward zero");

        // Choose upgrade / remove with DeckEditTargetSet + composite heal/cost/curse
        var doorsLight = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "DOORS_OF_LIGHT_AND_DARK", "DOORS_OF_LIGHT_AND_DARK.pages.INITIAL.options.LIGHT",
            DeckEditTargets: upgradeTargets));
        Check(doorsLight.Effects.Count == 1 && doorsLight.Effects[0].Kind == "upgrade_card"
            && doorsLight.Effects[0].TargetMode == "choose" && doorsLight.Effects[0].Amount == 1
            && ReferenceEquals(doorsLight.DeckEditTargets, upgradeTargets),
            "DoorsOfLightAndDark.LIGHT must emit choose upgrade + upgrade targets");

        var doorsDark = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "DOORS_OF_LIGHT_AND_DARK", "DOORS_OF_LIGHT_AND_DARK.pages.INITIAL.options.DARK",
            DeckEditTargets: removeTargets));
        Check(doorsDark.Effects.Count == 1 && doorsDark.Effects[0].Kind == "remove_card"
            && doorsDark.Effects[0].TargetMode == "choose" && doorsDark.Effects[0].Amount == 1
            && ReferenceEquals(doorsDark.DeckEditTargets, removeTargets),
            "DoorsOfLightAndDark.DARK must emit choose remove + remove targets");

        var sapphireEat = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "SAPPHIRE_SEED", "SAPPHIRE_SEED.pages.INITIAL.options.EAT",
            PrimaryAmount: 9m, DeckEditTargets: upgradeTargets, TruncatePrimary: true));
        Check(sapphireEat.Costs.Count == 0 && sapphireEat.Effects.Count == 2
            && sapphireEat.Effects[0].Kind == "hp_delta" && sapphireEat.Effects[0].Amount == 9
            && sapphireEat.Effects[1].Kind == "upgrade_card" && sapphireEat.Effects[1].TargetMode == "choose"
            && ReferenceEquals(sapphireEat.DeckEditTargets, upgradeTargets),
            "SapphireSeed.EAT must emit heal + choose upgrade + targets");

        var grafterReject = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "SPIRIT_GRAFTER", "SPIRIT_GRAFTER.pages.INITIAL.options.REJECTION",
            PrimaryAmount: 10m, DeckEditTargets: upgradeTargets));
        Check(grafterReject.Costs.Count == 1 && grafterReject.Costs[0].Kind == "hp" && grafterReject.Costs[0].Amount == 10
            && grafterReject.Effects.Count == 1 && grafterReject.Effects[0].Kind == "upgrade_card"
            && ReferenceEquals(grafterReject.DeckEditTargets, upgradeTargets),
            "SpiritGrafter.REJECTION must emit hp cost + choose upgrade + targets");

        var wellspringBathe = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "WELLSPRING", "WELLSPRING.pages.INITIAL.options.BATHE",
            Count: 1, DeckEditTargets: removeTargets));
        Check(wellspringBathe.Effects.Count == 2
            && wellspringBathe.Effects[0].Kind == "remove_card" && wellspringBathe.Effects[0].TargetMode == "choose"
            && wellspringBathe.Effects[1].Kind == "add_card" && wellspringBathe.Effects[1].EntityId == "GUILTY"
            && ReferenceEquals(wellspringBathe.DeckEditTargets, removeTargets),
            "Wellspring.BATHE must emit choose remove + GUILTY curse + remove targets");

        var zenRemove = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "ZEN_WEAVER", "ZEN_WEAVER.pages.INITIAL.options.EMOTIONAL_AWARENESS",
            PrimaryAmount: 125m, DeckEditTargets: removeTargets));
        Check(zenRemove.Costs.Count == 1 && zenRemove.Costs[0].Kind == "gold" && zenRemove.Costs[0].Amount == 125
            && zenRemove.Effects.Count == 1 && zenRemove.Effects[0].Kind == "remove_card"
            && ReferenceEquals(zenRemove.DeckEditTargets, removeTargets),
            "ZenWeaver.EMOTIONAL_AWARENESS must emit gold cost + choose remove + remove targets");

        // Multi-effect reward + curse / relic / potion / max HP
        var treasurySecond = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "SUNKEN_TREASURY", "SUNKEN_TREASURY.pages.INITIAL.options.SECOND_CHEST", PrimaryAmount: 333m));
        Check(treasurySecond.Effects.Count == 2
            && treasurySecond.Effects[0].Kind == "gold_delta" && treasurySecond.Effects[0].Amount == 333
            && treasurySecond.Effects[1].Kind == "add_card" && treasurySecond.Effects[1].EntityId == "GREED",
            "SunkenTreasury.SECOND_CHEST must emit gold + GREED curse");

        var thermaeDrink = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "THERMAE_NONUPEIPE", "THERMAE_NONUPEIPE.pages.INITIAL.options.DRINK_WATERS",
            RelicId: "BAG_OF_PREPARATION", PrimaryAmount: 31m, Count: 3));
        Check(thermaeDrink.Costs.Count == 1 && thermaeDrink.Costs[0].Kind == "hp" && thermaeDrink.Costs[0].Amount == 31
            && thermaeDrink.Effects.Count == 4
            && thermaeDrink.Effects.Take(3).All(ef => ef.Kind == "add_card" && ef.EntityId == "GUILTY")
            && thermaeDrink.Effects[3].Kind == "add_relic" && thermaeDrink.Effects[3].EntityId == "BAG_OF_PREPARATION",
            "ThermaeNonupeipe.DRINK_WATERS must emit hp cost + 3 GUILTY + DrinkRelic");

        var courierPotions = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "POTION_COURIER", "POTION_COURIER.pages.INITIAL.options.GRAB_POTIONS", Count: 3));
        Check(courierPotions.Effects.Count == 3
            && courierPotions.Effects.All(ef => ef.Kind == "add_potion" && ef.EntityId == "FOUL_POTION" && ef.Amount is null),
            "PotionCourier.GRAB_POTIONS must emit 3 FOUL_POTION effects");

        var museumBreakOut = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "MUSEUM_OF_TORTURE", "MUSEUM_OF_TORTURE.pages.DISPLAY.options.BREAK_OUT", PrimaryAmount: 10m));
        Check(museumBreakOut.Costs.Count == 0 && museumBreakOut.Effects.Count == 1
            && museumBreakOut.Effects[0].Kind == "max_hp_delta" && museumBreakOut.Effects[0].Amount == -10,
            "MuseumOfTorture.BREAK_OUT must emit negative max_hp_delta");

        var teaParty = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "ROUND_TEA_PARTY", "ROUND_TEA_PARTY.pages.INITIAL.options.ENJOY_TEA", PrimaryAmount: 45m));
        Check(teaParty.Effects.Count == 2
            && teaParty.Effects[0].Kind == "add_relic" && teaParty.Effects[0].EntityId == "ROYAL_POISON"
            && teaParty.Effects[1].Kind == "hp_delta" && teaParty.Effects[1].Amount == 45,
            "RoundTeaParty.ENJOY_TEA must emit ROYAL_POISON + full heal");

        var trialInnocent = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "TRIAL", "TRIAL.pages.NOBLE.options.INNOCENT"));
        Check(trialInnocent.Effects.Count == 2
            && trialInnocent.Effects[0].Kind == "add_card" && trialInnocent.Effects[0].EntityId == "REGRET"
            && trialInnocent.Effects[1].Kind == "gold_delta" && trialInnocent.Effects[1].Amount == 300,
            "Trial.NOBLE.INNOCENT must emit REGRET + 300 gold");

        var mushroomsFragrant = VerifiedEventEffectReader.BundleFromObservedFacts(new ObservedEventFacts(
            "HUNGRY_FOR_MUSHROOMS", "HUNGRY_FOR_MUSHROOMS.pages.INITIAL.options.FRAGRANT_MUSHROOM",
            RelicId: "FRAGRANT_MUSHROOM"));
        Check(mushroomsFragrant.Costs.Count == 0 && mushroomsFragrant.Effects.Count == 1
            && mushroomsFragrant.Effects[0].Kind == "add_relic"
            && mushroomsFragrant.Effects[0].EntityId == "FRAGRANT_MUSHROOM",
            "HungryForMushrooms.FRAGRANT_MUSHROOM must emit add_relic only (pickup loss lives in relic fact)");

        // Strict fail-closed degradation on unverified / random / quest / invalid inputs
        foreach (var bad in new[]
        {
            new ObservedEventFacts("BYRDONIS_NEST", "BYRDONIS_NEST.pages.INITIAL.options.TAKE"),
            new ObservedEventFacts("COLOSSAL_FLOWER", "COLOSSAL_FLOWER.pages.REACH_DEEPER_2.options.POLLINOUS_CORE"),
            new ObservedEventFacts("DENSE_VEGETATION", "DENSE_VEGETATION.pages.INITIAL.options.REST"),
            new ObservedEventFacts("WELCOME_TO_WONGOS", "WELCOME_TO_WONGOS.pages.INITIAL.options.LEAVE"),
            new ObservedEventFacts("ZEN_WEAVER", "ZEN_WEAVER.pages.INITIAL.options.ARACHNID_ACUPUNCTURE", PrimaryAmount: 250m),
            new ObservedEventFacts("DOORS_OF_LIGHT_AND_DARK", "DOORS_OF_LIGHT_AND_DARK.pages.INITIAL.options.LIGHT", DeckEditTargets: removeTargets),
            new ObservedEventFacts("DOORS_OF_LIGHT_AND_DARK", "DOORS_OF_LIGHT_AND_DARK.pages.INITIAL.options.DARK", DeckEditTargets: upgradeTargets),
            new ObservedEventFacts("HUNGRY_FOR_MUSHROOMS", "HUNGRY_FOR_MUSHROOMS.pages.INITIAL.options.BIG_MUSHROOM", RelicId: "FRAGRANT_MUSHROOM"),
            new ObservedEventFacts("MUSEUM_OF_TORTURE", "MUSEUM_OF_TORTURE.pages.DISPLAY.options.BREAK_OUT", PrimaryAmount: 0m),
            new ObservedEventFacts("POTION_COURIER", "POTION_COURIER.pages.INITIAL.options.GRAB_POTIONS", Count: 0),
            new ObservedEventFacts("POTION_COURIER", "POTION_COURIER.pages.INITIAL.options.GRAB_POTIONS", Count: 9),
            new ObservedEventFacts("THERMAE_NONUPEIPE", "THERMAE_NONUPEIPE.pages.INITIAL.options.DRINK_WATERS", RelicId: null, PrimaryAmount: 31m, Count: 3),
            new ObservedEventFacts("DENSE_VEGETATION", "DENSE_VEGETATION.pages.INITIAL.options.TRUDGE_ON", PrimaryAmount: -1m, SecondaryAmount: 80m),
            new ObservedEventFacts("DENSE_VEGETATION", "DENSE_VEGETATION.pages.INITIAL.options.TRUDGE_ON", PrimaryAmount: 8.5m, SecondaryAmount: 80m),
        })
        {
            var res = VerifiedEventEffectReader.BundleFromObservedFacts(bad);
            Check(res.Costs.Count == 0 && res.DeckEditTargets is null
                && res.Effects.Count == 1 && res.Effects[0].Certainty == "unknown",
                $"unverified/invalid bundle must fail closed: {bad.EventId} {bad.OptionKey}");
        }

        // Verify composite candidate wire serialization shape
        var envelope = new DecisionCandidateEnvelope
        {
            CandidateId = "event:test:grafter",
            Kind = "event_option",
            EntityId = null,
            Label = "拒绝",
            Eligible = true,
            UnavailableReason = null,
            Costs = [.. grafterReject.Costs],
            Payload = new CandidatePayload
            {
                EventId = "SPIRIT_GRAFTER",
                PageId = "INITIAL",
                OptionId = "SPIRIT_GRAFTER.pages.INITIAL.options.REJECTION",
                Effects = [.. grafterReject.Effects],
                DeckEditTargets = grafterReject.DeckEditTargets,
            },
        };
        using var envWire = JsonDocument.Parse(JsonSerializer.Serialize(envelope));
        Check(envWire.RootElement.GetProperty("costs")[0].GetProperty("kind").GetString() == "hp"
            && envWire.RootElement.GetProperty("costs")[0].GetProperty("amount").GetInt32() == 10
            && envWire.RootElement.GetProperty("payload").GetProperty("deck_edit_targets").GetProperty("operation").GetString() == "upgrade",
            "composite event candidate wire JSON must serialize costs, effects, and deck_edit_targets");

        // Real assembly API verification against sts2.dll
        Type Type(string name) => game.GetType("MegaCrit.Sts2.Core." + name, true)!;
        void Getter(string type, string property, Type expected)
        {
            var info = Type(type).GetProperty(property, BindingFlags.Public | BindingFlags.Instance);
            Check(info?.GetMethod?.IsPublic == true && info.PropertyType == expected,
                "current game getter changed: " + type + "." + property);
        }
        Getter("Events.EventOption", "Relic", Type("Models.RelicModel"));
        Getter("Events.EventOption", "IsLocked", typeof(bool));
        Getter("Models.EventModel", "DynamicVars", Type("Localization.DynamicVars.DynamicVarSet"));
        Getter("Models.EventModel", "Owner", Type("Entities.Players.Player"));
        Getter("Entities.Players.Player", "Gold", typeof(int));
        Getter("Entities.Players.Player", "Creature", Type("Entities.Creatures.Creature"));
        Getter("Entities.Creatures.Creature", "CurrentHp", typeof(int));
        Getter("Entities.Creatures.Creature", "MaxHp", typeof(int));
        Getter("Models.RelicModel", "DynamicVars", Type("Localization.DynamicVars.DynamicVarSet"));
        Getter("Localization.DynamicVars.DynamicVarSet", "Gold", Type("Localization.DynamicVars.GoldVar"));
        Getter("Localization.DynamicVars.DynamicVarSet", "Heal", Type("Localization.DynamicVars.HealVar"));
        Getter("Localization.DynamicVars.DynamicVarSet", "HpLoss", Type("Localization.DynamicVars.HpLossVar"));
        Getter("Localization.DynamicVars.DynamicVarSet", "MaxHp", Type("Localization.DynamicVars.MaxHpVar"));
        Getter("Localization.DynamicVars.DynamicVarSet", "Damage", Type("Localization.DynamicVars.DamageVar"));
        var cardsVarProp = Type("Localization.DynamicVars.DynamicVarSet")
            .GetProperty("Cards", BindingFlags.Public | BindingFlags.Instance);
        Check(cardsVarProp?.GetMethod?.IsPublic == true
            && Type("Localization.DynamicVars.DynamicVar").IsAssignableFrom(cardsVarProp.PropertyType),
            "current game getter changed: Localization.DynamicVars.DynamicVarSet.Cards");
        Getter("Localization.DynamicVars.DynamicVar", "BaseValue", typeof(decimal));
        Getter("Localization.DynamicVars.DynamicVar", "IntValue", typeof(int));
        Getter("Models.Events.ThermaeNonupeipe", "DrinkRelic", Type("Models.RelicModel"));

        Check(Type("Models.Relics.GoldenPearl").GetMethod("AfterObtained")?.ReturnType == typeof(Task),
            "verified GoldenPearl pickup method changed");
        Check(Type("Models.RelicModel").IsAssignableFrom(Type("Models.Relics.PreciseScissors"))
            && Type("Models.Relics.PreciseScissors").GetMethod("AfterObtained")?.ReturnType == typeof(Task),
            "verified PreciseScissors pickup method changed");
        Check(Type("Models.Relics.BigMushroom").GetMethod("AfterObtained")?.ReturnType == typeof(Task),
            "verified BigMushroom pickup method changed");
        Check(Type("Models.Relics.FragrantMushroom").GetMethod("AfterObtained")?.ReturnType == typeof(Task),
            "verified FragrantMushroom pickup method changed");

        foreach (var eventClass in new[]
        {
            "AbyssalBaths", "AromaOfChaos", "Bugslayer", "ByrdonisNest", "ColossalFlower",
            "DenseVegetation", "DoorsOfLightAndDark", "DrowningBeacon", "EndlessConveyor",
            "GraveOfTheForgotten", "HungryForMushrooms", "JungleMazeAdventure", "LostWisp",
            "MorphicGrove", "MuseumOfTorture", "PotionCourier", "RoomFullOfCheese",
            "RoundTeaParty", "SapphireSeed", "SelfHelpBook", "ShrineOfTheWarlord",
            "SpiralingWhirlpool", "SpiritGrafter", "SunkenStatue", "SunkenTreasury",
            "TabletOfTruth", "TeaMaster", "TheLanternKey", "ThermaeNonupeipe",
            "ThisOrThat", "Trial", "UnrestSite", "WaterfallOfObviousSecrets",
            "WaterloggedScriptorium", "Wellspring", "ZenWeaver",
        })
        {
            var eventType = Type("Models.Events." + eventClass);
            Check(Type("Models.EventModel").IsAssignableFrom(eventType)
                && !Type("Models.AncientEventModel").IsAssignableFrom(eventType),
                "verified non-ancient event class changed: " + eventClass);
        }
    }
}
