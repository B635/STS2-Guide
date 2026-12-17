using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using EventModels = MegaCrit.Sts2.Core.Models.Events;
using RelicModels = MegaCrit.Sts2.Core.Models.Relics;

namespace STS2Guide.ReadOnlyExporter;

internal sealed record VerifiedEventBundle(
    IReadOnlyList<DecisionCost> Costs,
    IReadOnlyList<ChoiceEffect> Effects,
    DeckEditTargetSet? DeckEditTargets
);

internal sealed record ObservedEventFacts(
    string EventId,
    string OptionKey,
    string? RelicId = null,
    decimal? PrimaryAmount = null,
    decimal? SecondaryAmount = null,
    int? Count = null,
    DeckEditTargetSet? DeckEditTargets = null,
    bool TruncatePrimary = false,
    bool TruncateSecondary = false
);

/// <summary>
/// Narrow, version-verified observations (sts2.dll v0.114.0), never an
/// interpreter for event text. Only complete option effects verified directly
/// against the current game IL are emitted; random, enchantment, transform,
/// multi-stage, quest, and unverified options fail closed to Unknown().
/// </summary>
internal static class VerifiedEventEffectReader
{
    private const int MaxRepeatedEffects = 8;

    private const string NeowPearlKey = "NEOW.pages.INITIAL.options.GOLDEN_PEARL";
    // Pseudo event id for an option of any AncientEventModel whose
    // EventOption.Relic is exactly the given relic type; the effect is the
    // relic's own AfterObtained, not something read from the option text.
    internal const string AncientRelicOptionEventId = "ANCIENT_RELIC_OPTION";
    private const string AbyssalAbstainKey = "ABYSSAL_BATHS.pages.INITIAL.options.ABSTAIN";
    private const string AbyssalExitKey = "ABYSSAL_BATHS.pages.ALL.options.EXIT_BATHS";
    private const string AromaMaintainControlKey = "AROMA_OF_CHAOS.pages.INITIAL.options.MAINTAIN_CONTROL";
    private const string BugslayerExterminationKey = "BUGSLAYER.pages.INITIAL.options.EXTERMINATION";
    private const string BugslayerSquashKey = "BUGSLAYER.pages.INITIAL.options.SQUASH";
    private const string ByrdonisEatKey = "BYRDONIS_NEST.pages.INITIAL.options.EAT";
    private const string ColossalPrize1Key = "COLOSSAL_FLOWER.pages.INITIAL.options.EXTRACT_CURRENT_PRIZE_1";
    private const string ColossalPrize2Key = "COLOSSAL_FLOWER.pages.REACH_DEEPER_1.options.EXTRACT_CURRENT_PRIZE_2";
    private const string ColossalPrize3Key = "COLOSSAL_FLOWER.pages.REACH_DEEPER_2.options.EXTRACT_INSTEAD";
    private const string DenseTrudgeOnKey = "DENSE_VEGETATION.pages.INITIAL.options.TRUDGE_ON";
    private const string DenseRestFightKey = "DENSE_VEGETATION.pages.REST.options.FIGHT";
    private const string DoorsLightKey = "DOORS_OF_LIGHT_AND_DARK.pages.INITIAL.options.LIGHT";
    private const string DoorsDarkKey = "DOORS_OF_LIGHT_AND_DARK.pages.INITIAL.options.DARK";
    private const string DrowningBottleKey = "DROWNING_BEACON.pages.INITIAL.options.BOTTLE";
    private const string DrowningClimbKey = "DROWNING_BEACON.pages.INITIAL.options.CLIMB";
    private const string ConveyorLeaveKey = "ENDLESS_CONVEYOR.pages.GRAB_SOMETHING_OFF_THE_BELT.options.LEAVE";
    private const string GraveAcceptKey = "GRAVE_OF_THE_FORGOTTEN.pages.INITIAL.options.ACCEPT";
    private const string MushroomsBigKey = "HUNGRY_FOR_MUSHROOMS.pages.INITIAL.options.BIG_MUSHROOM";
    private const string MushroomsFragrantKey = "HUNGRY_FOR_MUSHROOMS.pages.INITIAL.options.FRAGRANT_MUSHROOM";
    private const string JungleSoloKey = "JUNGLE_MAZE_ADVENTURE.pages.INITIAL.options.SOLO_QUEST";
    private const string JungleJoinKey = "JUNGLE_MAZE_ADVENTURE.pages.INITIAL.options.JOIN_FORCES";
    private const string LostWispClaimKey = "LOST_WISP.pages.INITIAL.options.CLAIM";
    private const string LostWispSearchKey = "LOST_WISP.pages.INITIAL.options.SEARCH";
    private const string MorphicLonerKey = "MORPHIC_GROVE.pages.INITIAL.options.LONER";
    private const string MuseumBreakOutKey = "MUSEUM_OF_TORTURE.pages.DISPLAY.options.BREAK_OUT";
    private const string PotionCourierGrabKey = "POTION_COURIER.pages.INITIAL.options.GRAB_POTIONS";
    private const string CheeseSearchKey = "ROOM_FULL_OF_CHEESE.pages.INITIAL.options.SEARCH";
    private const string TeaPartyEnjoyKey = "ROUND_TEA_PARTY.pages.INITIAL.options.ENJOY_TEA";
    private const string SapphireEatKey = "SAPPHIRE_SEED.pages.INITIAL.options.EAT";
    private const string SelfHelpNoOptionsKey = "SELF_HELP_BOOK.pages.INITIAL.options.NO_OPTIONS";
    private const string WarlordWeaponKey = "SHRINE_OF_THE_WARLORD.pages.INITIAL.options.TAKE_WEAPON";
    private const string WarlordShieldKey = "SHRINE_OF_THE_WARLORD.pages.INITIAL.options.TAKE_SHIELD";
    private const string WarlordWingsKey = "SHRINE_OF_THE_WARLORD.pages.INITIAL.options.TAKE_WINGS";
    private const string WhirlpoolDrinkKey = "SPIRALING_WHIRLPOOL.pages.INITIAL.options.DRINK";
    private const string GrafterLetItInKey = "SPIRIT_GRAFTER.pages.INITIAL.options.LET_IT_IN";
    private const string GrafterRejectionKey = "SPIRIT_GRAFTER.pages.INITIAL.options.REJECTION";
    private const string StatueGrabSwordKey = "SUNKEN_STATUE.pages.INITIAL.options.GRAB_SWORD";
    private const string StatueDiveKey = "SUNKEN_STATUE.pages.INITIAL.options.DIVE_INTO_WATER";
    private const string TreasuryFirstChestKey = "SUNKEN_TREASURY.pages.INITIAL.options.FIRST_CHEST";
    private const string TreasurySecondChestKey = "SUNKEN_TREASURY.pages.INITIAL.options.SECOND_CHEST";
    private const string TabletSmashKey = "TABLET_OF_TRUTH.pages.INITIAL.options.SMASH";
    private const string TabletGiveUpKey = "TABLET_OF_TRUTH.pages.DECIPHER.options.GIVE_UP";
    private const string TeaMasterBoneKey = "TEA_MASTER.pages.INITIAL.options.BONE_TEA";
    private const string TeaMasterEmberKey = "TEA_MASTER.pages.INITIAL.options.EMBER_TEA";
    private const string TeaMasterDiscourtesyKey = "TEA_MASTER.pages.INITIAL.options.TEA_OF_DISCOURTESY";
    private const string LanternReturnKey = "THE_LANTERN_KEY.pages.INITIAL.options.RETURN_THE_KEY";
    private const string ThermaeBathsKey = "THERMAE_NONUPEIPE.pages.INITIAL.options.THERMAL_BATHS";
    private const string ThermaeOasisKey = "THERMAE_NONUPEIPE.pages.INITIAL.options.PRIVATE_OASIS";
    private const string ThermaeDrinkKey = "THERMAE_NONUPEIPE.pages.INITIAL.options.DRINK_WATERS";
    private const string ThisOrThatPlainKey = "THIS_OR_THAT.pages.INITIAL.options.PLAIN";
    private const string TrialNobleGuiltyKey = "TRIAL.pages.NOBLE.options.GUILTY";
    private const string TrialNobleInnocentKey = "TRIAL.pages.NOBLE.options.INNOCENT";
    private const string UnrestRestKey = "UNREST_SITE.pages.INITIAL.options.REST";
    private const string WaterfallBeNiceKey = "WATERFALL_OF_OBVIOUS_SECRETS.pages.ENTER.options.BE_NICE";
    private const string ScriptoriumBloodyInkKey = "WATERLOGGED_SCRIPTORIUM.pages.INITIAL.options.BLOODY_INK";
    private const string WellspringBatheKey = "WELLSPRING.pages.INITIAL.options.BATHE";
    private const string ZenBreathingKey = "ZEN_WEAVER.pages.INITIAL.options.BREATHING_TECHNIQUES";
    private const string ZenEmotionalKey = "ZEN_WEAVER.pages.INITIAL.options.EMOTIONAL_AWARENESS";

    internal static ChoiceEffect Read(EventModel model, EventOption option)
    {
        var bundle = ReadBundle(model, option);
        if (bundle.Costs.Count == 0
            && bundle.DeckEditTargets is null
            && bundle.Effects.Count == 1)
        {
            return bundle.Effects[0];
        }
        return Unknown();
    }

    internal static VerifiedEventBundle ReadBundle(EventModel model, EventOption option)
    {
        try
        {
            if (option.IsLocked)
            {
                return UnknownBundle();
            }

            var modelType = model.GetType();
            var key = option.TextKey;
            var owner = model.Owner;

            // Exact types prevent another event or third-party subclass from
            // inheriting a forecast for a different callback/side effect.
            if (modelType == typeof(EventModels.Neow)
                && key == NeowPearlKey
                && option.Relic?.GetType() == typeof(RelicModels.GoldenPearl))
            {
                return BundleFromObservedFacts(new ObservedEventFacts(
                    "NEOW", key, "GOLDEN_PEARL", option.Relic.DynamicVars.Gold.BaseValue));
            }

            // Ancient options are AncientEventModel.RelicOption -> RelicCmd.Obtain.
            // PreciseScissors.AfterObtained (facts.json relics:PRECISE_SCISSORS,
            // fingerprint-locked): CardSelectCmd.FromDeckForRemoval(Owner,
            // CardSelectorPrefs(RemoveSelectionPrompt, DynamicVars.Cards.IntValue))
            // -> RemoveFromDeck. Exact relic type and observed count == 1 only.
            if (model is AncientEventModel
                && option.Relic?.GetType() == typeof(RelicModels.PreciseScissors))
            {
                return BundleFromObservedFacts(new ObservedEventFacts(
                    AncientRelicOptionEventId, key, "PRECISE_SCISSORS",
                    Count: option.Relic.DynamicVars.Cards.IntValue));
            }

            if (modelType == typeof(EventModels.AbyssalBaths) && option.Relic is null)
            {
                if (key == AbyssalAbstainKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "ABYSSAL_BATHS", key, PrimaryAmount: model.DynamicVars.Heal.IntValue));
                }
                if (key == AbyssalExitKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("ABYSSAL_BATHS", key));
                }
            }

            if (modelType == typeof(EventModels.AromaOfChaos) && option.Relic is null)
            {
                if (key == AromaMaintainControlKey && owner is not null)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "AROMA_OF_CHAOS", key,
                        DeckEditTargets: DeckEditTargetReader.Read(owner, "upgrade")));
                }
            }

            if (modelType == typeof(EventModels.Bugslayer) && option.Relic is null)
            {
                if (key is BugslayerExterminationKey or BugslayerSquashKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("BUGSLAYER", key));
                }
            }

            if (modelType == typeof(EventModels.ByrdonisNest) && option.Relic is null)
            {
                if (key == ByrdonisEatKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "BYRDONIS_NEST", key, PrimaryAmount: model.DynamicVars.MaxHp.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.ColossalFlower) && option.Relic is null)
            {
                if (key == ColossalPrize1Key && TryReadVar(model, "Prize1", out var prize1))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "COLOSSAL_FLOWER", key, PrimaryAmount: prize1.BaseValue));
                }
                if (key == ColossalPrize2Key && TryReadVar(model, "Prize2", out var prize2))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "COLOSSAL_FLOWER", key, PrimaryAmount: prize2.BaseValue));
                }
                if (key == ColossalPrize3Key && TryReadVar(model, "Prize3", out var prize3))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "COLOSSAL_FLOWER", key, PrimaryAmount: prize3.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.DenseVegetation) && option.Relic is null)
            {
                if (key == DenseTrudgeOnKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "DENSE_VEGETATION", key,
                        PrimaryAmount: model.DynamicVars.HpLoss.BaseValue,
                        SecondaryAmount: model.DynamicVars.Gold.BaseValue));
                }
                if (key == DenseRestFightKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("DENSE_VEGETATION", key));
                }
            }

            if (modelType == typeof(EventModels.DoorsOfLightAndDark) && option.Relic is null && owner is not null)
            {
                if (key == DoorsLightKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "DOORS_OF_LIGHT_AND_DARK", key,
                        DeckEditTargets: DeckEditTargetReader.Read(owner, "upgrade")));
                }
                if (key == DoorsDarkKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "DOORS_OF_LIGHT_AND_DARK", key,
                        DeckEditTargets: DeckEditTargetReader.Read(owner, "remove")));
                }
            }

            if (modelType == typeof(EventModels.DrowningBeacon) && option.Relic is null)
            {
                if (key == DrowningBottleKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("DROWNING_BEACON", key));
                }
                if (key == DrowningClimbKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "DROWNING_BEACON", key, PrimaryAmount: model.DynamicVars.HpLoss.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.EndlessConveyor) && option.Relic is null)
            {
                if (key == ConveyorLeaveKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("ENDLESS_CONVEYOR", key));
                }
            }

            if (modelType == typeof(EventModels.GraveOfTheForgotten) && option.Relic is null)
            {
                if (key == GraveAcceptKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("GRAVE_OF_THE_FORGOTTEN", key));
                }
            }

            if (modelType == typeof(EventModels.HungryForMushrooms))
            {
                if (key == MushroomsBigKey && option.Relic?.GetType() == typeof(RelicModels.BigMushroom))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "HUNGRY_FOR_MUSHROOMS", key, "BIG_MUSHROOM"));
                }
                if (key == MushroomsFragrantKey && option.Relic?.GetType() == typeof(RelicModels.FragrantMushroom))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "HUNGRY_FOR_MUSHROOMS", key, "FRAGRANT_MUSHROOM"));
                }
            }

            if (modelType == typeof(EventModels.JungleMazeAdventure) && option.Relic is null)
            {
                if (key == JungleSoloKey
                    && TryReadVar(model, "SoloHp", out var soloHp)
                    && TryReadVar(model, "SoloGold", out var soloGold))
                {
                    // CalculateVars adds Rng.NextFloat(-15, 15) to SoloGold.BaseValue;
                    // PlayerCmd.GainGold truncates via Decimal.op_Explicit (int).
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "JUNGLE_MAZE_ADVENTURE", key,
                        PrimaryAmount: soloHp.BaseValue,
                        SecondaryAmount: soloGold.BaseValue,
                        TruncateSecondary: true));
                }
                if (key == JungleJoinKey && TryReadVar(model, "JoinForcesGold", out var joinGold))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "JUNGLE_MAZE_ADVENTURE", key,
                        PrimaryAmount: joinGold.BaseValue,
                        TruncatePrimary: true));
                }
            }

            if (modelType == typeof(EventModels.LostWisp) && option.Relic is null)
            {
                if (key == LostWispClaimKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("LOST_WISP", key));
                }
                if (key == LostWispSearchKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "LOST_WISP", key, PrimaryAmount: model.DynamicVars.Gold.IntValue));
                }
            }

            if (modelType == typeof(EventModels.MorphicGrove) && option.Relic is null)
            {
                if (key == MorphicLonerKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "MORPHIC_GROVE", key, PrimaryAmount: model.DynamicVars.MaxHp.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.MuseumOfTorture) && option.Relic is null)
            {
                if (key == MuseumBreakOutKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "MUSEUM_OF_TORTURE", key, PrimaryAmount: model.DynamicVars.MaxHp.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.PotionCourier) && option.Relic is null)
            {
                if (key == PotionCourierGrabKey && TryReadVar(model, "FoulPotions", out var foulPotions))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "POTION_COURIER", key, Count: foulPotions.IntValue));
                }
            }

            if (modelType == typeof(EventModels.RoomFullOfCheese) && option.Relic is null)
            {
                if (key == CheeseSearchKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "ROOM_FULL_OF_CHEESE", key, PrimaryAmount: model.DynamicVars.Damage.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.RoundTeaParty) && option.Relic is null && owner?.Creature is not null)
            {
                if (key == TeaPartyEnjoyKey)
                {
                    var missingHp = Math.Max(0, owner.Creature.MaxHp - owner.Creature.CurrentHp);
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "ROUND_TEA_PARTY", key, PrimaryAmount: missingHp));
                }
            }

            if (modelType == typeof(EventModels.SapphireSeed) && option.Relic is null && owner is not null)
            {
                if (key == SapphireEatKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "SAPPHIRE_SEED", key,
                        PrimaryAmount: model.DynamicVars.Heal.BaseValue,
                        DeckEditTargets: DeckEditTargetReader.Read(owner, "upgrade"),
                        TruncatePrimary: true));
                }
            }

            if (modelType == typeof(EventModels.SelfHelpBook) && option.Relic is null)
            {
                if (key == SelfHelpNoOptionsKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("SELF_HELP_BOOK", key));
                }
            }

            if (modelType == typeof(EventModels.ShrineOfTheWarlord) && option.Relic is null)
            {
                if (key is WarlordWeaponKey or WarlordShieldKey or WarlordWingsKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("SHRINE_OF_THE_WARLORD", key));
                }
            }

            if (modelType == typeof(EventModels.SpiralingWhirlpool) && option.Relic is null)
            {
                if (key == WhirlpoolDrinkKey)
                {
                    // CalculateVars sets Heal.BaseValue = MaxHp * 0.33m; Drink uses Heal.IntValue.
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "SPIRALING_WHIRLPOOL", key,
                        PrimaryAmount: model.DynamicVars.Heal.BaseValue,
                        TruncatePrimary: true));
                }
            }

            if (modelType == typeof(EventModels.SpiritGrafter) && option.Relic is null)
            {
                if (key == GrafterLetItInKey && TryReadVar(model, "LetItInHealAmount", out var letItInHeal))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "SPIRIT_GRAFTER", key, PrimaryAmount: letItInHeal.BaseValue));
                }
                if (key == GrafterRejectionKey && owner is not null
                    && TryReadVar(model, "RejectionHpLoss", out var rejectionLoss))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "SPIRIT_GRAFTER", key,
                        PrimaryAmount: rejectionLoss.BaseValue,
                        DeckEditTargets: DeckEditTargetReader.Read(owner, "upgrade")));
                }
            }

            if (modelType == typeof(EventModels.SunkenStatue) && option.Relic is null)
            {
                if (key == StatueGrabSwordKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("SUNKEN_STATUE", key));
                }
                if (key == StatueDiveKey && TryReadVar(model, "HpLoss", out var hpLoss))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "SUNKEN_STATUE", key,
                        PrimaryAmount: hpLoss.BaseValue,
                        SecondaryAmount: model.DynamicVars.Gold.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.SunkenTreasury) && option.Relic is null)
            {
                if (key == TreasuryFirstChestKey && TryReadVar(model, "SmallChestGold", out var smallGold))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "SUNKEN_TREASURY", key, PrimaryAmount: smallGold.BaseValue));
                }
                if (key == TreasurySecondChestKey && TryReadVar(model, "LargeChestGold", out var largeGold))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "SUNKEN_TREASURY", key, PrimaryAmount: largeGold.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.TabletOfTruth) && option.Relic is null)
            {
                if (key == TabletSmashKey && TryReadVar(model, "SmashHPGain", out var smashHeal))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "TABLET_OF_TRUTH", key, PrimaryAmount: smashHeal.BaseValue));
                }
                if (key == TabletGiveUpKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("TABLET_OF_TRUTH", key));
                }
            }

            if (modelType == typeof(EventModels.TeaMaster) && option.Relic is null)
            {
                if (key == TeaMasterBoneKey && TryReadVar(model, "BoneTeaCost", out var boneCost))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "TEA_MASTER", key, PrimaryAmount: boneCost.BaseValue));
                }
                if (key == TeaMasterEmberKey && TryReadVar(model, "EmberTeaCost", out var emberCost))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "TEA_MASTER", key, PrimaryAmount: emberCost.BaseValue));
                }
                if (key == TeaMasterDiscourtesyKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("TEA_MASTER", key));
                }
            }

            if (modelType == typeof(EventModels.TheLanternKey) && option.Relic is null)
            {
                if (key == LanternReturnKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "THE_LANTERN_KEY", key, PrimaryAmount: model.DynamicVars.Gold.BaseValue));
                }
            }

            if (model is EventModels.ThermaeNonupeipe thermae
                && modelType == typeof(EventModels.ThermaeNonupeipe)
                && option.Relic is null)
            {
                if (key == ThermaeBathsKey && TryReadVar(model, "ThermalBathsCost", out var bathsCost))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "THERMAE_NONUPEIPE", key, PrimaryAmount: bathsCost.BaseValue));
                }
                if (key == ThermaeOasisKey && owner is not null)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "THERMAE_NONUPEIPE", key, PrimaryAmount: owner.Gold));
                }
                if (key == ThermaeDrinkKey
                    && thermae.DrinkRelic is not null
                    && TryReadVar(model, "DrinkHpLoss", out var drinkHp)
                    && TryReadVar(model, "DrinkGuiltyCount", out var guiltyCount))
                {
                    var drinkRelicId = StableIds.FromType(
                        thermae.DrinkRelic.GetType(), "Relic", "Model");
                    if (TryReadExactInt(guiltyCount.BaseValue, false, out var guiltyInt))
                    {
                        return BundleFromObservedFacts(new ObservedEventFacts(
                            "THERMAE_NONUPEIPE", key,
                            RelicId: drinkRelicId,
                            PrimaryAmount: drinkHp.BaseValue,
                            Count: guiltyInt));
                    }
                }
            }

            if (modelType == typeof(EventModels.ThisOrThat) && option.Relic is null)
            {
                if (key == ThisOrThatPlainKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "THIS_OR_THAT", key,
                        PrimaryAmount: model.DynamicVars.HpLoss.IntValue,
                        SecondaryAmount: model.DynamicVars.Gold.IntValue));
                }
            }

            if (modelType == typeof(EventModels.Trial) && option.Relic is null)
            {
                if (key is TrialNobleGuiltyKey or TrialNobleInnocentKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("TRIAL", key));
                }
            }

            if (modelType == typeof(EventModels.UnrestSite) && option.Relic is null)
            {
                if (key == UnrestRestKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "UNREST_SITE", key, PrimaryAmount: model.DynamicVars.Heal.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.WaterfallOfObviousSecrets) && option.Relic is null)
            {
                if (key == WaterfallBeNiceKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts("WATERFALL_OF_OBVIOUS_SECRETS", key));
                }
            }

            if (modelType == typeof(EventModels.WaterloggedScriptorium) && option.Relic is null)
            {
                if (key == ScriptoriumBloodyInkKey)
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "WATERLOGGED_SCRIPTORIUM", key, PrimaryAmount: model.DynamicVars.MaxHp.BaseValue));
                }
            }

            if (modelType == typeof(EventModels.Wellspring) && option.Relic is null && owner is not null)
            {
                if (key == WellspringBatheKey && TryReadVar(model, "BatheCurses", out var batheCurses))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "WELLSPRING", key,
                        Count: batheCurses.IntValue,
                        DeckEditTargets: DeckEditTargetReader.Read(owner, "remove")));
                }
            }

            if (modelType == typeof(EventModels.ZenWeaver) && option.Relic is null)
            {
                if (key == ZenBreathingKey
                    && TryReadVar(model, "BreathingTechniquesCost", out var breathCost))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "ZEN_WEAVER", key, PrimaryAmount: breathCost.IntValue));
                }
                if (key == ZenEmotionalKey && owner is not null
                    && TryReadVar(model, "EmotionalAwarenessCost", out var emotionalCost))
                {
                    return BundleFromObservedFacts(new ObservedEventFacts(
                        "ZEN_WEAVER", key,
                        PrimaryAmount: emotionalCost.IntValue,
                        DeckEditTargets: DeckEditTargetReader.Read(owner, "remove")));
                }
            }
        }
        catch
        {
            // A missing getter/value must not produce a partially known effect.
            return UnknownBundle("game_api:event_effect_read_failed");
        }
        return UnknownBundle();
    }

    // Legacy single-effect projection preserved for existing tests.
    internal static ChoiceEffect FromObservedFacts(
        string eventId, string optionKey, string? relicId, decimal? amount)
    {
        if (eventId == "ABYSSAL_BATHS" && optionKey == AbyssalExitKey
            && relicId is null && amount is null)
        {
            return Exact("no_op", null, "game_api:abyssal_baths_exit");
        }
        if (amount is null || amount < 0 || amount > int.MaxValue
            || amount != decimal.Truncate(amount.Value))
        {
            return Unknown();
        }
        if (eventId == "NEOW" && optionKey == NeowPearlKey && relicId == "GOLDEN_PEARL")
        {
            return Exact("gold_delta", (int)amount, "game_api:golden_pearl_gold");
        }
        if (eventId == "ABYSSAL_BATHS" && optionKey == AbyssalAbstainKey && relicId is null)
        {
            return Exact("hp_delta", (int)amount, "game_api:abyssal_baths_abstain_heal");
        }
        return Unknown();
    }

    // Pure managed projection shared with unit tests; callers must supply facts
    // selected above from verified runtime model types, not labels or prose.
    internal static VerifiedEventBundle BundleFromObservedFacts(ObservedEventFacts facts)
    {
        var e = facts.EventId;
        var k = facts.OptionKey;
        var r = facts.RelicId;
        var t = facts.DeckEditTargets;

        bool NoExtras() => r is null && facts.PrimaryAmount is null
            && facts.SecondaryAmount is null && facts.Count is null && t is null;
        bool PrimaryOnly(out int value)
        {
            value = 0;
            return r is null && facts.SecondaryAmount is null && facts.Count is null && t is null
                && TryReadExactInt(facts.PrimaryAmount, facts.TruncatePrimary, out value);
        }
        bool TwoAmounts(out int first, out int second)
        {
            first = 0;
            second = 0;
            return r is null && facts.Count is null && t is null
                && TryReadExactInt(facts.PrimaryAmount, facts.TruncatePrimary, out first)
                && TryReadExactInt(facts.SecondaryAmount, facts.TruncateSecondary, out second);
        }
        bool ValidTargets(string op)
            => t is null || t.Operation == op;

        // Neow (legacy compatibility)
        if (e == "NEOW" && k == NeowPearlKey && r == "GOLDEN_PEARL"
            && facts.SecondaryAmount is null && facts.Count is null && t is null
            && TryReadExactInt(facts.PrimaryAmount, false, out var pearlGold))
        {
            return Single(Exact("gold_delta", pearlGold, "game_api:golden_pearl_gold"));
        }

        // Ancient relic option: PreciseScissors pickup = choose 1 removable card.
        if (e == AncientRelicOptionEventId)
        {
            if (r == "PRECISE_SCISSORS" && facts.PrimaryAmount is null
                && facts.SecondaryAmount is null && facts.Count == 1 && t is null)
            {
                return Single(ChooseCardEdit("remove_card", "game_api:precise_scissors_remove"));
            }
            return UnknownBundle();
        }

        // 1. AbyssalBaths
        if (e == "ABYSSAL_BATHS")
        {
            if (k == AbyssalAbstainKey && PrimaryOnly(out var heal))
                return Single(Exact("hp_delta", heal, "game_api:abyssal_baths_abstain_heal"));
            if (k == AbyssalExitKey && NoExtras())
                return Single(Exact("no_op", null, "game_api:abyssal_baths_exit"));
            return UnknownBundle();
        }

        // 2. AromaOfChaos
        if (e == "AROMA_OF_CHAOS" && k == AromaMaintainControlKey
            && r is null && facts.PrimaryAmount is null && facts.SecondaryAmount is null
            && facts.Count is null && ValidTargets("upgrade"))
        {
            return new VerifiedEventBundle(
                [],
                [ChooseCardEdit("upgrade_card", "game_api:aroma_of_chaos_upgrade")],
                t);
        }

        // 3. Bugslayer
        if (e == "BUGSLAYER" && NoExtras())
        {
            if (k == BugslayerExterminationKey)
                return Single(SpecificEntity("add_card", "cards", "EXTERMINATE", "game_api:bugslayer_extermination"));
            if (k == BugslayerSquashKey)
                return Single(SpecificEntity("add_card", "cards", "SQUASH", "game_api:bugslayer_squash"));
            return UnknownBundle();
        }

        // 4. ByrdonisNest (TAKE adds quest card BYRDONIS_EGG with unmodeled Hatch rest-site mechanic -> Unknown)
        if (e == "BYRDONIS_NEST" && k == ByrdonisEatKey && PrimaryOnly(out var byrdMaxHp))
        {
            return Single(Exact("max_hp_delta", byrdMaxHp, "game_api:byrdonis_nest_eat_max_hp"));
        }

        // 5. ColossalFlower (EXTRACT_CURRENT_PRIZE_1/2 and EXTRACT_INSTEAD)
        if (e == "COLOSSAL_FLOWER" && PrimaryOnly(out var prizeGold))
        {
            if (k == ColossalPrize1Key)
                return Single(Exact("gold_delta", prizeGold, "game_api:colossal_flower_prize_1"));
            if (k == ColossalPrize2Key)
                return Single(Exact("gold_delta", prizeGold, "game_api:colossal_flower_prize_2"));
            if (k == ColossalPrize3Key)
                return Single(Exact("gold_delta", prizeGold, "game_api:colossal_flower_prize_3"));
            return UnknownBundle();
        }

        // 6. DenseVegetation
        if (e == "DENSE_VEGETATION")
        {
            if (k == DenseTrudgeOnKey && TwoAmounts(out var trudgeHpLoss, out var trudgeGold))
            {
                return new VerifiedEventBundle(
                    [Cost("hp", trudgeHpLoss)],
                    [Exact("gold_delta", trudgeGold, "game_api:dense_vegetation_trudge_gold")],
                    null);
            }
            if (k == DenseRestFightKey && NoExtras())
            {
                return Single(Exact("start_combat", null, "game_api:dense_vegetation_rest_fight"));
            }
            return UnknownBundle();
        }

        // 7. DoorsOfLightAndDark
        if (e == "DOORS_OF_LIGHT_AND_DARK"
            && r is null && facts.PrimaryAmount is null && facts.SecondaryAmount is null && facts.Count is null)
        {
            if (k == DoorsLightKey && ValidTargets("upgrade"))
            {
                return new VerifiedEventBundle(
                    [],
                    [ChooseCardEdit("upgrade_card", "game_api:doors_light_upgrade")],
                    t);
            }
            if (k == DoorsDarkKey && ValidTargets("remove"))
            {
                return new VerifiedEventBundle(
                    [],
                    [ChooseCardEdit("remove_card", "game_api:doors_dark_remove")],
                    t);
            }
            return UnknownBundle();
        }

        // 8. DrowningBeacon
        if (e == "DROWNING_BEACON")
        {
            if (k == DrowningBottleKey && NoExtras())
            {
                return Single(SpecificEntity("add_potion", "potions", "GLOWWATER_POTION", "game_api:drowning_beacon_bottle"));
            }
            if (k == DrowningClimbKey && PrimaryOnly(out var climbMaxHpLoss))
            {
                return new VerifiedEventBundle(
                    [Cost("max_hp", climbMaxHpLoss)],
                    [SpecificEntity("add_relic", "relics", "FRESNEL_LENS", "game_api:drowning_beacon_climb_relic")],
                    null);
            }
            return UnknownBundle();
        }

        // 9. EndlessConveyor
        if (e == "ENDLESS_CONVEYOR" && k == ConveyorLeaveKey && NoExtras())
        {
            return Single(Exact("no_op", null, "game_api:endless_conveyor_leave"));
        }

        // 10. GraveOfTheForgotten
        if (e == "GRAVE_OF_THE_FORGOTTEN" && k == GraveAcceptKey && NoExtras())
        {
            return Single(SpecificEntity("add_relic", "relics", "FORGOTTEN_SOUL", "game_api:grave_accept_relic"));
        }

        // 11. HungryForMushrooms (FragrantMushroom pickup HP loss & upgrades live in relic fact, not duplicated here)
        if (e == "HUNGRY_FOR_MUSHROOMS"
            && facts.PrimaryAmount is null && facts.SecondaryAmount is null && facts.Count is null && t is null)
        {
            if (k == MushroomsBigKey && r == "BIG_MUSHROOM")
                return Single(SpecificEntity("add_relic", "relics", "BIG_MUSHROOM", "game_api:hungry_mushrooms_big"));
            if (k == MushroomsFragrantKey && r == "FRAGRANT_MUSHROOM")
                return Single(SpecificEntity("add_relic", "relics", "FRAGRANT_MUSHROOM", "game_api:hungry_mushrooms_fragrant"));
            return UnknownBundle();
        }

        // 12. JungleMazeAdventure
        if (e == "JUNGLE_MAZE_ADVENTURE")
        {
            if (k == JungleSoloKey && TwoAmounts(out var soloHp, out var soloGold))
            {
                return new VerifiedEventBundle(
                    [Cost("hp", soloHp)],
                    [Exact("gold_delta", soloGold, "game_api:jungle_maze_solo_gold")],
                    null);
            }
            if (k == JungleJoinKey && PrimaryOnly(out var joinGold))
            {
                return Single(Exact("gold_delta", joinGold, "game_api:jungle_maze_join_gold"));
            }
            return UnknownBundle();
        }

        // 13. LostWisp
        if (e == "LOST_WISP")
        {
            if (k == LostWispClaimKey && NoExtras())
            {
                return new VerifiedEventBundle(
                    [],
                    [
                        SpecificEntity("add_card", "cards", "DECAY", "game_api:lost_wisp_claim_curse"),
                        SpecificEntity("add_relic", "relics", "LOST_WISP", "game_api:lost_wisp_claim_relic"),
                    ],
                    null);
            }
            if (k == LostWispSearchKey && PrimaryOnly(out var searchGold))
            {
                return Single(Exact("gold_delta", searchGold, "game_api:lost_wisp_search_gold"));
            }
            return UnknownBundle();
        }

        // 14. MorphicGrove
        if (e == "MORPHIC_GROVE" && k == MorphicLonerKey && PrimaryOnly(out var lonerMaxHp))
        {
            return Single(Exact("max_hp_delta", lonerMaxHp, "game_api:morphic_grove_loner_max_hp"));
        }

        // 15. MuseumOfTorture (pure max HP loss emitted as negative effect to satisfy v9 non-empty effects)
        if (e == "MUSEUM_OF_TORTURE" && k == MuseumBreakOutKey && PrimaryOnly(out var breakOutLoss) && breakOutLoss > 0)
        {
            return Single(Exact("max_hp_delta", -breakOutLoss, "game_api:museum_break_out_max_hp_loss"));
        }

        // 16. PotionCourier
        if (e == "POTION_COURIER" && k == PotionCourierGrabKey
            && r is null && facts.PrimaryAmount is null && facts.SecondaryAmount is null && t is null
            && facts.Count is >= 1 and <= MaxRepeatedEffects)
        {
            var effects = Enumerable.Range(0, facts.Count.Value)
                .Select(_ => SpecificEntity("add_potion", "potions", "FOUL_POTION", "game_api:potion_courier_foul"))
                .ToList();
            return new VerifiedEventBundle([], effects, null);
        }

        // 17. RoomFullOfCheese
        if (e == "ROOM_FULL_OF_CHEESE" && k == CheeseSearchKey && PrimaryOnly(out var cheeseDamage))
        {
            return new VerifiedEventBundle(
                [Cost("hp", cheeseDamage)],
                [SpecificEntity("add_relic", "relics", "CHOSEN_CHEESE", "game_api:room_full_of_cheese_relic")],
                null);
        }

        // 18. RoundTeaParty
        if (e == "ROUND_TEA_PARTY" && k == TeaPartyEnjoyKey && PrimaryOnly(out var teaHeal))
        {
            return new VerifiedEventBundle(
                [],
                [
                    SpecificEntity("add_relic", "relics", "ROYAL_POISON", "game_api:round_tea_party_relic"),
                    Exact("hp_delta", teaHeal, "game_api:round_tea_party_full_heal"),
                ],
                null);
        }

        // 19. SapphireSeed
        if (e == "SAPPHIRE_SEED" && k == SapphireEatKey
            && r is null && facts.SecondaryAmount is null && facts.Count is null
            && ValidTargets("upgrade")
            && TryReadExactInt(facts.PrimaryAmount, facts.TruncatePrimary, out var seedHeal))
        {
            return new VerifiedEventBundle(
                [],
                [
                    Exact("hp_delta", seedHeal, "game_api:sapphire_seed_eat_heal"),
                    ChooseCardEdit("upgrade_card", "game_api:sapphire_seed_eat_upgrade"),
                ],
                t);
        }

        // 20. SelfHelpBook
        if (e == "SELF_HELP_BOOK" && k == SelfHelpNoOptionsKey && NoExtras())
        {
            return Single(Exact("no_op", null, "game_api:self_help_book_skip"));
        }

        // 21. ShrineOfTheWarlord
        if (e == "SHRINE_OF_THE_WARLORD" && NoExtras())
        {
            if (k == WarlordWeaponKey)
                return Single(SpecificEntity("add_card", "cards", "MIGHTY_WEAPON", "game_api:warlord_weapon"));
            if (k == WarlordShieldKey)
                return Single(SpecificEntity("add_card", "cards", "MIGHTY_SHIELD", "game_api:warlord_shield"));
            if (k == WarlordWingsKey)
            {
                return new VerifiedEventBundle(
                    [],
                    [
                        SpecificEntity("add_card", "cards", "CLUMSY", "game_api:warlord_wings_curse"),
                        SpecificEntity("add_relic", "relics", "MIGHTY_WINGS", "game_api:warlord_wings_relic"),
                    ],
                    null);
            }
            return UnknownBundle();
        }

        // 22. SpiralingWhirlpool
        if (e == "SPIRALING_WHIRLPOOL" && k == WhirlpoolDrinkKey && PrimaryOnly(out var whirlpoolHeal))
        {
            return Single(Exact("hp_delta", whirlpoolHeal, "game_api:spiraling_whirlpool_drink_heal"));
        }

        // 23. SpiritGrafter
        if (e == "SPIRIT_GRAFTER")
        {
            if (k == GrafterLetItInKey && PrimaryOnly(out var grafterHeal))
            {
                return new VerifiedEventBundle(
                    [],
                    [
                        Exact("hp_delta", grafterHeal, "game_api:spirit_grafter_heal"),
                        SpecificEntity("add_card", "cards", "METAMORPHOSIS", "game_api:spirit_grafter_card"),
                    ],
                    null);
            }
            if (k == GrafterRejectionKey
                && r is null && facts.SecondaryAmount is null && facts.Count is null
                && ValidTargets("upgrade")
                && TryReadExactInt(facts.PrimaryAmount, false, out var grafterLoss))
            {
                return new VerifiedEventBundle(
                    [Cost("hp", grafterLoss)],
                    [ChooseCardEdit("upgrade_card", "game_api:spirit_grafter_upgrade")],
                    t);
            }
            return UnknownBundle();
        }

        // 24. SunkenStatue
        if (e == "SUNKEN_STATUE")
        {
            if (k == StatueGrabSwordKey && NoExtras())
            {
                return Single(SpecificEntity("add_relic", "relics", "SWORD_OF_STONE", "game_api:sunken_statue_sword"));
            }
            if (k == StatueDiveKey && TwoAmounts(out var diveLoss, out var diveGold))
            {
                return new VerifiedEventBundle(
                    [Cost("hp", diveLoss)],
                    [Exact("gold_delta", diveGold, "game_api:sunken_statue_dive_gold")],
                    null);
            }
            return UnknownBundle();
        }

        // 25. SunkenTreasury
        if (e == "SUNKEN_TREASURY")
        {
            if (k == TreasuryFirstChestKey && PrimaryOnly(out var smallGold))
            {
                return Single(Exact("gold_delta", smallGold, "game_api:sunken_treasury_first_gold"));
            }
            if (k == TreasurySecondChestKey && PrimaryOnly(out var largeGold))
            {
                return new VerifiedEventBundle(
                    [],
                    [
                        Exact("gold_delta", largeGold, "game_api:sunken_treasury_second_gold"),
                        SpecificEntity("add_card", "cards", "GREED", "game_api:sunken_treasury_second_curse"),
                    ],
                    null);
            }
            return UnknownBundle();
        }

        // 26. TabletOfTruth
        if (e == "TABLET_OF_TRUTH")
        {
            if (k == TabletSmashKey && PrimaryOnly(out var smashHeal))
                return Single(Exact("hp_delta", smashHeal, "game_api:tablet_of_truth_smash_heal"));
            if (k == TabletGiveUpKey && NoExtras())
                return Single(Exact("no_op", null, "game_api:tablet_of_truth_give_up"));
            return UnknownBundle();
        }

        // 27. TeaMaster
        if (e == "TEA_MASTER")
        {
            if (k == TeaMasterBoneKey && PrimaryOnly(out var boneCost))
            {
                return new VerifiedEventBundle(
                    [Cost("gold", boneCost)],
                    [SpecificEntity("add_relic", "relics", "BONE_TEA", "game_api:tea_master_bone_tea")],
                    null);
            }
            if (k == TeaMasterEmberKey && PrimaryOnly(out var emberCost))
            {
                return new VerifiedEventBundle(
                    [Cost("gold", emberCost)],
                    [SpecificEntity("add_relic", "relics", "EMBER_TEA", "game_api:tea_master_ember_tea")],
                    null);
            }
            if (k == TeaMasterDiscourtesyKey && NoExtras())
            {
                return Single(SpecificEntity(
                    "add_relic", "relics", "TEA_OF_DISCOURTESY", "game_api:tea_master_discourtesy"));
            }
            return UnknownBundle();
        }

        // 28. TheLanternKey
        if (e == "THE_LANTERN_KEY" && k == LanternReturnKey && PrimaryOnly(out var lanternGold))
        {
            return Single(Exact("gold_delta", lanternGold, "game_api:lantern_key_return_gold"));
        }

        // 29. ThermaeNonupeipe
        if (e == "THERMAE_NONUPEIPE")
        {
            if (k == ThermaeBathsKey && PrimaryOnly(out var bathsCost))
            {
                return new VerifiedEventBundle(
                    [Cost("gold", bathsCost)],
                    [SpecificEntity("add_relic", "relics", "BATH_TOWEL", "game_api:thermae_bath_towel")],
                    null);
            }
            if (k == ThermaeOasisKey && PrimaryOnly(out var allGoldCost))
            {
                return new VerifiedEventBundle(
                    [Cost("gold", allGoldCost)],
                    [SpecificEntity("add_relic", "relics", "BATH_ROBES", "game_api:thermae_bath_robes")],
                    null);
            }
            if (k == ThermaeDrinkKey
                && !string.IsNullOrWhiteSpace(r)
                && facts.SecondaryAmount is null && t is null
                && facts.Count is >= 0 and <= MaxRepeatedEffects
                && TryReadExactInt(facts.PrimaryAmount, false, out var drinkHpLoss))
            {
                var effects = new List<ChoiceEffect>();
                for (var i = 0; i < facts.Count.Value; i++)
                {
                    effects.Add(SpecificEntity("add_card", "cards", "GUILTY", "game_api:thermae_drink_guilty"));
                }
                effects.Add(SpecificEntity("add_relic", "relics", r, "game_api:thermae_drink_relic"));
                return new VerifiedEventBundle([Cost("hp", drinkHpLoss)], effects, null);
            }
            return UnknownBundle();
        }

        // 30. ThisOrThat
        if (e == "THIS_OR_THAT" && k == ThisOrThatPlainKey && TwoAmounts(out var plainHp, out var plainGold))
        {
            return new VerifiedEventBundle(
                [Cost("hp", plainHp)],
                [Exact("gold_delta", plainGold, "game_api:this_or_that_plain_gold")],
                null);
        }

        // 31. Trial (NOBLE page has literal constants in IL: +10 heal vs REGRET + 300 gold)
        if (e == "TRIAL" && NoExtras())
        {
            if (k == TrialNobleGuiltyKey)
                return Single(Exact("hp_delta", 10, "game_api:trial_noble_guilty_heal"));
            if (k == TrialNobleInnocentKey)
            {
                return new VerifiedEventBundle(
                    [],
                    [
                        SpecificEntity("add_card", "cards", "REGRET", "game_api:trial_noble_innocent_curse"),
                        Exact("gold_delta", 300, "game_api:trial_noble_innocent_gold"),
                    ],
                    null);
            }
            return UnknownBundle();
        }

        // 32. UnrestSite
        if (e == "UNREST_SITE" && k == UnrestRestKey && PrimaryOnly(out var unrestHeal))
        {
            return new VerifiedEventBundle(
                [],
                [
                    Exact("hp_delta", unrestHeal, "game_api:unrest_site_full_heal"),
                    SpecificEntity("add_card", "cards", "POOR_SLEEP", "game_api:unrest_site_curse"),
                ],
                null);
        }

        // 33. WaterfallOfObviousSecrets
        if (e == "WATERFALL_OF_OBVIOUS_SECRETS" && k == WaterfallBeNiceKey && NoExtras())
        {
            return Single(SpecificEntity("add_card", "cards", "DINGY_DAGGER", "game_api:waterfall_be_nice_card"));
        }

        // 34. WaterloggedScriptorium
        if (e == "WATERLOGGED_SCRIPTORIUM" && k == ScriptoriumBloodyInkKey && PrimaryOnly(out var bloodyMaxHp))
        {
            return Single(Exact("max_hp_delta", bloodyMaxHp, "game_api:waterlogged_bloody_ink_max_hp"));
        }

        // 35. Wellspring
        if (e == "WELLSPRING" && k == WellspringBatheKey
            && r is null && facts.PrimaryAmount is null && facts.SecondaryAmount is null
            && ValidTargets("remove")
            && facts.Count is >= 0 and <= MaxRepeatedEffects)
        {
            var effects = new List<ChoiceEffect>
            {
                ChooseCardEdit("remove_card", "game_api:wellspring_bathe_remove"),
            };
            for (var i = 0; i < facts.Count.Value; i++)
            {
                effects.Add(SpecificEntity("add_card", "cards", "GUILTY", "game_api:wellspring_bathe_guilty"));
            }
            return new VerifiedEventBundle([], effects, t);
        }

        // 36. ZenWeaver
        if (e == "ZEN_WEAVER")
        {
            if (k == ZenBreathingKey && PrimaryOnly(out var breathCost))
            {
                return new VerifiedEventBundle(
                    [Cost("gold", breathCost)],
                    [SpecificEntity("add_card", "cards", "ENLIGHTENMENT", "game_api:zen_weaver_enlightenment")],
                    null);
            }
            if (k == ZenEmotionalKey
                && r is null && facts.SecondaryAmount is null && facts.Count is null
                && ValidTargets("remove")
                && TryReadExactInt(facts.PrimaryAmount, false, out var emotionalCost))
            {
                return new VerifiedEventBundle(
                    [Cost("gold", emotionalCost)],
                    [ChooseCardEdit("remove_card", "game_api:zen_weaver_remove")],
                    t);
            }
            return UnknownBundle();
        }

        return UnknownBundle();
    }

    private static bool TryReadVar(EventModel model, string key, out DynamicVar value)
    {
        if (model.DynamicVars.TryGetValue(key, out var found) && found is not null)
        {
            value = found;
            return true;
        }
        value = null!;
        return false;
    }

    private static bool TryReadExactInt(decimal? amount, bool allowTruncate, out int value)
    {
        value = 0;
        if (amount is null || amount < 0 || amount > int.MaxValue)
        {
            return false;
        }
        var truncated = decimal.Truncate(amount.Value);
        if (!allowTruncate && amount.Value != truncated)
        {
            return false;
        }
        value = (int)truncated;
        return true;
    }

    private static VerifiedEventBundle Single(ChoiceEffect effect)
        => new([], [effect], null);

    private static VerifiedEventBundle UnknownBundle(string sourceCode = "game_api:event_effect_not_exposed")
        => new([], [Unknown(sourceCode)], null);

    private static DecisionCost Cost(string kind, int amount)
        => new() { Kind = kind, Amount = amount, ResourceId = null };

    private static ChoiceEffect Exact(string kind, int? amount, string sourceCode)
        => new()
        {
            Kind = kind,
            Amount = amount,
            TargetMode = "none",
            Certainty = "exact",
            SourceCode = sourceCode,
        };

    private static ChoiceEffect SpecificEntity(
        string kind, string entityType, string entityId, string sourceCode)
        => new()
        {
            Kind = kind,
            EntityType = entityType,
            EntityId = entityId,
            TargetMode = "specific",
            Certainty = "exact",
            SourceCode = sourceCode,
        };

    private static ChoiceEffect ChooseCardEdit(string kind, string sourceCode)
        => new()
        {
            Kind = kind,
            Amount = 1,
            EntityType = "cards",
            TargetMode = "choose",
            Certainty = "exact",
            SourceCode = sourceCode,
        };

    private static ChoiceEffect Unknown(string sourceCode = "game_api:event_effect_not_exposed")
        => new()
        {
            Kind = "followup_choice",
            TargetMode = "none",
            Certainty = "unknown",
            SourceCode = sourceCode,
        };
}
