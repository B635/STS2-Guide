using STS2Guide.ReadOnlyExporter;

internal static class GenericAdviceRowsTests
{
    internal static void Run()
    {
        TestDeckEditFoldsDuplicatesAndSortsDescending();
        TestDeckEditTopFiveCollapseThreshold();
        TestWaitingStateFoldsDuplicatesInOriginalOrder();
        TestGroupRecommendationAndStableTies();
        TestDistinctUpgradesDoNotFold();
        TestMerchantFormattingSortingAndTopFiveWithLeave();
        TestMerchantHidesIneligibleEvenUnderSixTotalRows();
        TestNonCompactEventPassesThroughUnchanged();
    }

    private static void TestDeckEditFoldsDuplicatesAndSortsDescending()
    {
        var candidates = new List<PendingDecisionCandidateView>();
        var rows = new List<ContextDrawerRow>();
        var index = 0;

        for (var i = 0; i < 5; i++)
        {
            candidates.Add(new PendingDecisionCandidateView($"deck:{index}", "打击", index, true, "STRIKE_FOOL", 0));
            rows.Add(new ContextDrawerRow("打击", 52.0, false, ["计入 打击 的升级收益。"]));
            index++;
        }
        for (var i = 0; i < 4; i++)
        {
            candidates.Add(new PendingDecisionCandidateView($"deck:{index}", "防御", index, true, "DEFEND_FOOL", 0));
            rows.Add(new ContextDrawerRow("防御", 52.3, false, ["计入 防御 的升级收益。"]));
            index++;
        }
        candidates.Add(new PendingDecisionCandidateView($"deck:{index}", "愚蠢射击", index, true, "FOOLISH_SHOT", 0));
        rows.Add(new ContextDrawerRow("愚蠢射击", 55.1, true, ["计入 愚蠢射击 的升级收益。"]));
        index++;
        candidates.Add(new PendingDecisionCandidateView($"deck:{index}", "未知牌", index, true, "UNKNOWN_CARD", 0));
        rows.Add(new ContextDrawerRow("未知牌", null, false));

        var plan = GenericAdviceRows.BuildPlan("deck_edit", candidates, rows);
        var mapped = plan.AllRows;
        Require(mapped.Count == 4, $"Expected 4 folded rows, got {mapped.Count}");
        Require(plan.CollapsedRows is null && plan.HiddenCount == 0, "4 folded rows should not collapse.");
        Require(mapped[0].Caption == "愚蠢射击" && mapped[0].Score == 55.1 && mapped[0].Recommended,
            $"Row 0 mismatch: {mapped[0]}");
        Require(mapped[1].Caption == "防御 ×4" && mapped[1].Score == 52.3 && !mapped[1].Recommended,
            $"Row 1 mismatch: {mapped[1]}");
        Require(mapped[2].Caption == "打击 ×5" && mapped[2].Score == 52.0 && !mapped[2].Recommended,
            $"Row 2 mismatch: {mapped[2]}");
        Require(mapped[3].Caption == "未知牌" && mapped[3].Score is null && !mapped[3].Recommended,
            $"Row 3 mismatch: {mapped[3]}");
    }

    private static void TestDeckEditTopFiveCollapseThreshold()
    {
        var names = new[] { "啾 坚定", "防御", "啾 尖刺", "叽 跳跃", "愚蠢射击", "沉重射击", "打击", "哇 横扫" };
        var scores = new double[] { 53.3, 52.5, 51.7, 51.1, 51.0, 50.7, 50.6, 50.6 };
        var candidates = names.Select((name, i) =>
            new PendingDecisionCandidateView($"deck:{i}", name, i, true, $"CARD_{i}", 0)).ToList();
        var rows = names.Select((name, i) =>
            new ContextDrawerRow(name, scores[i], i == 0)).ToList();

        var plan = GenericAdviceRows.BuildPlan("deck_edit", candidates, rows);
        Require(plan.AllRows.Count == 8, $"Expected 8 rows, got {plan.AllRows.Count}");
        Require(plan.CollapsedRows is not null && plan.CollapsedRows.Count == 5 && plan.HiddenCount == 3,
            $"Expected Top 5 + 3 hidden, got {plan.CollapsedRows?.Count}/{plan.HiddenCount}");
        Require(plan.CollapsedRows![0].Caption == "啾 坚定" && plan.CollapsedRows[4].Caption == "愚蠢射击",
            "Collapsed deck_edit must keep Top 5 descending.");

        var sixPlan = GenericAdviceRows.BuildPlan("deck_edit", candidates.Take(6).ToList(), rows.Take(6).ToList());
        Require(sixPlan.CollapsedRows is null, "6 folded rows must not collapse.");
    }

    private static void TestWaitingStateFoldsDuplicatesInOriginalOrder()
    {
        var candidates = new List<PendingDecisionCandidateView>
        {
            new("deck:0", "打击", 0, true, "STRIKE_FOOL", 0),
            new("deck:1", "打击", 1, true, "STRIKE_FOOL", 0),
            new("deck:2", "防御", 2, true, "DEFEND_FOOL", 0),
            new("deck:3", "防御", 3, true, "DEFEND_FOOL", 0),
            new("deck:4", "防御", 4, true, "DEFEND_FOOL", 0),
            new("deck:5", "愚蠢射击", 5, true, "FOOLISH_SHOT", 0),
        };
        var rows = candidates.Select(c => new ContextDrawerRow(c.Label, null, false)).ToList();
        var mapped = GenericAdviceRows.Map("deck_edit", candidates, rows);
        Require(mapped.Count == 3, $"Waiting fold expected 3 rows, got {mapped.Count}");
        Require(mapped[0].Caption == "打击 ×2" && mapped[1].Caption == "防御 ×3" && mapped[2].Caption == "愚蠢射击",
            $"Waiting fold captions mismatch: {string.Join(", ", mapped.Select(r => r.Caption))}");
    }

    private static void TestGroupRecommendationAndStableTies()
    {
        var candidates = new List<PendingDecisionCandidateView>
        {
            new("deck:0", "打击", 0, true, "STRIKE_FOOL", 0),
            new("deck:1", "打击", 1, true, "STRIKE_FOOL", 0),
            new("deck:2", "哇 横扫", 2, true, "WAH_SWEEP", 0),
            new("deck:3", "未知A", 3, true, "UNK_A", 0),
            new("deck:4", "未知B", 4, true, "UNK_B", 0),
        };
        var rows = new List<ContextDrawerRow>
        {
            new("打击", 50.6, false),
            new("打击", 50.6, true),
            new("哇 横扫", 50.6, false),
            new("未知A", null, false),
            new("未知B", null, false),
        };
        var mapped = GenericAdviceRows.Map("deck_edit", candidates, rows);
        Require(mapped.Count == 4, $"Expected 4 rows, got {mapped.Count}");
        Require(mapped[0].Caption == "打击 ×2" && mapped[0].Recommended, "Group recommendation must propagate.");
        Require(mapped[1].Caption == "哇 横扫", "Equal-score tie order must be preserved.");
        Require(mapped[2].Caption == "未知A" && mapped[3].Caption == "未知B", "Unscored order must be preserved.");
    }

    private static void TestDistinctUpgradesDoNotFold()
    {
        var candidates = new List<PendingDecisionCandidateView>
        {
            new("deck:0", "打击", 0, true, "STRIKE_FOOL", 0),
            new("deck:1", "打击+", 1, true, "STRIKE_FOOL", 1),
        };
        var rows = new List<ContextDrawerRow>
        {
            new("打击", 51.0, true),
            new("打击+", null, false),
        };
        var mapped = GenericAdviceRows.Map("deck_edit", candidates, rows);
        Require(mapped.Count == 2 && mapped[0].Caption == "打击" && mapped[1].Caption == "打击+",
            "Different upgrade levels must stay separate.");
    }

    private static void TestMerchantFormattingSortingAndTopFiveWithLeave()
    {
        var candidates = new List<PendingDecisionCandidateView>
        {
            new("merchant:card:0:HEAVY_SHOT", "沉重射击 · 75 金币", 0, true, "HEAVY_SHOT", 0, null, "沉重射击", "merchant_offer", "card", 75),
            new("merchant:card:1:KI_HOP", "叽 跳跃 · 50 金币", 1, true, "KI_HOP", 0, null, "叽 跳跃", "merchant_offer", "card", 50),
            new("merchant:card:2:CHO_FIRM", "啾 坚定 · 60 金币", 2, true, "CHO_FIRM", 0, null, "啾 坚定", "merchant_offer", "card", 60),
            new("merchant:relic:3:SONG_BOW", "歌弓 · 150 金币", 3, true, "SONG_BOW", null, null, "歌弓", "merchant_offer", "relic", 150),
            new("merchant:potion:4:ENERGY", "能量药水 · 50 金币", 4, true, "ENERGY_POTION", null, null, "能量药水", "merchant_offer", "potion", 50),
            new("merchant:card_removal:5", "移除一张牌 · 75 金币", 5, true, null, null, null, "移除一张牌", "merchant_offer", "card_removal", 75),
            new("merchant:potion:6:UNK", "未知药水 · 50 金币", 6, true, "UNK_POTION", null, null, "未知药水", "merchant_offer", "potion", 50),
            new("merchant:relic:7:PRICY", "昂贵遗物 · 300 金币（不可用）", 7, false, "PRICY", null, "insufficient_gold", "昂贵遗物", "merchant_offer", "relic", 300),
            new("merchant:card:8:SOLD", "已售牌 · 50 金币（不可用）", 8, false, "SOLD", 0, "sold_out", "已售牌", "merchant_offer", "card", 50),
            new("leave", "离开", 9, true, null, null, null, "离开", "leave", null, null),
        };
        var rows = new List<ContextDrawerRow>
        {
            new("沉重射击 · 75 金币", 64.0, false),
            new("叽 跳跃 · 50 金币", 58.0, false),
            new("啾 坚定 · 60 金币", 62.0, false),
            new("歌弓 · 150 金币", 74.2, true),
            new("能量药水 · 50 金币", 55.0, false),
            new("移除一张牌 · 75 金币", 68.5, false),
            new("未知药水 · 50 金币", null, false),
            new("昂贵遗物 · 300 金币（不可用）", null, false),
            new("已售牌 · 50 金币（不可用）", null, false),
            new("离开", 50.0, false),
        };

        var plan = GenericAdviceRows.BuildPlan("merchant", candidates, rows);
        var all = plan.AllRows;
        Require(all.Count == 10, $"Expected 10 total merchant rows, got {all.Count}");
        Require(all[0].Caption == "[遗] 歌弓 · 150g" && all[0].Recommended, $"Row 0 mismatch: {all[0]}");
        Require(all[1].Caption == "[删] 移除一张牌 · 75g", $"Row 1 mismatch: {all[1]}");
        Require(all[2].Caption == "[牌] 沉重射击 · 75g", $"Row 2 mismatch: {all[2]}");
        Require(all[3].Caption == "[牌] 啾 坚定 · 60g", $"Row 3 mismatch: {all[3]}");
        Require(all[4].Caption == "[牌] 叽 跳跃 · 50g", $"Row 4 mismatch: {all[4]}");
        Require(all[5].Caption == "[药] 能量药水 · 50g", $"Row 5 mismatch: {all[5]}");
        Require(all[6].Caption == "离开", $"Row 6 mismatch: {all[6]}");
        Require(all[7].Caption == "[药] 未知药水 · 50g" && all[7].Score is null, $"Row 7 mismatch: {all[7]}");
        Require(all[8].Caption == "[遗] 昂贵遗物 · 300g（金币不足）", $"Row 8 mismatch: {all[8]}");
        Require(all[9].Caption == "[牌] 已售牌 · 50g（已售）", $"Row 9 mismatch: {all[9]}");

        // Leave ranked 7th (index 6), so compact view must be Top 4 + Leave = 5 rows.
        Require(plan.CollapsedRows is not null && plan.CollapsedRows.Count == 5 && plan.HiddenCount == 5,
            $"Expected 5 compact + 5 hidden, got {plan.CollapsedRows?.Count}/{plan.HiddenCount}");
        Require(plan.CollapsedRows![0].Caption == "[遗] 歌弓 · 150g", "Recommended must stay #1.");
        Require(plan.CollapsedRows[3].Caption == "[牌] 啾 坚定 · 60g", "Top 4 kept.");
        Require(plan.CollapsedRows[4].Caption == "离开", "Leave baseline must stay in compact view.");
    }

    private static void TestMerchantHidesIneligibleEvenUnderSixTotalRows()
    {
        var candidates = new List<PendingDecisionCandidateView>
        {
            new("merchant:card:0:BASH", "重击 · 75 金币", 0, true, "BASH", 0, null, "重击", "merchant_offer", "card", 75),
            new("merchant:relic:1:BOW", "歌弓 · 250 金币（不可用）", 1, false, "SONG_BOW", null, "insufficient_gold", "歌弓", "merchant_offer", "relic", 250),
            new("merchant:potion:2:SOLD", "药水 · 50 金币（不可用）", 2, false, "POTION", null, "sold_out", "药水", "merchant_offer", "potion", 50),
            new("leave", "离开", 3, true, null, null, null, "离开", "leave", null, null),
        };
        var rows = new List<ContextDrawerRow>
        {
            new("重击 · 75 金币", 60.0, true),
            new("歌弓 · 250 金币（不可用）", null, false),
            new("药水 · 50 金币（不可用）", null, false),
            new("离开", 50.0, false),
        };
        var plan = GenericAdviceRows.BuildPlan("merchant", candidates, rows);
        Require(plan.CollapsedRows is not null && plan.CollapsedRows.Count == 2 && plan.HiddenCount == 2,
            $"Ineligible items must collapse by default, got {plan.CollapsedRows?.Count}/{plan.HiddenCount}");
        Require(plan.CollapsedRows![0].Caption == "[牌] 重击 · 75g" && plan.CollapsedRows[1].Caption == "离开",
            "Only eligible items stay visible by default.");
    }

    private static void TestNonCompactEventPassesThroughUnchanged()
    {
        var candidates = new List<PendingDecisionCandidateView>
        {
            new("rest:REST", "休息", 0, true),
            new("rest:SMITH", "锻造", 1, true),
        };
        var rows = new List<ContextDrawerRow>
        {
            new("休息", 48.0, false),
            new("锻造", 62.0, true),
        };
        var plan = GenericAdviceRows.BuildPlan("rest_site", candidates, rows);
        Require(ReferenceEquals(plan.AllRows, rows) && plan.CollapsedRows is null,
            "Non-merchant/non-deck_edit rows must pass through untouched.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new Exception(message);
    }
}
