using System.Text.Json;
using Godot;
using STS2Guide.ReadOnlyExporter;

public partial class Main : Control
{
    public override async void _Ready()
    {
        try
        {
            var preview = OS.GetCmdlineUserArgs().FirstOrDefault(arg => arg.StartsWith("--preview="));
            if (preview is not null)
            {
                await SavePreview(preview[10..]);
                GetTree().Quit();
                return;
            }
            await CheckLayout(4, false, 1080);
            await CheckLayout(6, false, 720);
            await CheckLayout(3, true, 1080);
            await CheckLayout(4, false, 1080, largeFont: true);
            await CheckLayout(12, false, 300);
            await CheckReasonsAndNames();
            await CheckExpandedScrollingAndNarrowRoute();
            await CheckCompactExpandToggleAndReset();
            await CheckConfidenceBaselineAndDynamicHeight();
            await CheckDetachedOwnerAndNarrowExpandButton();
            await CheckInPlaceBadgeBindingLifecycle();
            await CheckKeyedScreenBadgeLifecycle();
            GD.Print("DRAWER_LAYOUT_PASS");
            GetTree().Quit();
        }
        catch (Exception exception)
        {
            GD.PrintErr(exception);
            GetTree().Quit(1);
        }
    }

    private async Task CheckLayout(int count, bool route, int viewportHeight, bool largeFont = false)
    {
        GetWindow().Size = new Vector2I(1920, viewportHeight);
        var captions = Enumerable.Range(0, count)
            .Select(i => i == count - 1 ? "跳过" : "剑柄打击").ToArray();
        var handle = ContextDrawer.Show(this, null, "选牌建议", captions,
            route ? GuideRouteModes.Balanced : null, route ? _ => true : null);
        ContextDrawer.Render(handle, captions.Select(c => new ContextDrawerRow(c, 32, false)).ToArray());
        if (largeFont)
        {
            var productionPanel = GetNode<PanelContainer>("STS2GuideContextDrawer");
            var productionScroll = (ScrollContainer)productionPanel.FindChild(
                "STS2GuideContextDrawerScroll", true, false);
            foreach (var label in productionScroll.FindChildren("*", "Label", true, false).OfType<Label>())
                label.AddThemeFontSizeOverride("font_size", 30);
            ContextDrawer.Render(handle, captions.Select(c => new ContextDrawerRow(c, null, false)).ToArray(),
                AdviceAvailability.DataMissing);
        }
        for (var frame = 0; frame < 8; frame++)
        {
            await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
            ContextDrawer.Reposition(handle);
        }
        var panel = GetNode<PanelContainer>("STS2GuideContextDrawer");
        Require(panel.Size.X <= 1920F * 0.30F + 0.5F && panel.Size.X <= 316.5F,
            $"Drawer width {panel.Size.X} exceeded 1080p budget");
        Require(panel.GetGlobalRect().Position.X >= -0.5F
            && panel.GetGlobalRect().End.X <= 1920.5F,
            "Drawer escaped horizontal viewport bounds");
        var scroll = panel.FindChild("STS2GuideContextDrawerScroll", true, false) as ScrollContainer
            ?? throw new Exception("Missing production scroll container");
        var rows = scroll.GetChild<VBoxContainer>(0);
        var last = rows.GetChild<Control>(count - 1);
        var bottom = last.GetGlobalRect().End.Y;
        GD.Print($"rows={count}, route={route}, viewport={viewportHeight}, panel={panel.Size.Y}, "
            + $"scroll={scroll.Size.Y}, content={rows.Size.Y}, clipped={bottom - scroll.GetGlobalRect().End.Y}");
        if (viewportHeight >= 720)
        {
            Require(bottom <= scroll.GetGlobalRect().End.Y + 1, "Last row clipped with ample viewport space");
            Require(!scroll.GetVScrollBar().Visible, "Unnecessary scrollbar");
        }
        else
        {
            Require(panel.GetGlobalRect().Position.Y >= 9, "Panel escapes viewport top");
            Require(panel.GetGlobalRect().End.Y <= viewportHeight - 9, "Panel escapes viewport bottom");
            Require(scroll.GetVScrollBar().Visible, "Small viewport needs scrolling");
            scroll.ScrollVertical = 10000;
            await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
            Require(last.GetGlobalRect().End.Y <= scroll.GetGlobalRect().End.Y + 1,
                "Cannot scroll to final row");
            GetWindow().Size = new Vector2I(1920, 1080);
            for (var frame = 0; frame < 8; frame++)
            {
                await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
                ContextDrawer.Reposition(handle);
            }
            Require(!scroll.GetVScrollBar().Visible, "Scrollbar remains after enlarging viewport");
            Require(last.GetGlobalRect().End.Y <= scroll.GetGlobalRect().End.Y + 1,
                "Resized panel still clips final row");
        }
        ContextDrawer.Hide(handle);
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
    }

    private async Task Settle(ContextDrawerHandle handle)
    {
        for (var frame = 0; frame < 10; frame++)
        {
            await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
            ContextDrawer.Reposition(handle);
        }
    }

    private async Task CheckReasonsAndNames()
    {
        GetWindow().Size = new Vector2I(800, 600);
        var names = new[] { "这是一张特别特别长的中文卡牌名称", "另一张牌", "跳过" };
        var handle = ContextDrawer.Show(this, null, "选牌建议", names);
        var values = names.Select((name, i) => new ContextDrawerRow(name, i == 0 ? 100 : 61.4 - i, i == 0,
            new[] { "与当前牌组协同。", "这是一条较长的真实评分依据，用来验证原因会换行而不是撑破侧栏边界。" })).ToArray();
        ContextDrawer.Render(handle, values);
        await Settle(handle);
        var panel = GetNode<PanelContainer>("STS2GuideContextDrawer");
        T Node<T>(string name) where T : Node => (T)panel.FindChild(name, true, false);
        var caption = Node<Label>("CandidateCaption0");
        var score = Node<Label>("CandidateScore0");
        var first = Node<Button>("CandidateDetails0");
        var second = Node<Button>("CandidateDetails1");
        var reason0 = Node<Label>("CandidateReasons0");
        var reason1 = Node<Label>("CandidateReasons1");
        Require(panel.Size.X <= 240.5F, "Long name exceeded viewport width budget");
        Require(caption.GetGlobalRect().End.X <= score.GetGlobalRect().Position.X, "Name overlaps score");
        Require(score.Text == "100.0" && caption.TooltipText == names[0], "Score or full name lost");
        Require(caption.MouseFilter == MouseFilterEnum.Stop && first.MouseFilter == MouseFilterEnum.Stop,
            "Caption tooltip or explanation button cannot receive pointer events");
        Require(!reason0.Visible && !reason1.Visible, "Reasons must start collapsed");
        first.EmitSignal(BaseButton.SignalName.Pressed);
        await Settle(handle);
        Require(reason0.Visible && reason0.Text.Contains("当前牌组"), "Explanation did not open");
        Require(reason0.GetGlobalRect().End.X <= panel.GetGlobalRect().End.X, "Explanation overflows width");
        second.EmitSignal(BaseButton.SignalName.Pressed);
        await Settle(handle);
        Require(!reason0.Visible && reason1.Visible, "Only one explanation may be open");
        ContextDrawer.Render(handle, names.Select(name => new ContextDrawerRow(name, null, true,
            new[] { "stale reason" })).ToArray(), AdviceAvailability.Unavailable);
        await Settle(handle);
        Require(!reason1.Visible && reason1.Text == "" && second.Disabled, "Stale explanation remains");
        Require(Node<Label>("CandidateMarker0").Text == "", "Missing score retains recommended marker");
        ContextDrawer.Render(handle, values);
        await Settle(handle);
        Require(!reason0.Visible && !reason1.Visible && !first.Disabled, "Recovery must be collapsed and usable");
        var partial = new[] { values[0], new ContextDrawerRow(names[1], null, false), values[2] };
        ContextDrawer.Render(handle, partial, AdviceAvailability.Unavailable);
        Require(score.Text == "100.0" && !first.Disabled && second.Disabled,
            "One unavailable candidate erased another candidate's validated score/reasons");
        ContextDrawer.Hide(handle);
        var replacement = ContextDrawer.Show(this, null, "新决策", names);
        ContextDrawer.Render(replacement, values);
        first.EmitSignal(BaseButton.SignalName.Pressed); // Old node is queued, not freed yet.
        ContextDrawer.Render(handle, values);
        await Settle(replacement);
        panel = GetChildren().OfType<PanelContainer>().Single();
        Require(!Node<Label>("CandidateReasons0").Visible, "Old callback changed new decision");
        ContextDrawer.Render(replacement, names.Select(name => new ContextDrawerRow(name, null, false)).ToArray());
        ContextDrawer.Render(handle, values);
        Require(Node<Label>("CandidateScore0").Text == "--", "Old handle changed new decision");
        ContextDrawer.Hide(replacement);
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
    }

    private async Task CheckExpandedScrollingAndNarrowRoute()
    {
        GetWindow().Size = new Vector2I(640, 300);
        var names = Enumerable.Range(0, 12).Select(i => "路线候选" + i).ToArray();
        var handle = ContextDrawer.Show(this, null, "路线建议", names, GuideRouteModes.Balanced, _ => true);
        ContextDrawer.Render(handle, names.Select(name => new ContextDrawerRow(name, 58, false,
            new[] { new string('长', 150), "当前生命偏低，休整机会更有价值。" })).ToArray());
        await Settle(handle);
        var panel = GetNode<PanelContainer>("STS2GuideContextDrawer");
        Require(panel.Size.X <= 192.5F, "Route controls exceed narrow viewport budget");
        var button = (Button)panel.FindChild("CandidateDetails0", true, false);
        button.EmitSignal(BaseButton.SignalName.Pressed);
        await Settle(handle);
        var scroll = (ScrollContainer)panel.FindChild("STS2GuideContextDrawerScroll", true, false);
        Require(panel.GetGlobalRect().End.Y <= 291, "Expanded panel escapes viewport");
        scroll.ScrollVertical = 10000;
        await Settle(handle);
        var last = (Control)panel.FindChild("CandidateRow11", true, false);
        Require(last.GetGlobalRect().End.Y <= scroll.GetGlobalRect().End.Y + 1, "Expanded reasons hide final candidate");
        button.EmitSignal(BaseButton.SignalName.Pressed);
        GetWindow().Size = new Vector2I(1920, 1080);
        await Settle(handle);
        Require(!scroll.GetVScrollBar().Visible, "Collapsed/resized list remains artificially tall");
        var oldMode = (Button)panel.FindChild("STS2GuideRouteMode_growth", true, false);
        ContextDrawer.Hide(handle);
        var modeChanges = 0;
        var next = ContextDrawer.Show(this, null, "新路线", new[] { "路线" }, GuideRouteModes.Balanced,
            _ => { modeChanges++; return true; });
        oldMode.EmitSignal(BaseButton.SignalName.Pressed);
        Require(modeChanges == 0, "Old route button modified new decision preferences");
        await Settle(next);
        var nextPanel = GetChildren().OfType<PanelContainer>().Single();
        ((Button)nextPanel.FindChild("STS2GuideRouteMode_growth", true, false)).EmitSignal(BaseButton.SignalName.Pressed);
        Require(modeChanges == 1, "Current route mode control stopped working");
        ContextDrawer.Hide(next);
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
    }

    private async Task CheckCompactExpandToggleAndReset()
    {
        GetWindow().Size = new Vector2I(1280, 720);
        var all = Enumerable.Range(0, 8)
            .Select(i => new ContextDrawerRow($"候选 {i}", 70 - i, i == 0))
            .ToList();
        var compact = all.Take(5).ToList();
        var handle = ContextDrawer.Show(this, null, "商店建议", compact.Select(r => r.Caption).ToList());
        ContextDrawer.Render(handle, all, AdviceAvailability.Ready, compact);
        await Settle(handle);

        var panel = GetNode<PanelContainer>("STS2GuideContextDrawer");
        var expandButton = (Button)panel.FindChild("STS2GuideExpandRowsButton", true, false);
        var scroll = (ScrollContainer)panel.FindChild("STS2GuideContextDrawerScroll", true, false);
        var rows = scroll.GetChild<VBoxContainer>(0);
        Require(expandButton.Visible && expandButton.Text == "展开其余 3 项 ▾",
            $"Compact toggle button mismatch: visible={expandButton.Visible}, text={expandButton.Text}");
        Require(rows.GetChildCount() == 5, $"Expected 5 visible rows when collapsed, got {rows.GetChildCount()}");

        expandButton.EmitSignal(BaseButton.SignalName.Pressed);
        await Settle(handle);
        Require(expandButton.Text == "收起 ▴" && rows.GetChildCount() == 8,
            $"Expanded state mismatch: text={expandButton.Text}, count={rows.GetChildCount()}");

        var next = ContextDrawer.Show(this, null, "新决策", compact.Select(r => r.Caption).ToList());
        ContextDrawer.Render(next, all, AdviceAvailability.Ready, compact);
        await Settle(next);
        var nextPanel = GetChildren().OfType<PanelContainer>().Single();
        var nextButton = (Button)nextPanel.FindChild("STS2GuideExpandRowsButton", true, false);
        Require(nextButton.Visible && nextButton.Text == "展开其余 3 项 ▾",
            "New decision must reset drawer to collapsed state.");
        ContextDrawer.Hide(next);
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
    }

    private async Task CheckConfidenceBaselineAndDynamicHeight()
    {
        // 1. AdviceContractReader.ReadConfidence pure contract checks.
        string? ParseConfidence(string json)
        {
            using var doc = JsonDocument.Parse(json);
            return AdviceContractReader.ReadConfidence(doc.RootElement);
        }
        Require(ParseConfidence("""{"confidence":"low"}""") == "low", "Low confidence must parse");
        Require(ParseConfidence("""{"confidence":"medium"}""") == "medium", "Medium confidence must parse");
        Require(ParseConfidence("""{"confidence":"high"}""") == "high", "High confidence must parse");
        Require(ParseConfidence("""{"confidence":"extreme"}""") is null, "Unknown confidence must return null");
        Require(ParseConfidence("""{}""") is null, "Missing confidence must return null");

        // 2. ContextDrawerRowView.FormatDelta deterministic rounding & sign checks.
        Require(ContextDrawerRowView.FormatDelta(53.4, 51.0, false, out var posSign) == "+2.4" && posSign == 1,
            "Positive delta mismatch");
        Require(ContextDrawerRowView.FormatDelta(51.0, 51.0, false, out var zeroSign) == "0.0" && zeroSign == 0,
            "Zero delta mismatch");
        Require(ContextDrawerRowView.FormatDelta(50.2, 51.0, false, out var negSign) == "-0.8" && negSign == -1,
            "Negative delta mismatch");
        Require(ContextDrawerRowView.FormatDelta(50.98, 51.0, false, out var nearNegSign) == "0.0" && nearNegSign == 0,
            "Near-zero negative delta must not format as -0.0");
        Require(ContextDrawerRowView.FormatDelta(51.02, 51.0, false, out var nearPosSign) == "0.0" && nearPosSign == 0,
            "Near-zero positive delta must not format as +0.0");
        Require(ContextDrawerRowView.FormatDelta(51.0, 51.0, true, out _) is null,
            "Baseline row must hide relative delta");
        Require(ContextDrawerRowView.FormatDelta(null, 51.0, false, out _) is null,
            "Missing score must hide relative delta");
        Require(ContextDrawerRowView.FormatDelta(58.0, null, false, out _) is null,
            "Missing baseline must hide relative delta");

        // 3. Viewport width <= 30% & bounds at 1080p and 720p, confidence/Partial status,
        //    3-tier baseline styling, and dynamic height recalculation on ToggleReasons.
        var rows = new[]
        {
            new ContextDrawerRow(
                "[牌] 愚蠢射击 · 75g",
                58.4,
                true,
                new[]
                {
                    "高性价比输出牌，有效补足当前牌组前期伤害。",
                    "费用与当前能量曲线契合，且存在明确协同收益。",
                },
                BaselineScore: 51.0,
                IsBaseline: false
            ),
            new ContextDrawerRow(
                "[遗] 歌弓 · 150g",
                51.0,
                false,
                new[] { "与离开基准评分持平。" },
                BaselineScore: 51.0,
                IsBaseline: false
            ),
            new ContextDrawerRow(
                "[药] 弱效药水 · 50g",
                48.6,
                false,
                new[] { "低于离开基准，建议保留金币。" },
                BaselineScore: 51.0,
                IsBaseline: false
            ),
            new ContextDrawerRow(
                "离开",
                51.0,
                false,
                null,
                BaselineScore: 51.0,
                IsBaseline: true
            ),
            new ContextDrawerRow(
                "[药] 未知药水 · 50g",
                null,
                false,
                null,
                BaselineScore: 51.0,
                IsBaseline: false
            ),
        };

        foreach (var viewport in new[] { new Vector2I(1920, 1080), new Vector2I(1280, 720) })
        {
            GetWindow().Size = viewport;
            var handle = ContextDrawer.Show(
                this,
                null,
                "商店建议",
                rows.Select(row => row.Caption).ToList()
            );
            ContextDrawer.Render(handle, rows, AdviceAvailability.Ready, confidence: "low");
            await Settle(handle);

            var panel = GetNode<PanelContainer>("STS2GuideContextDrawer");
            T Find<T>(string name) where T : Node => (T)panel.FindChild(name, true, false);
            var panelRect = panel.GetGlobalRect();
            Require(panel.Size.X <= viewport.X * 0.30F + 0.5F && panel.Size.X <= 316.5F,
                $"Viewport {viewport.X}x{viewport.Y}: drawer width {panel.Size.X} exceeded 30%/316px budget");
            Require(panelRect.Position.X >= -0.5F && panelRect.End.X <= viewport.X + 0.5F,
                $"Viewport {viewport.X}x{viewport.Y}: drawer escaped horizontal bounds");
            Require(panelRect.Position.Y >= 9F && panelRect.End.Y <= viewport.Y - 9F,
                $"Viewport {viewport.X}x{viewport.Y}: drawer escaped vertical bounds");

            var caption0 = Find<Label>("CandidateCaption0");
            var score0 = Find<Label>("CandidateScore0");
            Require(caption0.GetGlobalRect().End.X <= score0.GetGlobalRect().Position.X + 0.5F,
                $"Viewport {viewport.X}x{viewport.Y}: long shop caption overlapped score");

            // Status bar: Ready + low confidence -> amber warning text.
            var status = Find<Label>("STS2GuideStatusLabel");
            Require(status.Text == "置信度偏低 · 接近平局或含未建模项",
                $"Low confidence status text mismatch: '{status.Text}'");
            var lowColor = status.GetThemeColor("font_color");
            Require(lowColor.R > 0.85F && lowColor.G > 0.65F && lowColor.B < 0.50F,
                $"Low confidence status color must be soft amber, got {lowColor}");

            // Status bar: Partial -> amber partial-coverage text.
            ContextDrawer.Render(handle, rows, AdviceAvailability.Partial, confidence: "medium");
            Require(status.Text == "部分候选暂缺估值", $"Partial status text mismatch: '{status.Text}'");
            var partialColor = status.GetThemeColor("font_color");
            Require(partialColor.R > 0.85F && partialColor.G > 0.65F && partialColor.B < 0.50F,
                $"Partial status color must be soft amber, got {partialColor}");

            // Status bar: Ready + high/medium -> cool neutral suitability message.
            ContextDrawer.Render(handle, rows, AdviceAvailability.Ready, confidence: "high");
            Require(status.Text == "局面适合度 · 非胜率", $"Ready status text mismatch: '{status.Text}'");
            var readyColor = status.GetThemeColor("font_color");
            Require(readyColor.B > readyColor.R, $"Ready status color must be cool neutral, got {readyColor}");

            // 3-tier row hierarchy & relative deltas.
            var marker0 = Find<Label>("CandidateMarker0");
            var delta0 = Find<Label>("CandidateDelta0");
            var delta1 = Find<Label>("CandidateDelta1");
            var delta2 = Find<Label>("CandidateDelta2");
            var delta3 = Find<Label>("CandidateDelta3");
            var delta4 = Find<Label>("CandidateDelta4");
            var row0Style = (StyleBoxFlat)Find<PanelContainer>("CandidateRow0").GetThemeStylebox("panel");
            var row1Style = (StyleBoxFlat)Find<PanelContainer>("CandidateRow1").GetThemeStylebox("panel");
            var row2Style = (StyleBoxFlat)Find<PanelContainer>("CandidateRow2").GetThemeStylebox("panel");
            var caption1Color = Find<Label>("CandidateCaption1").GetThemeColor("font_color");
            var caption2Color = Find<Label>("CandidateCaption2").GetThemeColor("font_color");
            var caption4Color = Find<Label>("CandidateCaption4").GetThemeColor("font_color");

            Require(marker0.Visible && marker0.Text == "★", "Recommended row must show golden star marker");
            Require(row0Style.BgColor.R > row0Style.BgColor.B && row0Style.BorderColor.R > 0.90F,
                "Recommended row must use warm deep gold background and gold border");
            Require(row1Style.BgColor.B > row1Style.BgColor.R && caption1Color.R > 0.85F,
                "Standard row at baseline must use clean navy background and bright text");
            Require(caption2Color.R < caption1Color.R - 0.15F && row2Style.BgColor.A < row1Style.BgColor.A,
                "Below-baseline row must be visually dimmed relative to standard row");
            Require(caption4Color.R < caption1Color.R - 0.20F && Find<Label>("CandidateScore4").Text == "--",
                "Unscored row must show -- with dimmed text");

            Require(delta0.Visible && delta0.Text == "+7.4", $"Row 0 delta mismatch: '{delta0.Text}'");
            Require(delta0.GetThemeColor("font_color").G > delta0.GetThemeColor("font_color").R,
                "Positive delta must use soft teal-green color");
            Require(delta1.Visible && delta1.Text == "0.0", $"Row 1 delta mismatch: '{delta1.Text}'");
            Require(delta2.Visible && delta2.Text == "-2.4", $"Row 2 delta mismatch: '{delta2.Text}'");
            Require(delta2.GetThemeColor("font_color").R > delta2.GetThemeColor("font_color").G,
                "Negative delta must use soft muted coral color");
            Require(!delta3.Visible, "Baseline row (离开) must not show relative delta");
            Require(!delta4.Visible, "Unscored row must not show relative delta");

            // Dynamic height recalculation on ToggleReasons WITHOUT manual Reposition polling!
            await Settle(handle);
            var scroll = Find<ScrollContainer>("STS2GuideContextDrawerScroll");
            var details0 = Find<Button>("CandidateDetails0");
            var reason0 = Find<Label>("CandidateReasons0");
            var lastRow = Find<Control>("CandidateRow4");
            var collapsedHeight = panel.Size.Y;

            details0.EmitSignal(BaseButton.SignalName.Pressed);
            for (var frame = 0; frame < 3; frame++)
                await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);

            var expandedHeight = panel.Size.Y;
            Require(reason0.Visible, "Clicking + button must expand reasons");
            Require(expandedHeight > collapsedHeight + 10F,
                $"ToggleReasons must expand drawer height without Reposition: {collapsedHeight} -> {expandedHeight}");
            Require(panel.GetGlobalRect().End.Y <= viewport.Y - 9F,
                $"Expanded drawer escaped viewport bottom at {viewport.X}x{viewport.Y}");
            Require(lastRow.GetGlobalRect().End.Y <= scroll.GetGlobalRect().End.Y + 1F,
                $"Expanded reasons clipped final row at {viewport.X}x{viewport.Y}");

            // Collapse via +/− button and verify height shrinks back automatically.
            details0.EmitSignal(BaseButton.SignalName.Pressed);
            for (var frame = 0; frame < 3; frame++)
                await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);

            Require(!reason0.Visible, "Clicking − button must collapse reasons");
            Require(MathF.Abs(panel.Size.Y - collapsedHeight) <= 2F,
                $"Collapsing reasons must restore drawer height: expected {collapsedHeight}, got {panel.Size.Y}");

            // Clicking row caption/header also toggles reasons.
            var click = new InputEventMouseButton { ButtonIndex = MouseButton.Left, Pressed = true };
            caption0.EmitSignal(Control.SignalName.GuiInput, click);
            for (var frame = 0; frame < 3; frame++)
                await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
            Require(reason0.Visible && panel.Size.Y > collapsedHeight + 10F,
                "Clicking row header/caption with reasons must toggle open and resize drawer");
            caption0.EmitSignal(Control.SignalName.GuiInput, click);
            for (var frame = 0; frame < 3; frame++)
                await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
            Require(!reason0.Visible && MathF.Abs(panel.Size.Y - collapsedHeight) <= 2F,
                "Clicking row header/caption again must collapse reasons and restore drawer height");

            ContextDrawer.Hide(handle);
            await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
        }
    }

    private async Task CheckDetachedOwnerAndNarrowExpandButton()
    {
        // Detached owner (like NDeckCardSelectScreen.Create / NRestSiteRoom.Create / NEventRoom.Create)
        // must not throw NRE on GetViewport(), and must place cleanly once TreeEntered fires.
        GetWindow().Size = new Vector2I(1280, 720);
        var detached = new Control { Name = "DetachedCreateOwner", Size = new Vector2(1280, 720) };
        var captions = new[] { "打击", "防御", "痛击" };
        var handle = ContextDrawer.Show(detached, null, "移除建议", captions);
        Require(handle.IsValid, "Detached valid owner must still return a live drawer handle");
        ContextDrawer.Render(
            handle,
            captions.Select((c, i) => new ContextDrawerRow(c, 60 - i * 5, i == 0)).ToArray(),
            AdviceAvailability.Ready
        );
        ContextDrawer.Reposition(handle); // Must safely no-op while detached.

        AddChild(detached);
        await Settle(handle);

        var panel = detached.GetNode<PanelContainer>("STS2GuideContextDrawer");
        Require(panel.Size.X <= 1280F * 0.30F + 0.5F && panel.Size.X <= 316.5F,
            $"Deferred TreeEntered drawer width {panel.Size.X} exceeded budget");
        Require(panel.GetGlobalRect().Position.Y >= 9F && panel.GetGlobalRect().End.Y <= 720F - 9F,
            "Deferred TreeEntered drawer escaped vertical viewport bounds");

        // Detaching mid-life must make Reposition a safe no-op (no GetViewport() NRE).
        RemoveChild(detached);
        ContextDrawer.Reposition(handle);
        ContextDrawer.Hide(handle);
        detached.Free();
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);

        // Narrow viewport with compact expand button must clip text and keep <= 30% width.
        GetWindow().Size = new Vector2I(640, 300);
        var all = Enumerable.Range(0, 12)
            .Select(i => new ContextDrawerRow($"特别长的商店候选名称编号 {i}", 75 - i, i == 0))
            .ToList();
        var compact = all.Take(4).ToList();
        var narrowHandle = ContextDrawer.Show(
            this,
            null,
            "商店建议",
            compact.Select(r => r.Caption).ToList()
        );
        ContextDrawer.Render(narrowHandle, all, AdviceAvailability.Ready, compact);
        await Settle(narrowHandle);

        var narrowPanel = GetNode<PanelContainer>("STS2GuideContextDrawer");
        var expandButton = (Button)narrowPanel.FindChild("STS2GuideExpandRowsButton", true, false);
        Require(expandButton.Visible && expandButton.ClipText,
            "Expand rows button must enable ClipText for narrow viewports");
        Require(narrowPanel.Size.X <= 640F * 0.30F + 0.5F,
            $"Narrow compact drawer width {narrowPanel.Size.X} exceeded 30% viewport budget");
        ContextDrawer.Hide(narrowHandle);
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
    }

    private async Task CheckInPlaceBadgeBindingLifecycle()
    {
        GetWindow().Size = new Vector2I(1280, 720);
        var screen = new Control { Name = "MockCardRewardScreen", Size = new Vector2(1280, 720) };
        var cardRow = new Control { Name = "MockCardRow", Size = new Vector2(1280, 720) };
        screen.AddChild(cardRow);
        AddChild(screen);

        var ids = new Dictionary<Control, string>(ReferenceEqualityComparer.Instance);
        Control Holder(string id, float x)
        {
            var holder = new Control { Position = new Vector2(x, 180), Size = new Vector2(180, 260) };
            cardRow.AddChild(holder);
            ids[holder] = id;
            return holder;
        }
        var expected = new[] { "0:ANGER", "1:BASH", "2:CLASH" };
        var scores = new[] { (Score: (double?)78.0, Recommended: true), (61.0, false), (45.0, false) };
        var badges = new InPlaceScoreBadges();
        var deadProbes = 0;

        bool Shows(Control holder, int index)
        {
            if (!GodotObject.IsInstanceValid(holder)) deadProbes++;
            return ids.TryGetValue(holder, out var actual) && actual == expected[index];
        }

        IReadOnlyList<Control> LiveRow()
            => cardRow.GetChildren().OfType<Control>().ToList();

        bool Sync(IReadOnlyList<Control> bound, IReadOnlyList<Control>? live = null, int rows = 4)
        {
            var current = live ?? LiveRow();
            if (!InPlaceBadgeBinding.CanAttach(bound, current, expected.Length, rows,
                InPlaceBadgeBinding.IsLive, Shows))
            {
                badges.Clear();
                return false;
            }
            var targets = Enumerable.Range(0, bound.Count)
                .Select(i => new InPlaceBadgeTarget(bound[i], null, scores[i].Score, scores[i].Recommended))
                .ToList();
            badges.Sync(screen, targets);
            return true;
        }

        List<PanelContainer> VisibleBadges()
        {
            var overlay = screen.FindChild("STS2GuideInPlaceBadges", false, false) as Control;
            if (overlay is null || !GodotObject.IsInstanceValid(overlay) || !overlay.Visible)
                return [];
            return overlay.GetChildren().OfType<PanelContainer>()
                .Where(node => GodotObject.IsInstanceValid(node) && node.Visible)
                .ToList();
        }

        string BadgeText(PanelContainer badge)
            => badge.GetChildren().OfType<Label>().Single().Text;

        var a = Holder("0:ANGER", 120);
        var b = Holder("1:BASH", 420);
        var c = Holder("2:CLASH", 720);
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);

        var bound = new[] { a, b, c };
        Require(Sync(bound), "Verified holders must attach badges");
        var shown = VisibleBadges();
        Require(shown.Count == 3
            && BadgeText(shown[0]) == "★ 78.0"
            && BadgeText(shown[1]) == "61.0"
            && BadgeText(shown[2]) == "45.0",
            "Initial verified sync must paint exact scores on all 3 holders");
        Require(shown[0].GlobalPosition.X < shown[1].GlobalPosition.X
            && shown[1].GlobalPosition.X < shown[2].GlobalPosition.X,
            "Badges must align left-to-right with their bound holders");
        foreach (var badge in shown)
        {
            Require(badge.MouseFilter == MouseFilterEnum.Ignore,
                "In-place badge container must keep MouseFilter.Ignore");
            var label = badge.GetChildren().OfType<Label>().Single();
            Require(label.MouseFilter == MouseFilterEnum.Ignore,
                "In-place badge label must keep MouseFilter.Ignore");
            var style = (StyleBoxFlat)badge.GetThemeStylebox("panel");
            Require(style.ShadowSize >= 4 && style.ShadowColor.A > 0.4F,
                "In-place badge must render a soft dark drop shadow for readability");
            Require(label.HasThemeColorOverride("font_shadow_color")
                && label.HasThemeConstantOverride("shadow_outline_size"),
                "In-place badge label must configure shadow/outline theme overrides");
        }

        Require(!Sync(bound, rows: 2) && VisibleBadges().Count == 0,
            "Missing advice rows must clear badges");
        Require(!InPlaceBadgeBinding.CanAttach(Array.Empty<Control>(), Array.Empty<Control>(), 0, 1,
            InPlaceBadgeBinding.IsLive, Shows), "Empty binding must not attach");
        Require(!Sync(new[] { a, a, c }, new[] { a, a, c }) && VisibleBadges().Count == 0,
            "Duplicate holder must clear badges");
        Require(Sync(bound) && VisibleBadges().Count == 3, "Valid holders must recover badges");

        // 1. Same-count replacement: replace middle holder object in place.
        var replacement = new Control { Position = new Vector2(420, 180), Size = new Vector2(180, 260) };
        ids[replacement] = "1:BASH";
        cardRow.RemoveChild(b);
        cardRow.AddChild(replacement);
        cardRow.MoveChild(replacement, 1);
        Require(!Sync(bound) && VisibleBadges().Count == 0,
            "Same-count holder replacement must clear old badges immediately");
        cardRow.RemoveChild(replacement);
        cardRow.AddChild(b);
        cardRow.MoveChild(b, 1);
        Require(Sync(bound) && VisibleBadges().Count == 3, "Restored original holder must reattach");

        // Same-count replacement: same holder object now shows a different card.
        ids[b] = "1:BLOODLETTING";
        Require(!Sync(bound) && VisibleBadges().Count == 0,
            "Same-count candidate identity change must clear old badges");
        ids[b] = "1:BASH";
        Require(Sync(bound) && VisibleBadges().Count == 3, "Restored candidate identity must reattach");

        // 2. Reroll: all 3 holders replaced, even when rolled card IDs happen to match.
        var r0 = new Control { Position = new Vector2(120, 180), Size = new Vector2(180, 260) };
        var r1 = new Control { Position = new Vector2(420, 180), Size = new Vector2(180, 260) };
        var r2 = new Control { Position = new Vector2(720, 180), Size = new Vector2(180, 260) };
        ids[r0] = "0:ANGER"; ids[r1] = "1:BASH"; ids[r2] = "2:CLASH";
        var rerolled = new[] { r0, r1, r2 };
        foreach (var old in bound) cardRow.RemoveChild(old);
        foreach (var fresh in rerolled) cardRow.AddChild(fresh);
        Require(!Sync(bound) && VisibleBadges().Count == 0,
            "Rerolled holders must clear stale badges even with identical candidate IDs");
        // Re-binding to the verified rerolled holders with fresh scores re-attaches cleanly.
        scores = new[] { (Score: (double?)52.0, Recommended: false), (84.0, true), (39.0, false) };
        Require(Sync(rerolled), "Freshly verified rerolled holders must reattach badges");
        var rerolledShown = VisibleBadges();
        Require(rerolledShown.Count == 3
            && BadgeText(rerolledShown[0]) == "52.0"
            && BadgeText(rerolledShown[1]) == "★ 84.0"
            && BadgeText(rerolledShown[2]) == "39.0",
            "Re-verified rerolled badges must show new scores");

        // 3. Holder reorder: swapping positions in the row must clear badges, never misalign.
        cardRow.MoveChild(r1, 0);
        Require(!Sync(rerolled) && VisibleBadges().Count == 0,
            "Reordered holders must clear badges instead of pinning scores to wrong cards");
        cardRow.MoveChild(r0, 0);
        Require(Sync(rerolled) && VisibleBadges().Count == 3, "Restored holder order must reattach");

        // 4. Detached from scene tree, then re-attached.
        cardRow.RemoveChild(r1);
        Require(!InPlaceBadgeBinding.IsLive(r1) && !Sync(rerolled, new[] { r0, r1, r2 })
            && VisibleBadges().Count == 0,
            "Detached holder must clear badges");
        cardRow.AddChild(r1);
        cardRow.MoveChild(r1, 1);
        Require(Sync(rerolled) && VisibleBadges().Count == 3, "Re-attached holder must recover badges");

        // 5. Freed holder: must clear badges without probing the freed GodotObject.
        r2.Free();
        Require(!InPlaceBadgeBinding.IsLive(r2) && !Sync(rerolled, new[] { r0, r1, r2 })
            && VisibleBadges().Count == 0,
            "Freed holder must clear badges");
        Require(deadProbes == 0, "Identity probe touched a freed holder");
        Require(!InPlaceBadgeBinding.IsLive(null), "Null holder is not live");

        // 6. Hide hides the overlay immediately on the same frame before QueueFree.
        var overlay = screen.FindChild("STS2GuideInPlaceBadges", false, false) as Control;
        Require(overlay is not null && GodotObject.IsInstanceValid(overlay), "Overlay expected");
        badges.Hide();
        Require(!overlay!.Visible && VisibleBadges().Count == 0,
            "Hide must make the badge overlay invisible immediately before deferred free");

        foreach (var node in new[] { a, b, c, replacement })
            node.QueueFree();
        screen.QueueFree();
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
    }

    private sealed record FakeOffer(string Kind, string EntityId, int Cost, bool Stocked, bool EnoughGold);

    private sealed record FakeCard(string CardId, int Upgrades, bool Eligible);

    private async Task CheckKeyedScreenBadgeLifecycle()
    {
        GetWindow().Size = new Vector2I(1280, 720);
        var screen = new Control { Name = "MockKeyedScreen", Size = new Vector2(1280, 720) };
        var clip = new Control { Name = "MockGridClip", Position = new Vector2(80, 80), Size = new Vector2(900, 520) };
        screen.AddChild(clip);
        AddChild(screen);

        Control MakeSlot(float x, float y)
        {
            var slot = new Control { Position = new Vector2(x, y), Size = new Vector2(150, 210) };
            clip.AddChild(slot);
            return slot;
        }

        // --- Merchant sequence + keyed slot verification ---
        var offer0 = new FakeOffer("card", "ANGER", 50, true, true);
        var offer1 = new FakeOffer("relic", "ANCHOR", 150, true, true);
        var offer2 = new FakeOffer("potion", "FIRE_POTION", 50, false, false); // sold out
        var liveOffers = new List<FakeOffer> { offer0, offer1, offer2 };
        var boundOffers = new[] { offer0, offer1, offer2 };
        var snapshots = new Dictionary<FakeOffer, FakeOffer>(ReferenceEqualityComparer.Instance)
        {
            [offer0] = offer0 with { },
            [offer1] = offer1 with { },
            [offer2] = offer2 with { },
        };
        var offerScores = new Dictionary<FakeOffer, (double Score, bool Rec)>(ReferenceEqualityComparer.Instance)
        {
            [offer0] = (71.5, true),
            [offer1] = (55.0, false),
        };

        var slot0 = MakeSlot(100, 120);
        var slot1 = MakeSlot(320, 120);
        var slot2 = MakeSlot(540, 120);
        slot2.Visible = false;
        var slotEntries = new Dictionary<Control, FakeOffer?>(ReferenceEqualityComparer.Instance)
        {
            [slot0] = offer0,
            [slot1] = offer1,
            [slot2] = offer2,
        };
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);

        bool ResolveMerchant(IReadOnlyList<Control> slots, IReadOnlyList<FakeOffer> entries,
            out List<InPlaceBadgeTarget> targets)
        {
            targets = [];
            if (!InPlaceBadgeBinding.SequencesMatch(boundOffers, entries,
                (item, index) => snapshots.TryGetValue(item, out var snap) && item == snap))
            {
                return false;
            }
            return InPlaceBadgeBinding.TryResolveKeyed(
                slots,
                slot => InPlaceBadgeBinding.IsLive(slot),
                slot => slot.IsVisibleInTree(),
                slot => slotEntries.TryGetValue(slot, out var entry) ? entry : null,
                allowNullKey: true,
                checkHiddenKeys: true,
                (slot, entry) =>
                {
                    if (!snapshots.TryGetValue(entry, out var snap) || entry != snap)
                        return (KeyedAnchorCheck.FailClosed, default(InPlaceBadgeTarget));
                    if (!entry.Stocked || !entry.EnoughGold)
                        return (KeyedAnchorCheck.Skip, default(InPlaceBadgeTarget));
                    if (!offerScores.TryGetValue(entry, out var advice))
                        return (KeyedAnchorCheck.FailClosed, default(InPlaceBadgeTarget));
                    return (KeyedAnchorCheck.Emit, new InPlaceBadgeTarget(slot, null, advice.Score, advice.Rec, 50.0));
                },
                out targets);
        }

        var merchantSlots = new[] { slot0, slot1, slot2 };
        Require(ResolveMerchant(merchantSlots, liveOffers, out var merchantTargets) && merchantTargets.Count == 2,
            "Valid merchant slots must emit badges for stocked affordable offers");
        // Merchant reroll / same-count replacement in AllEntries.
        var rerolledOffer = new FakeOffer("card", "BASH", 50, true, true);
        Require(!ResolveMerchant(merchantSlots, new[] { rerolledOffer, offer1, offer2 }, out merchantTargets)
            && merchantTargets.Count == 0,
            "Merchant same-count replacement must fail closed");
        // Merchant reorder in AllEntries.
        Require(!ResolveMerchant(merchantSlots, new[] { offer1, offer0, offer2 }, out merchantTargets)
            && merchantTargets.Count == 0,
            "Merchant entry reorder must fail closed");
        // Hidden sold slot suddenly pointing to an unknown/restocked entry must fail closed.
        slotEntries[slot2] = rerolledOffer;
        Require(!ResolveMerchant(merchantSlots, liveOffers, out merchantTargets) && merchantTargets.Count == 0,
            "Hidden merchant slot replaced with unknown entry must fail closed");
        slotEntries[slot2] = offer2;
        // Price/state mutation on snapshot mismatch must fail closed.
        snapshots[offer0] = offer0 with { Cost = 25 };
        Require(!ResolveMerchant(merchantSlots, liveOffers, out merchantTargets) && merchantTargets.Count == 0,
            "Mutated merchant offer cost must fail closed");
        snapshots[offer0] = offer0 with { };
        // Detached merchant slot must fail closed.
        clip.RemoveChild(slot1);
        Require(!ResolveMerchant(merchantSlots, liveOffers, out merchantTargets) && merchantTargets.Count == 0,
            "Detached merchant slot must fail closed");
        clip.AddChild(slot1);
        Require(ResolveMerchant(merchantSlots, liveOffers, out merchantTargets) && merchantTargets.Count == 2,
            "Re-attached merchant slot must recover");

        // --- Deck-edit virtualized grid verification ---
        var cardA = new FakeCard("STRIKE_IRONCLAD", 0, true);
        var cardB = new FakeCard("BASH", 0, true);
        var cardC = new FakeCard("ASCENDERS_BANE", 0, false);
        var cardSnaps = new Dictionary<FakeCard, (FakeCard Snap, double Score, bool Rec)>(ReferenceEqualityComparer.Instance)
        {
            [cardA] = (cardA with { }, 42.0, false),
            [cardB] = (cardB with { }, 81.0, true),
            [cardC] = (cardC with { }, 0.0, false),
        };
        var h0 = MakeSlot(100, 360);
        var h1 = MakeSlot(320, 360);
        var hHidden = MakeSlot(540, 360);
        hHidden.Visible = false;
        var holderCards = new Dictionary<Control, FakeCard?>(ReferenceEqualityComparer.Instance)
        {
            [h0] = cardA,
            [h1] = cardB,
            [hHidden] = null,
        };
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);

        bool ResolveGrid(IReadOnlyList<Control> holders, out List<InPlaceBadgeTarget> targets)
            => InPlaceBadgeBinding.TryResolveKeyed(
                holders,
                holder => InPlaceBadgeBinding.IsLive(holder),
                holder => holder.IsVisibleInTree(),
                holder => holderCards.TryGetValue(holder, out var card) ? card : null,
                allowNullKey: false,
                checkHiddenKeys: false,
                (holder, card) =>
                {
                    if (!cardSnaps.TryGetValue(card, out var entry) || card != entry.Snap)
                        return (KeyedAnchorCheck.FailClosed, default(InPlaceBadgeTarget));
                    if (!card.Eligible)
                        return (KeyedAnchorCheck.Skip, default(InPlaceBadgeTarget));
                    return (KeyedAnchorCheck.Emit, new InPlaceBadgeTarget(holder, null, entry.Score, entry.Rec));
                },
                out targets);

        Require(ResolveGrid(new[] { h0, h1, hHidden }, out var gridTargets) && gridTargets.Count == 2
            && gridTargets[0].Score == 42.0 && gridTargets[1].Score == 81.0,
            "Valid deck-edit grid must emit badges for visible eligible holders");
        // Scrolling/reordering the virtualized grid keeps each card's own score attached to its holder.
        Require(ResolveGrid(new[] { h1, h0, hHidden }, out gridTargets) && gridTargets.Count == 2
            && ReferenceEquals(gridTargets[0].Anchor, h1) && gridTargets[0].Score == 81.0
            && ReferenceEquals(gridTargets[1].Anchor, h0) && gridTargets[1].Score == 42.0,
            "Deck-edit grid reorder must keep each score bound to its card");
        // Same-count replacement with an unknown card fails closed.
        var unknownCard = new FakeCard("POMMEL_STRIKE", 0, true);
        holderCards[h1] = unknownCard;
        Require(!ResolveGrid(new[] { h0, h1, hHidden }, out gridTargets) && gridTargets.Count == 0,
            "Deck-edit grid with unknown replaced card must fail closed");
        // Visible holder with null CardModel fails closed.
        holderCards[h1] = null;
        Require(!ResolveGrid(new[] { h0, h1, hHidden }, out gridTargets) && gridTargets.Count == 0,
            "Visible deck-edit holder with null model must fail closed");
        holderCards[h1] = cardB;
        // Mutated card upgrade level fails closed.
        cardSnaps[cardB] = (cardB with { Upgrades = 1 }, 81.0, true);
        Require(!ResolveGrid(new[] { h0, h1, hHidden }, out gridTargets) && gridTargets.Count == 0,
            "Deck-edit card upgrade mutation must fail closed");
        cardSnaps[cardB] = (cardB with { }, 81.0, true);
        // Clip control hidden clears real InPlaceScoreBadges immediately.
        var badges = new InPlaceScoreBadges();
        Require(ResolveGrid(new[] { h0, h1, hHidden }, out gridTargets) && gridTargets.Count == 2,
            "Deck-edit grid must recover after state restores");
        badges.Sync(screen, gridTargets, clip);
        var overlay = screen.FindChild("STS2GuideInPlaceBadges", false, false) as Control;
        Require(overlay is not null
            && overlay.GetChildren().OfType<PanelContainer>().Count(node => node.Visible) == 2,
            "Deck-edit badges must render within visible clip control");
        clip.Visible = false;
        badges.Sync(screen, gridTargets, clip);
        Require(overlay!.GetChildren().OfType<PanelContainer>().All(node => !node.Visible),
            "Hidden clip control must clear all deck-edit badges");
        // Freed holder fails closed before any probe.
        hHidden.Free();
        Require(!ResolveGrid(new[] { h0, h1, hHidden }, out gridTargets) && gridTargets.Count == 0,
            "Freed deck-edit holder must fail closed");

        badges.Hide();
        screen.QueueFree();
        await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new Exception(message);
    }

    private async Task SavePreview(string path)
    {
        GetWindow().Size = new Vector2I(1280, 720);
        var names = new[] { "剑柄打击", "上勾拳", "愤怒", "跳过" };
        var handle = ContextDrawer.Show(this, null, "选牌建议", names);
        ContextDrawer.Render(handle, new[] {
            new ContextDrawerRow(names[0], 68, true, new[] { "当前牌组需要额外过牌。", "低费攻击有助于补足当前输出。" }),
            new ContextDrawerRow(names[1], 56, false, new[] { "提供虚弱与易伤效果。" }),
            new ContextDrawerRow(names[2], 47, false), new ContextDrawerRow(names[3], 42, false),
        });
        await Settle(handle);
        var panel = GetNode<PanelContainer>("STS2GuideContextDrawer");
        ((Button)panel.FindChild("CandidateDetails0", true, false)).EmitSignal(BaseButton.SignalName.Pressed);
        await Settle(handle);
        await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
        var image = GetViewport().GetTexture().GetImage();
        Require(image is not null && !image.IsEmpty(), "Preview renderer returned no image");
        var area = new Rect2I(0, Math.Max(0, (int)panel.Position.Y - 24),
            (int)panel.Size.X + 70, (int)panel.Size.Y + 48);
        Require(image!.GetRegion(area).SavePng(path) == Error.Ok, "Cannot save preview");
        GD.Print("DRAWER_PREVIEW_PASS (fixture, not a game screenshot)");
        ContextDrawer.Hide(handle);
    }
}
