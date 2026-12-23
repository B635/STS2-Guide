using Godot;

namespace STS2Guide.ReadOnlyExporter;

internal readonly record struct ContextDrawerHandle(long Value)
{
    internal bool IsValid => Value > 0;
}

/// <summary>
/// Shared read-only presentation shell for every STS2 Guide decision.
/// Decision-specific observers own validation and parsing; this class only
/// owns layout, rows, viewport placement, and the collapse interaction.
/// </summary>
internal static class ContextDrawer
{
    private const float MinWidth = 160F;
    private const float MaxWidth = 316F;
    private const float ViewportRatio = 0.21F;
    private const float MaxViewportCoverage = 0.3F;
    private const float RowHeight = 30F;
    private const float HeaderHeight = 34F;
    private const float StatusHeight = 20F;
    private const float RouteModeHeight = 34F;
    private const float EdgeMargin = 10F;
    private const float ToggleWidth = 30F;
    private const float ToggleHeight = 48F;
    private const float ToggleOverlap = 2F;
    private const double SlideDuration = 0.22;
    private static readonly Color StatusNeutral = new(0.64F, 0.74F, 0.86F);
    private static readonly Color StatusAmber = new(0.96F, 0.78F, 0.36F);
    private static readonly Color StatusWarning = new(0.88F, 0.64F, 0.56F);
    private static readonly object Gate = new();

    private static Control? _owner;
    private static Control? _anchor;
    private static PanelContainer? _panel;
    private static VBoxContainer? _column;
    private static VBoxContainer? _rowColumn;
    private static ScrollContainer? _scroll;
    private static Button? _toggle;
    private static Button? _expandRowsButton;
    private static Tween? _slideTween;
    private static List<ContextDrawerRowView> _rows = [];
    private static IReadOnlyList<ContextDrawerRow> _fullRows = [];
    private static IReadOnlyList<ContextDrawerRow>? _collapsedRows;
    private static bool _showAllRows;
    private static AdviceAvailability _lastAvailability = AdviceAvailability.Waiting;
    private static string? _lastConfidence;
    private static long _rowGeneration;
    private static int _expandedRow = -1;
    private static Label? _statusLabel;
    private static Dictionary<string, Button> _routeModeButtons = new(
        StringComparer.Ordinal
    );
    private static Func<string, bool>? _routeModeChanged;
    private static string? _routeMode;
    private static bool _collapsed;
    private static bool _sliding;
    private static long _nextHandle;
    private static ContextDrawerHandle _activeHandle;
    private static Control? _treeEnteredOwner;
    private static Action? _treeEnteredCallback;

    internal static bool IsVisible(ContextDrawerHandle handle)
    {
        lock (Gate)
        {
            return handle.IsValid
                && handle == _activeHandle
                && _owner is not null
                && _panel is not null
                && GodotObject.IsInstanceValid(_owner)
                && GodotObject.IsInstanceValid(_panel);
        }
    }

    internal static ContextDrawerHandle Show(
        Control owner,
        Control? anchor,
        string title,
        IReadOnlyList<string> captions,
        string? routeMode = null,
        Func<string, bool>? routeModeChanged = null)
    {
        lock (Gate)
        {
            HideInternal();
            if (!GodotObject.IsInstanceValid(owner) || captions.Count == 0)
            {
                return default;
            }
            if ((routeMode is null) != (routeModeChanged is null)
                || (routeMode is not null
                    && !GuideRouteModes.IsValid(routeMode)))
            {
                return default;
            }
            try
            {
                _activeHandle = new ContextDrawerHandle(
                    Interlocked.Increment(ref _nextHandle)
                );
                _owner = owner;
                _anchor = anchor;
                _routeMode = routeMode;
                _routeModeChanged = routeModeChanged;
                _panel = BuildPanel(
                    title,
                    captions,
                    routeMode
                );
                owner.AddChild(_panel);
                _toggle = BuildToggleButton();
                owner.AddChild(_toggle);
                _collapsed = false;
                if (IsValid())
                {
                    PlaceInternal();
                }
                else
                {
                    AttachPendingTreeEntered(owner, _activeHandle);
                    ScheduleDeferredReposition(_activeHandle);
                }
                return _activeHandle;
            }
            catch
            {
                // Show is transactional: callers either receive a live handle
                // or no drawer state/nodes survive the failed construction.
                HideInternal();
                throw;
            }
        }
    }

    internal static void Render(
        ContextDrawerHandle handle,
        IReadOnlyList<ContextDrawerRow> rows,
        AdviceAvailability availability = AdviceAvailability.Ready,
        IReadOnlyList<ContextDrawerRow>? collapsedRows = null,
        string? confidence = null)
    {
        lock (Gate)
        {
            if (!handle.IsValid || handle != _activeHandle || _rowColumn is null)
            {
                return;
            }
            _fullRows = rows;
            _collapsedRows = collapsedRows is not null && collapsedRows.Count < rows.Count
                ? collapsedRows
                : null;
            if (_collapsedRows is null)
                _showAllRows = false;
            _lastAvailability = availability;
            _lastConfidence = confidence;
            RenderActiveRows();
        }
    }

    private static void RenderActiveRows()
    {
        if (_rowColumn is null)
            return;
        var rows = _collapsedRows is not null && !_showAllRows
            ? _collapsedRows
            : _fullRows;
        var rebuilt = _rows.Count != rows.Count;
        if (rebuilt)
        {
            RebuildRows(_rowColumn, rows.Select(row => row.Caption).ToList());
        }
        else if (_expandedRow >= 0 && _rows[_expandedRow].Caption != rows[_expandedRow].Caption)
        {
            _expandedRow = -1;
        }
        UpdateStatusLabel();
        for (var index = 0; index < rows.Count; index++)
        {
            var row = rows[index];
            _rows[index].Render(row, index == _expandedRow);
        }
        if (_expandedRow >= 0 && !_rows[_expandedRow].HasReasons)
            _expandedRow = -1;

        UpdateExpandRowsButton();
        PlaceInternal();
    }

    private static void UpdateStatusLabel()
    {
        if (_statusLabel is null || !GodotObject.IsInstanceValid(_statusLabel))
            return;
        string text;
        Color color;
        if (_lastAvailability == AdviceAvailability.Ready
            && string.Equals(_lastConfidence, "low", StringComparison.Ordinal))
        {
            text = "置信度偏低 · 接近平局或含未建模项";
            color = StatusAmber;
        }
        else if (_lastAvailability == AdviceAvailability.Partial)
        {
            text = AdviceAvailabilityText.Message(AdviceAvailability.Partial);
            color = StatusAmber;
        }
        else if (_lastAvailability == AdviceAvailability.Ready)
        {
            text = "局面适合度 · 非胜率";
            color = StatusNeutral;
        }
        else if (_lastAvailability == AdviceAvailability.Waiting)
        {
            text = AdviceAvailabilityText.Message(AdviceAvailability.Waiting);
            color = StatusNeutral;
        }
        else
        {
            text = AdviceAvailabilityText.Message(_lastAvailability);
            color = StatusWarning;
        }
        _statusLabel.Text = text;
        _statusLabel.AddThemeColorOverride("font_color", color);
    }

    private static void UpdateExpandRowsButton()
    {
        if (_expandRowsButton is null || !GodotObject.IsInstanceValid(_expandRowsButton))
            return;
        var shouldShow = _collapsedRows is not null && _fullRows.Count > _collapsedRows.Count;
        _expandRowsButton.Visible = shouldShow;
        if (shouldShow)
        {
            var hiddenCount = _fullRows.Count - _collapsedRows!.Count;
            var label = _showAllRows
                ? "收起 ▴"
                : $"展开其余 {hiddenCount} 项 ▾";
            _expandRowsButton.Text = label;
            _expandRowsButton.TooltipText = label;
        }
    }

    private static void ToggleAllRows(ContextDrawerHandle handle)
    {
        lock (Gate)
        {
            if (handle != _activeHandle || !IsValid() || _collapsedRows is null)
                return;
            _showAllRows = !_showAllRows;
            _expandedRow = -1;
            RenderActiveRows();
            ScheduleDeferredReposition(handle);
        }
    }

    private static void ToggleReasons(ContextDrawerHandle handle, long generation, int index)
    {
        lock (Gate)
        {
            if (handle != _activeHandle || generation != _rowGeneration
                || !IsValid() || index < 0 || index >= _rows.Count
                || !_rows[index].HasReasons)
                return;
            _expandedRow = _expandedRow == index ? -1 : index;
            for (var i = 0; i < _rows.Count; i++)
                _rows[i].SetExpanded(i == _expandedRow);
            PlaceInternal();
            ScheduleDeferredReposition(handle);
        }
    }

    private static void ScheduleDeferredReposition(ContextDrawerHandle handle)
    {
        Callable.From(() => RunDeferredSafely(() =>
        {
            Reposition(handle);
            Callable.From(() => RunDeferredSafely(() => Reposition(handle))).CallDeferred();
        })).CallDeferred();
    }

    private static void RunDeferredSafely(Action action)
    {
        try
        {
            action();
        }
        catch
        {
            // Deferred layout callbacks must never escape into Godot's frame
            // loop when an owning screen exits or is disposed mid-frame.
        }
    }

    private static void AttachPendingTreeEntered(Control owner, ContextDrawerHandle handle)
    {
        DetachPendingTreeEntered();
        _treeEnteredOwner = owner;
        _treeEnteredCallback = () => RunDeferredSafely(() =>
        {
            var matched = false;
            lock (Gate)
            {
                if (handle == _activeHandle)
                {
                    DetachPendingTreeEntered();
                    matched = true;
                    if (IsValid())
                    {
                        PlaceInternal();
                    }
                }
            }
            if (matched)
            {
                ScheduleDeferredReposition(handle);
            }
        });
        owner.TreeEntered += _treeEnteredCallback;
    }

    private static void DetachPendingTreeEntered()
    {
        if (_treeEnteredOwner is not null && _treeEnteredCallback is not null)
        {
            if (GodotObject.IsInstanceValid(_treeEnteredOwner))
            {
                _treeEnteredOwner.TreeEntered -= _treeEnteredCallback;
            }
        }
        _treeEnteredOwner = null;
        _treeEnteredCallback = null;
    }

    internal static void Reposition(ContextDrawerHandle handle)
    {
        lock (Gate)
        {
            if (handle == _activeHandle && IsValid())
            {
                PlaceInternal();
            }
        }
    }

    internal static void SetRouteMode(
        ContextDrawerHandle handle,
        string routeMode)
    {
        lock (Gate)
        {
            if (handle != _activeHandle
                || !GuideRouteModes.IsValid(routeMode)
                || _routeModeChanged is null)
            {
                return;
            }
            _routeMode = routeMode;
            RenderRouteModeButtons();
        }
    }

    internal static void Hide(ContextDrawerHandle handle)
    {
        lock (Gate)
        {
            if (handle == _activeHandle)
            {
                HideInternal();
            }
        }
    }

    private static PanelContainer BuildPanel(
        string title,
        IReadOnlyList<string> captions,
        string? routeMode)
    {
        var panel = new PanelContainer
        {
            Name = "STS2GuideContextDrawer",
            MouseFilter = Control.MouseFilterEnum.Ignore,
            CustomMinimumSize = new Vector2(MinWidth, 0F),
            ZIndex = 100,
        };
        panel.AddThemeStyleboxOverride("panel", new StyleBoxFlat
        {
            BgColor = new Color(0.025F, 0.038F, 0.062F, 0.88F),
            BorderColor = new Color(0.35F, 0.50F, 0.66F, 0.88F),
            CornerRadiusTopLeft = 12,
            CornerRadiusTopRight = 12,
            CornerRadiusBottomLeft = 12,
            CornerRadiusBottomRight = 12,
            BorderWidthLeft = 0,
            BorderWidthTop = 2,
            BorderWidthRight = 2,
            BorderWidthBottom = 2,
            ContentMarginLeft = 10,
            ContentMarginTop = 9,
            ContentMarginRight = 10,
            ContentMarginBottom = 9,
        });

        var column = new VBoxContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
        };
        column.AddThemeConstantOverride("separation", 4);
        _column = column;
        panel.AddChild(column);

        var heading = new Label
        {
            Text = title,
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            HorizontalAlignment = HorizontalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            CustomMinimumSize = new Vector2(0F, HeaderHeight - 8F),
        };
        heading.AddThemeFontSizeOverride("font_size", 17);
        heading.AddThemeColorOverride(
            "font_color",
            new Color(0.82F, 0.90F, 1F)
        );
        column.AddChild(heading);

        _statusLabel = new Label
        {
            Name = "STS2GuideStatusLabel",
            Text = AdviceAvailabilityText.Message(AdviceAvailability.Waiting),
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            HorizontalAlignment = HorizontalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            CustomMinimumSize = new Vector2(0F, StatusHeight),
        };
        _statusLabel.AddThemeFontSizeOverride("font_size", 13);
        _statusLabel.AddThemeColorOverride("font_color", StatusNeutral);
        column.AddChild(_statusLabel);

        if (routeMode is not null)
        {
            var modeRow = new HBoxContainer
            {
                Name = "STS2GuideRouteModes",
                MouseFilter = Control.MouseFilterEnum.Ignore,
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
                CustomMinimumSize = new Vector2(0F, RouteModeHeight),
            };
            modeRow.AddThemeConstantOverride("separation", 4);
            column.AddChild(modeRow);
            _routeModeButtons = new Dictionary<string, Button>(
                StringComparer.Ordinal
            );
            AddRouteModeButton(
                modeRow,
                GuideRouteModes.Balanced,
                "智能均衡"
            );
            AddRouteModeButton(
                modeRow,
                GuideRouteModes.Survival,
                "稳健生存"
            );
            AddRouteModeButton(
                modeRow,
                GuideRouteModes.Growth,
                "激进成长"
            );
            RenderRouteModeButtons();
        }

        var scroll = new ScrollContainer
        {
            Name = "STS2GuideContextDrawerScroll",
            MouseFilter = Control.MouseFilterEnum.Stop,
            HorizontalScrollMode = ScrollContainer.ScrollMode.Disabled,
            VerticalScrollMode = ScrollContainer.ScrollMode.Auto,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0F, RowHeight),
        };
        column.AddChild(scroll);
        _scroll = scroll;
        var rowColumn = new VBoxContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        rowColumn.AddThemeConstantOverride("separation", 4);
        _rowColumn = rowColumn;
        scroll.AddChild(rowColumn);

        RebuildRows(rowColumn, captions);

        var expandHandle = _activeHandle;
        var expandButton = new Button
        {
            Name = "STS2GuideExpandRowsButton",
            Text = "",
            Flat = false,
            Visible = false,
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            MouseFilter = Control.MouseFilterEnum.Stop,
            FocusMode = Control.FocusModeEnum.None,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0F, 26F),
        };
        expandButton.AddThemeFontSizeOverride("font_size", 13);
        expandButton.AddThemeColorOverride("font_color", new Color(0.78F, 0.88F, 0.98F));
        expandButton.AddThemeColorOverride("font_hover_color", new Color(1F, 0.84F, 0.38F));
        expandButton.AddThemeColorOverride("font_pressed_color", new Color(1F, 0.78F, 0.24F));
        expandButton.AddThemeStyleboxOverride(
            "normal",
            BuildActionButtonStyle(new Color(0.08F, 0.12F, 0.18F, 0.48F), new Color(0.32F, 0.46F, 0.64F, 0.38F))
        );
        expandButton.AddThemeStyleboxOverride(
            "hover",
            BuildActionButtonStyle(new Color(0.14F, 0.21F, 0.31F, 0.86F), new Color(0.58F, 0.76F, 0.96F, 0.72F))
        );
        expandButton.AddThemeStyleboxOverride(
            "pressed",
            BuildActionButtonStyle(new Color(0.20F, 0.26F, 0.36F, 0.95F), new Color(1F, 0.80F, 0.32F, 0.88F))
        );
        expandButton.Pressed += () => ToggleAllRows(expandHandle);
        column.AddChild(expandButton);
        _expandRowsButton = expandButton;

        return panel;
    }

    private static void RebuildRows(VBoxContainer rowColumn, IReadOnlyList<string> captions)
    {
        foreach (var row in _rows)
        {
            if (GodotObject.IsInstanceValid(row.Node))
            {
                if (row.Node.GetParent() == rowColumn)
                    rowColumn.RemoveChild(row.Node);
                row.Node.QueueFree();
            }
        }
        _rows.Clear();
        _expandedRow = -1;
        var generation = ++_rowGeneration;
        if (_scroll is not null && GodotObject.IsInstanceValid(_scroll))
            _scroll.ScrollVertical = 0;
        var handle = _activeHandle;
        for (var index = 0; index < captions.Count; index++)
        {
            var capturedIndex = index;
            var row = new ContextDrawerRowView(index, captions[index],
                () => ToggleReasons(handle, generation, capturedIndex));
            rowColumn.AddChild(row.Node);
            _rows.Add(row);
        }
    }

    private static void AddRouteModeButton(
        HBoxContainer row,
        string routeMode,
        string caption)
    {
        var button = new Button
        {
            Name = "STS2GuideRouteMode_" + routeMode,
            Text = routeMode switch
            {
                GuideRouteModes.Balanced => "均衡",
                GuideRouteModes.Survival => "生存",
                _ => "成长",
            },
            TooltipText = caption,
            ClipText = true,
            MouseFilter = Control.MouseFilterEnum.Stop,
            FocusMode = Control.FocusModeEnum.None,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(0F, RouteModeHeight - 4F),
        };
        button.AddThemeFontSizeOverride("font_size", 13);
        button.AddThemeColorOverride("font_disabled_color", new Color(1F, 0.80F, 0.28F));
        button.AddThemeColorOverride("font_hover_color", new Color(0.96F, 0.98F, 1F));
        button.AddThemeStyleboxOverride(
            "normal",
            BuildActionButtonStyle(new Color(0.08F, 0.12F, 0.18F, 0.65F), new Color(0.30F, 0.42F, 0.56F, 0.45F))
        );
        button.AddThemeStyleboxOverride(
            "hover",
            BuildActionButtonStyle(new Color(0.14F, 0.20F, 0.30F, 0.88F), new Color(0.55F, 0.72F, 0.92F, 0.72F))
        );
        button.AddThemeStyleboxOverride(
            "pressed",
            BuildActionButtonStyle(new Color(0.18F, 0.24F, 0.35F, 0.96F), new Color(0.85F, 0.72F, 0.36F, 0.85F))
        );
        button.AddThemeStyleboxOverride(
            "disabled",
            BuildActionButtonStyle(new Color(0.20F, 0.15F, 0.06F, 0.90F), new Color(1F, 0.78F, 0.24F, 0.92F))
        );
        var handle = _activeHandle;
        button.Pressed += () => RouteModePressed(handle, routeMode);
        row.AddChild(button);
        _routeModeButtons[routeMode] = button;
    }

    private static void RouteModePressed(ContextDrawerHandle source, string requestedMode)
    {
        Func<string, bool>? callback;
        ContextDrawerHandle handle;
        lock (Gate)
        {
            if (source != _activeHandle || !IsValid()
                || _routeModeChanged is null
                || !GuideRouteModes.IsValid(requestedMode)
                || _routeMode == requestedMode)
            {
                return;
            }
            callback = _routeModeChanged;
            handle = _activeHandle;
        }

        var committed = false;
        try
        {
            committed = callback!(requestedMode);
        }
        catch
        {
            committed = false;
        }
        lock (Gate)
        {
            if (committed && handle == _activeHandle)
            {
                _routeMode = requestedMode;
                RenderRouteModeButtons();
            }
        }
    }

    private static void RenderRouteModeButtons()
    {
        foreach (var pair in _routeModeButtons)
        {
            if (!GodotObject.IsInstanceValid(pair.Value))
            {
                continue;
            }
            var selected = pair.Key == _routeMode;
            pair.Value.Disabled = selected;
            pair.Value.AddThemeColorOverride(
                "font_color",
                selected
                    ? new Color(1F, 0.78F, 0.24F)
                    : new Color(0.82F, 0.88F, 0.96F)
            );
        }
    }

    private static Button BuildToggleButton()
    {
        var button = new Button
        {
            Name = "STS2GuideContextDrawerToggle",
            Text = "‹",
            TooltipText = "收起建议",
            MouseFilter = Control.MouseFilterEnum.Stop,
            FocusMode = Control.FocusModeEnum.None,
            CustomMinimumSize = new Vector2(ToggleWidth, ToggleHeight),
            Size = new Vector2(ToggleWidth, ToggleHeight),
            ZIndex = 101,
        };
        button.AddThemeFontSizeOverride("font_size", 26);
        button.AddThemeColorOverride(
            "font_color",
            new Color(0.82F, 0.9F, 1F)
        );
        button.AddThemeColorOverride(
            "font_hover_color",
            new Color(1F, 0.82F, 0.36F)
        );
        button.AddThemeStyleboxOverride(
            "normal",
            BuildToggleStyle(new Color(0.025F, 0.035F, 0.055F, 0.84F))
        );
        button.AddThemeStyleboxOverride(
            "hover",
            BuildToggleStyle(new Color(0.08F, 0.12F, 0.18F, 0.94F))
        );
        button.AddThemeStyleboxOverride(
            "pressed",
            BuildToggleStyle(new Color(0.12F, 0.16F, 0.23F, 0.98F))
        );
        button.Pressed += Toggle;
        return button;
    }

    private static StyleBoxFlat BuildToggleStyle(Color background)
    {
        return new StyleBoxFlat
        {
            BgColor = background,
            BorderColor = new Color(0.35F, 0.50F, 0.66F, 0.88F),
            BorderWidthLeft = 0,
            BorderWidthTop = 2,
            BorderWidthRight = 2,
            BorderWidthBottom = 2,
            CornerRadiusTopRight = 10,
            CornerRadiusBottomRight = 10,
        };
    }

    private static StyleBoxFlat BuildActionButtonStyle(Color background, Color border)
        => new()
        {
            BgColor = background,
            BorderColor = border,
            BorderWidthLeft = 1,
            BorderWidthTop = 1,
            BorderWidthRight = 1,
            BorderWidthBottom = 1,
            CornerRadiusTopLeft = 5,
            CornerRadiusTopRight = 5,
            CornerRadiusBottomLeft = 5,
            CornerRadiusBottomRight = 5,
            ContentMarginLeft = 6,
            ContentMarginRight = 6,
            ContentMarginTop = 3,
            ContentMarginBottom = 3,
        };

    private static void Toggle()
    {
        lock (Gate)
        {
            if (!IsValid())
            {
                return;
            }
            _collapsed = !_collapsed;
            _toggle!.Text = _collapsed ? "›" : "‹";
            _toggle.TooltipText = _collapsed ? "展开建议" : "收起建议";
            PlaceInternal(animate: true);
        }
    }

    private static void PlaceInternal(bool animate = false)
    {
        if (!IsValid() || (_sliding && !animate))
        {
            return;
        }
        var viewport = _owner!.GetViewport().GetVisibleRect();
        var maximumWidth = Math.Max(
            MinWidth,
            Math.Min(MaxWidth, viewport.Size.X * MaxViewportCoverage)
        );
        var contentWidth = _panel!.GetCombinedMinimumSize().X;
        var width = Math.Clamp(
            Math.Max(viewport.Size.X * ViewportRatio, contentWidth),
            MinWidth,
            maximumWidth
        );
        // A ScrollContainer deliberately excludes its content from its minimum
        // height. Substitute the rows' measured height, retaining actual theme
        // margins, font metrics and both VBox separations. Do not use the panel's
        // own minimum here: it includes our previous viewport-clamped height.
        var contentHeight = _column!.GetCombinedMinimumSize().Y
            - _scroll!.GetCombinedMinimumSize().Y
            + Math.Max(_scroll.GetCombinedMinimumSize().Y, _rowColumn!.GetCombinedMinimumSize().Y)
            + _panel.GetThemeStylebox("panel").GetMinimumSize().Y;
        var height = Math.Min(
            Math.Max(1F, contentHeight),
            AvailableHeight(viewport)
        );
        _panel.CustomMinimumSize = new Vector2(MinWidth, height);
        _panel.Size = new Vector2(width, height);
        var y = viewport.Position.Y + (viewport.Size.Y - height) / 2F;
        if (_anchor is not null
            && GodotObject.IsInstanceValid(_anchor)
            && _anchor.IsInsideTree())
        {
            y = _anchor.GetGlobalRect().GetCenter().Y - height / 2F;
        }
        y = Math.Clamp(
            y,
            viewport.Position.Y + EdgeMargin,
            Math.Max(
                viewport.Position.Y + EdgeMargin,
                viewport.End.Y - height - EdgeMargin
            )
        );
        var expandedX = viewport.Position.X;
        var x = _collapsed ? expandedX - width : expandedX;
        var panelTarget = new Vector2(x, y);
        var toggleTarget = new Vector2(
            x + width - ToggleOverlap,
            y + (height - ToggleHeight) / 2F
        );
        if (!animate)
        {
            _panel.GlobalPosition = panelTarget;
            _toggle!.GlobalPosition = toggleTarget;
            return;
        }
        StopTween();
        _sliding = true;
        _slideTween = _owner.CreateTween();
        _slideTween.SetParallel();
        _slideTween.SetTrans(Tween.TransitionType.Cubic);
        _slideTween.SetEase(Tween.EaseType.Out);
        _slideTween.TweenProperty(
            _panel,
            "global_position",
            panelTarget,
            SlideDuration
        );
        _slideTween.TweenProperty(
            _toggle,
            "global_position",
            toggleTarget,
            SlideDuration
        );
        _slideTween.Finished += FinishTween;
    }

    private static bool IsValid()
    {
        return _owner is not null
            && _panel is not null
            && _toggle is not null
            && GodotObject.IsInstanceValid(_owner)
            && _owner.IsInsideTree()
            && _owner.GetViewport() is not null
            && GodotObject.IsInstanceValid(_panel)
            && GodotObject.IsInstanceValid(_toggle);
    }

    private static float AvailableHeight(Rect2 viewport)
    {
        return Math.Max(1F, viewport.Size.Y - EdgeMargin * 2F);
    }

    private static void StopTween()
    {
        if (_slideTween is not null && GodotObject.IsInstanceValid(_slideTween))
        {
            _slideTween.Finished -= FinishTween;
            _slideTween.Kill();
        }
        _slideTween = null;
        _sliding = false;
    }

    private static void FinishTween()
    {
        lock (Gate)
        {
            if (_slideTween is not null
                && GodotObject.IsInstanceValid(_slideTween))
            {
                _slideTween.Finished -= FinishTween;
            }
            _slideTween = null;
            _sliding = false;
            PlaceInternal();
        }
    }

    private static void HideInternal()
    {
        DetachPendingTreeEntered();
        StopTween();
        if (_toggle is not null && GodotObject.IsInstanceValid(_toggle))
        {
            _toggle.Pressed -= Toggle;
            _toggle.QueueFree();
        }
        if (_panel is not null && GodotObject.IsInstanceValid(_panel))
        {
            _panel.QueueFree();
        }
        _owner = null;
        _anchor = null;
        _panel = null;
        _column = null;
        _rowColumn = null;
        _scroll = null;
        _toggle = null;
        _expandRowsButton = null;
        _rows = [];
        _fullRows = [];
        _collapsedRows = null;
        _showAllRows = false;
        _lastAvailability = AdviceAvailability.Waiting;
        _lastConfidence = null;
        _rowGeneration++;
        _expandedRow = -1;
        _routeModeButtons = new Dictionary<string, Button>(
            StringComparer.Ordinal
        );
        _routeModeChanged = null;
        _statusLabel = null;
        _routeMode = null;
        _collapsed = false;
        _sliding = false;
        _activeHandle = default;
    }
}
