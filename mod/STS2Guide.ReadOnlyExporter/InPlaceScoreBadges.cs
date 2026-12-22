using Godot;

namespace STS2Guide.ReadOnlyExporter;

internal readonly record struct InPlaceBadgeTarget(
    Control Anchor,
    Control? Hitbox,
    double? Score,
    bool Recommended,
    double? BaselineScore = null
);

/// <summary>
/// Screen-level read-only badge overlay. Attaches one passive Control to the
/// decision screen and never mutates game card/slot subtrees.
/// </summary>
internal sealed class InPlaceScoreBadges
{
    private const int OverlayZIndex = 95;
    private Control? _owner;
    private Control? _overlay;
    private readonly List<BadgeView> _pool = [];

    internal void Sync(
        Control owner,
        IReadOnlyList<InPlaceBadgeTarget> targets,
        Control? clipControl = null)
    {
        if (!GodotObject.IsInstanceValid(owner) || !owner.IsInsideTree())
        {
            Hide();
            return;
        }
        EnsureOverlay(owner);
        if (_overlay is null || !GodotObject.IsInstanceValid(_overlay))
            return;

        if (targets.Count == 0)
        {
            Clear();
            return;
        }

        var viewport = owner.GetViewport();
        if (viewport is null)
        {
            Clear();
            return;
        }
        var viewportRect = ToBadgeRect(viewport.GetVisibleRect());
        var clipRect = viewportRect;
        if (clipControl is not null)
        {
            if (!GodotObject.IsInstanceValid(clipControl)
                || !clipControl.IsInsideTree()
                || !clipControl.IsVisibleInTree())
            {
                Clear();
                return;
            }
            clipRect = InPlaceBadgeLayout.Intersect(
                viewportRect,
                ToBadgeRect(clipControl.GetGlobalRect())
            );
            if (clipRect.Width <= 1F || clipRect.Height <= 1F)
            {
                Clear();
                return;
            }
        }

        var used = 0;
        for (var index = 0; index < targets.Count; index++)
        {
            var target = targets[index];
            if (target.Anchor is null
                || !GodotObject.IsInstanceValid(target.Anchor)
                || !target.Anchor.IsInsideTree()
                || !target.Anchor.IsVisibleInTree())
            {
                continue;
            }

            var targetRect = ResolveTargetRect(target.Anchor, target.Hitbox);
            if (targetRect.Width <= 1F || targetRect.Height <= 1F)
                continue;

            var badge = AcquireBadge(used);
            var spec = InPlaceBadgeLayout.Format(
                target.Score,
                target.Recommended,
                target.BaselineScore
            );
            badge.Apply(spec);
            var badgeSize = badge.Node.GetCombinedMinimumSize();
            var placement = InPlaceBadgeLayout.PlaceTopRight(
                targetRect,
                badgeSize.X,
                badgeSize.Y,
                clipRect
            );
            if (!placement.Visible)
            {
                badge.Node.Visible = false;
                continue;
            }

            badge.Node.Size = badgeSize;
            badge.Node.GlobalPosition = new Vector2(placement.X, placement.Y);
            badge.Node.Visible = true;
            used++;
        }

        for (var index = used; index < _pool.Count; index++)
        {
            if (GodotObject.IsInstanceValid(_pool[index].Node))
                _pool[index].Node.Visible = false;
        }
    }

    internal void Clear()
    {
        foreach (var badge in _pool)
        {
            if (GodotObject.IsInstanceValid(badge.Node))
                badge.Node.Visible = false;
        }
    }

    internal void Hide()
    {
        if (_overlay is not null && GodotObject.IsInstanceValid(_overlay))
        {
            _overlay.Visible = false;
            _overlay.QueueFree();
        }
        _overlay = null;
        _owner = null;
        _pool.Clear();
    }

    private void EnsureOverlay(Control owner)
    {
        if (ReferenceEquals(_owner, owner)
            && _overlay is not null
            && GodotObject.IsInstanceValid(_overlay)
            && _overlay.IsInsideTree()
            && ReferenceEquals(_overlay.GetParent(), owner))
        {
            _overlay.Visible = true;
            return;
        }

        Hide();
        var overlay = new Control
        {
            Name = "STS2GuideInPlaceBadges",
            MouseFilter = Control.MouseFilterEnum.Ignore,
            ZIndex = OverlayZIndex,
        };
        overlay.SetAnchorsPreset(Control.LayoutPreset.FullRect);
        owner.AddChild(overlay);
        _owner = owner;
        _overlay = overlay;
    }

    private BadgeView AcquireBadge(int index)
    {
        while (_pool.Count <= index)
        {
            var view = new BadgeView(_pool.Count);
            _overlay!.AddChild(view.Node);
            _pool.Add(view);
        }
        var current = _pool[index];
        if (!GodotObject.IsInstanceValid(current.Node)
            || !current.Node.IsInsideTree()
            || !ReferenceEquals(current.Node.GetParent(), _overlay))
        {
            current = new BadgeView(index);
            _overlay!.AddChild(current.Node);
            _pool[index] = current;
        }
        return current;
    }

    private static BadgeRect ResolveTargetRect(Control anchor, Control? hitbox)
    {
        if (hitbox is not null
            && GodotObject.IsInstanceValid(hitbox)
            && hitbox.IsInsideTree()
            && hitbox.IsVisibleInTree())
        {
            var hitboxRect = hitbox.GetGlobalRect();
            if (hitboxRect.Size.X > 1F && hitboxRect.Size.Y > 1F)
                return ToBadgeRect(hitboxRect);
        }
        return ToBadgeRect(anchor.GetGlobalRect());
    }

    private static BadgeRect ToBadgeRect(Rect2 rect)
        => new(rect.Position.X, rect.Position.Y, rect.Size.X, rect.Size.Y);

    private sealed class BadgeView
    {
        private static readonly Color RecommendedBg = new(0.20F, 0.14F, 0.05F, 0.95F);
        private static readonly Color RecommendedBorder = new(1F, 0.80F, 0.26F, 1F);
        private static readonly Color RecommendedText = new(1F, 0.88F, 0.40F);

        private static readonly Color StandardBg = new(0.045F, 0.075F, 0.13F, 0.93F);
        private static readonly Color StandardBorder = new(0.46F, 0.68F, 0.94F, 0.94F);
        private static readonly Color StandardText = new(0.93F, 0.96F, 1F);

        private static readonly Color BelowBg = new(0.055F, 0.065F, 0.088F, 0.84F);
        private static readonly Color BelowBorder = new(0.34F, 0.39F, 0.46F, 0.72F);
        private static readonly Color BelowText = new(0.66F, 0.71F, 0.78F);

        private static readonly Color MissingBg = new(0.055F, 0.065F, 0.088F, 0.78F);
        private static readonly Color MissingBorder = new(0.30F, 0.35F, 0.42F, 0.62F);
        private static readonly Color MissingText = new(0.60F, 0.65F, 0.72F);

        private static readonly Color DropShadow = new(0F, 0F, 0F, 0.55F);
        private static readonly Color TextShadow = new(0F, 0F, 0F, 0.72F);
        private static readonly Color TextOutline = new(0F, 0F, 0F, 0.65F);

        internal PanelContainer Node { get; }
        private readonly Label _label;
        private readonly StyleBoxFlat _style;

        internal BadgeView(int index)
        {
            _style = new StyleBoxFlat
            {
                BgColor = StandardBg,
                BorderColor = StandardBorder,
                BorderWidthLeft = 2,
                BorderWidthTop = 2,
                BorderWidthRight = 2,
                BorderWidthBottom = 2,
                CornerRadiusTopLeft = 10,
                CornerRadiusTopRight = 10,
                CornerRadiusBottomLeft = 10,
                CornerRadiusBottomRight = 10,
                ContentMarginLeft = 7,
                ContentMarginRight = 7,
                ContentMarginTop = 2,
                ContentMarginBottom = 2,
                ShadowColor = DropShadow,
                ShadowSize = 4,
                ShadowOffset = new Vector2(0F, 2F),
                AntiAliasing = true,
            };
            Node = new PanelContainer
            {
                Name = "InPlaceBadge" + index,
                MouseFilter = Control.MouseFilterEnum.Ignore,
                Visible = false,
            };
            Node.AddThemeStyleboxOverride("panel", _style);

            _label = new Label
            {
                Name = "InPlaceBadgeLabel" + index,
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center,
                MouseFilter = Control.MouseFilterEnum.Ignore,
            };
            _label.AddThemeFontSizeOverride("font_size", 15);
            _label.AddThemeColorOverride("font_shadow_color", TextShadow);
            _label.AddThemeConstantOverride("shadow_offset_x", 0);
            _label.AddThemeConstantOverride("shadow_offset_y", 1);
            _label.AddThemeConstantOverride("shadow_outline_size", 2);
            _label.AddThemeColorOverride("font_outline_color", TextOutline);
            _label.AddThemeConstantOverride("outline_size", 1);
            Node.AddChild(_label);
        }

        internal void Apply(InPlaceBadgeSpec spec)
        {
            _label.Text = spec.Text;
            var isRecommended = spec.Tone == InPlaceBadgeTone.Recommended;
            var (bg, border, text) = spec.Tone switch
            {
                InPlaceBadgeTone.Recommended => (RecommendedBg, RecommendedBorder, RecommendedText),
                InPlaceBadgeTone.Standard => (StandardBg, StandardBorder, StandardText),
                InPlaceBadgeTone.BelowBaseline => (BelowBg, BelowBorder, BelowText),
                _ => (MissingBg, MissingBorder, MissingText),
            };
            var borderWidth = isRecommended ? 2 : 1;
            _style.BgColor = bg;
            _style.BorderColor = border;
            _style.BorderWidthLeft = borderWidth;
            _style.BorderWidthTop = borderWidth;
            _style.BorderWidthRight = borderWidth;
            _style.BorderWidthBottom = borderWidth;
            _style.ContentMarginLeft = isRecommended ? 8 : 7;
            _style.ContentMarginRight = isRecommended ? 8 : 7;
            _style.ContentMarginTop = isRecommended ? 3 : 2;
            _style.ContentMarginBottom = isRecommended ? 3 : 2;
            _label.AddThemeColorOverride("font_color", text);
        }
    }
}
