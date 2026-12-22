using System.Globalization;
using Godot;

namespace STS2Guide.ReadOnlyExporter;

/// <summary>One bounded, read-only candidate row with an optional local explanation.</summary>
internal sealed class ContextDrawerRowView
{
    internal PanelContainer Node { get; }
    internal bool HasReasons { get; private set; }
    internal string Caption => _caption.Text;

    private readonly Action _onDetails;
    private readonly HBoxContainer _header;
    private readonly Label _caption;
    private readonly Label _score;
    private readonly Label _delta;
    private readonly Label _marker;
    private readonly Label _reasons;
    private readonly Button _details;
    private readonly StyleBoxFlat _style;

    private static readonly Color RecommendedBg = new(0.21F, 0.15F, 0.06F, 0.88F);
    private static readonly Color RecommendedBorder = new(1F, 0.78F, 0.24F, 0.96F);
    private static readonly Color RecommendedCaption = new(1F, 0.86F, 0.40F);
    private static readonly Color RecommendedScore = new(1F, 0.82F, 0.30F);

    private static readonly Color StandardBg = new(0.065F, 0.095F, 0.145F, 0.78F);
    private static readonly Color StandardBorder = new(0.32F, 0.48F, 0.68F, 0.72F);
    private static readonly Color StandardText = new(0.92F, 0.95F, 0.99F);

    private static readonly Color BelowBg = new(0.045F, 0.055F, 0.075F, 0.58F);
    private static readonly Color BelowBorder = new(0.24F, 0.28F, 0.35F, 0.48F);
    private static readonly Color BelowText = new(0.62F, 0.67F, 0.75F);

    private static readonly Color MissingBg = new(0.042F, 0.050F, 0.068F, 0.50F);
    private static readonly Color MissingBorder = new(0.20F, 0.24F, 0.30F, 0.40F);
    private static readonly Color MissingText = new(0.54F, 0.59F, 0.67F);

    private static readonly Color DeltaPositive = new(0.45F, 0.86F, 0.66F);
    private static readonly Color DeltaNeutral = new(0.62F, 0.68F, 0.76F);
    private static readonly Color DeltaNegative = new(0.86F, 0.54F, 0.52F);
    private static readonly Color ReasonText = new(0.76F, 0.82F, 0.90F);

    internal ContextDrawerRowView(int index, string caption, Action onDetails)
    {
        _onDetails = onDetails;
        Node = new PanelContainer
        {
            Name = "CandidateRow" + index,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        _style = new StyleBoxFlat
        {
            BgColor = StandardBg,
            BorderWidthLeft = 3,
            BorderColor = StandardBorder,
            CornerRadiusTopLeft = 6,
            CornerRadiusTopRight = 6,
            CornerRadiusBottomLeft = 6,
            CornerRadiusBottomRight = 6,
            ContentMarginLeft = 7,
            ContentMarginRight = 6,
            ContentMarginTop = 5,
            ContentMarginBottom = 5,
        };
        Node.AddThemeStyleboxOverride("panel", _style);

        var column = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        column.AddThemeConstantOverride("separation", 4);
        Node.AddChild(column);

        _header = new HBoxContainer
        {
            Name = "CandidateHeader" + index,
            MouseFilter = Control.MouseFilterEnum.Pass,
            CustomMinimumSize = new Vector2(0F, 28F),
        };
        _header.AddThemeConstantOverride("separation", 4);
        _header.GuiInput += inputEvent => OnHeaderGuiInput(_header, inputEvent);
        column.AddChild(_header);

        _marker = new Label
        {
            Name = "CandidateMarker" + index,
            Visible = false,
            VerticalAlignment = VerticalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _marker.AddThemeFontSizeOverride("font_size", 13);
        _marker.AddThemeColorOverride("font_color", RecommendedScore);
        _header.AddChild(_marker);

        _caption = new Label
        {
            Name = "CandidateCaption" + index,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            VerticalAlignment = VerticalAlignment.Center,
            ClipText = true,
            TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis,
            MouseFilter = Control.MouseFilterEnum.Stop,
        };
        _caption.AddThemeFontSizeOverride("font_size", 16);
        _caption.GuiInput += inputEvent => OnHeaderGuiInput(_caption, inputEvent);
        _header.AddChild(_caption);

        var scoreBox = new VBoxContainer
        {
            MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            CustomMinimumSize = new Vector2(46F, 0F),
        };
        scoreBox.AddThemeConstantOverride("separation", 0);
        _header.AddChild(scoreBox);

        _score = new Label
        {
            Name = "CandidateScore" + index,
            // Wide enough for "100.0" at 17px so scores line up in one column
            // while leaving ample horizontal room for localized card/shop names.
            CustomMinimumSize = new Vector2(46F, 0F),
            HorizontalAlignment = HorizontalAlignment.Right,
            VerticalAlignment = VerticalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _score.AddThemeFontSizeOverride("font_size", 17);
        scoreBox.AddChild(_score);

        _delta = new Label
        {
            Name = "CandidateDelta" + index,
            HorizontalAlignment = HorizontalAlignment.Right,
            VerticalAlignment = VerticalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
            Visible = false,
        };
        _delta.AddThemeFontSizeOverride("font_size", 12);
        scoreBox.AddChild(_delta);

        _details = new Button
        {
            Name = "CandidateDetails" + index,
            Text = "+",
            Flat = false,
            CustomMinimumSize = new Vector2(22F, 24F),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            MouseFilter = Control.MouseFilterEnum.Stop,
            FocusMode = Control.FocusModeEnum.None,
        };
        _details.AddThemeFontSizeOverride("font_size", 15);
        _details.AddThemeColorOverride("font_color", new Color(0.84F, 0.90F, 0.98F));
        _details.AddThemeColorOverride("font_hover_color", new Color(1F, 0.86F, 0.40F));
        _details.AddThemeColorOverride("font_pressed_color", new Color(1F, 0.78F, 0.24F));
        _details.AddThemeColorOverride("font_disabled_color", new Color(0.42F, 0.47F, 0.54F, 0.55F));
        _details.AddThemeStyleboxOverride(
            "normal",
            BuildDetailsStyle(new Color(0.14F, 0.20F, 0.28F, 0.45F), new Color(0.36F, 0.48F, 0.62F, 0.40F))
        );
        _details.AddThemeStyleboxOverride(
            "hover",
            BuildDetailsStyle(new Color(0.22F, 0.30F, 0.42F, 0.85F), new Color(0.95F, 0.78F, 0.32F, 0.75F))
        );
        _details.AddThemeStyleboxOverride(
            "pressed",
            BuildDetailsStyle(new Color(0.28F, 0.24F, 0.14F, 0.92F), new Color(1F, 0.80F, 0.32F, 0.95F))
        );
        _details.AddThemeStyleboxOverride(
            "disabled",
            BuildDetailsStyle(new Color(0.08F, 0.10F, 0.14F, 0.15F), new Color(0.24F, 0.28F, 0.34F, 0.15F))
        );
        _details.Pressed += onDetails;
        _header.AddChild(_details);

        _reasons = new Label
        {
            Name = "CandidateReasons" + index,
            AutowrapMode = TextServer.AutowrapMode.WordSmart,
            MouseFilter = Control.MouseFilterEnum.Stop,
            Visible = false,
        };
        _reasons.AddThemeFontSizeOverride("font_size", 13);
        _reasons.AddThemeColorOverride("font_color", ReasonText);
        column.AddChild(_reasons);
        Render(new ContextDrawerRow(caption, null, false), false);
    }

    internal static string? FormatDelta(
        double? score,
        double? baselineScore,
        bool isBaseline,
        out int sign)
    {
        sign = 0;
        if (isBaseline || !ScoreText.IsValid(score) || !ScoreText.IsValid(baselineScore))
        {
            return null;
        }
        var rounded = Math.Round(
            score!.Value - baselineScore!.Value,
            1,
            MidpointRounding.AwayFromZero
        );
        if (Math.Abs(rounded) < 0.05)
        {
            sign = 0;
            return "0.0";
        }
        sign = rounded > 0 ? 1 : -1;
        return rounded > 0
            ? "+" + rounded.ToString("0.0", CultureInfo.InvariantCulture)
            : rounded.ToString("0.0", CultureInfo.InvariantCulture);
    }

    internal void Render(ContextDrawerRow row, bool expanded)
    {
        var valid = ScoreText.IsValid(row.Score);
        var recommended = valid && row.Recommended;
        var belowBaseline = valid
            && !recommended
            && ScoreText.IsValid(row.BaselineScore)
            && row.Score!.Value < row.BaselineScore!.Value;

        _caption.Text = row.Caption;
        _caption.TooltipText = row.Caption;
        _score.Text = ScoreText.Format(row.Score);

        if (recommended)
        {
            _caption.AddThemeColorOverride("font_color", RecommendedCaption);
            _score.AddThemeColorOverride("font_color", RecommendedScore);
            _marker.Text = "★";
            _marker.Visible = true;
            ApplyRowStyle(RecommendedBg, RecommendedBorder, leftBorder: 4, outerBorder: 1);
        }
        else if (belowBaseline)
        {
            _caption.AddThemeColorOverride("font_color", BelowText);
            _score.AddThemeColorOverride("font_color", BelowText);
            _marker.Text = "";
            _marker.Visible = false;
            ApplyRowStyle(BelowBg, BelowBorder, leftBorder: 3, outerBorder: 0);
        }
        else if (valid)
        {
            _caption.AddThemeColorOverride("font_color", StandardText);
            _score.AddThemeColorOverride("font_color", StandardText);
            _marker.Text = "";
            _marker.Visible = false;
            ApplyRowStyle(StandardBg, StandardBorder, leftBorder: 3, outerBorder: 0);
        }
        else
        {
            _caption.AddThemeColorOverride("font_color", MissingText);
            _score.AddThemeColorOverride("font_color", MissingText);
            _marker.Text = "";
            _marker.Visible = false;
            ApplyRowStyle(MissingBg, MissingBorder, leftBorder: 3, outerBorder: 0);
        }

        var deltaText = FormatDelta(row.Score, row.BaselineScore, row.IsBaseline, out var deltaSign);
        if (deltaText is not null)
        {
            _delta.Text = deltaText;
            _delta.Visible = true;
            _delta.AddThemeColorOverride(
                "font_color",
                deltaSign > 0 ? DeltaPositive
                    : deltaSign < 0 ? DeltaNegative
                    : DeltaNeutral
            );
        }
        else
        {
            _delta.Text = "";
            _delta.Visible = false;
        }

        var reasons = valid ? (row.Reasons ?? []).Where(reason => !string.IsNullOrWhiteSpace(reason))
            .Take(3).Select(reason => reason.Length > 240 ? reason[..240] + "…" : reason).ToArray() : [];
        HasReasons = reasons.Length > 0;
        _reasons.Text = string.Join("\n", reasons.Select(reason => "• " + reason));
        _details.Disabled = !HasReasons;
        var cursor = HasReasons ? Control.CursorShape.PointingHand : Control.CursorShape.Arrow;
        _details.MouseDefaultCursorShape = cursor;
        _caption.MouseDefaultCursorShape = cursor;
        _header.MouseDefaultCursorShape = cursor;
        SetExpanded(expanded);
    }

    internal void SetExpanded(bool expanded)
    {
        _reasons.Visible = expanded && HasReasons;
        _details.Text = _reasons.Visible ? "−" : "+";
        _details.TooltipText = !HasReasons ? "暂无可展示的评分依据"
            : _reasons.Visible ? "收起评分依据" : "展开评分依据（本地规则）";
    }

    private void OnHeaderGuiInput(Control source, InputEvent inputEvent)
    {
        if (HasReasons
            && inputEvent is InputEventMouseButton { ButtonIndex: MouseButton.Left, Pressed: true })
        {
            _onDetails();
            if (source.IsInsideTree())
                source.AcceptEvent();
        }
    }

    private void ApplyRowStyle(Color bg, Color border, int leftBorder, int outerBorder)
    {
        _style.BgColor = bg;
        _style.BorderColor = border;
        _style.BorderWidthLeft = leftBorder;
        _style.BorderWidthTop = outerBorder;
        _style.BorderWidthRight = outerBorder;
        _style.BorderWidthBottom = outerBorder;
    }

    private static StyleBoxFlat BuildDetailsStyle(Color background, Color border)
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
            ContentMarginLeft = 2,
            ContentMarginRight = 2,
            ContentMarginTop = 0,
            ContentMarginBottom = 0,
        };
}
