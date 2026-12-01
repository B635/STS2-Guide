namespace STS2Guide.ReadOnlyExporter;

internal enum InPlaceBadgeTone
{
    Recommended,
    Standard,
    BelowBaseline,
    Missing,
}

internal readonly record struct InPlaceBadgeSpec(
    string Text,
    InPlaceBadgeTone Tone
);

internal readonly record struct BadgeRect(
    float X,
    float Y,
    float Width,
    float Height
)
{
    internal float Right => X + Width;
    internal float Bottom => Y + Height;
}

internal readonly record struct BadgePlacement(
    bool Visible,
    float X,
    float Y
);

/// <summary>Pure formatting and clipping calculations for in-place score badges.</summary>
internal static class InPlaceBadgeLayout
{
    internal static InPlaceBadgeSpec Format(
        double? score,
        bool recommended,
        double? baselineScore = null)
    {
        if (!ScoreText.IsValid(score))
            return new InPlaceBadgeSpec("--", InPlaceBadgeTone.Missing);

        var formatted = ScoreText.Format(score);
        if (recommended)
            return new InPlaceBadgeSpec($"★ {formatted}", InPlaceBadgeTone.Recommended);

        if (baselineScore.HasValue
            && ScoreText.IsValid(baselineScore)
            && score!.Value < baselineScore.Value)
        {
            return new InPlaceBadgeSpec(formatted, InPlaceBadgeTone.BelowBaseline);
        }

        return new InPlaceBadgeSpec(formatted, InPlaceBadgeTone.Standard);
    }

    internal static BadgeRect Intersect(BadgeRect a, BadgeRect b)
    {
        var left = MathF.Max(a.X, b.X);
        var top = MathF.Max(a.Y, b.Y);
        var right = MathF.Min(a.Right, b.Right);
        var bottom = MathF.Min(a.Bottom, b.Bottom);
        return right > left && bottom > top
            ? new BadgeRect(left, top, right - left, bottom - top)
            : default;
    }

    internal static BadgePlacement PlaceTopRight(
        BadgeRect target,
        float badgeWidth,
        float badgeHeight,
        BadgeRect clipRect,
        float insetX = 4F,
        float insetY = 4F,
        float tolerance = 2F)
    {
        if (target.Width <= 1F || target.Height <= 1F
            || badgeWidth <= 0F || badgeHeight <= 0F
            || clipRect.Width <= 1F || clipRect.Height <= 1F)
        {
            return default;
        }

        var overlap = Intersect(target, clipRect);
        if (overlap.Width <= 1F || overlap.Height <= 1F)
            return default;

        var x = target.Right - badgeWidth - insetX;
        if (x < target.X)
            x = target.X;
        var y = target.Y + insetY;

        var insideClip = x >= clipRect.X - tolerance
            && x + badgeWidth <= clipRect.Right + tolerance
            && y >= clipRect.Y - tolerance
            && y + badgeHeight <= clipRect.Bottom + tolerance;

        return insideClip
            ? new BadgePlacement(true, x, y)
            : default;
    }
}
