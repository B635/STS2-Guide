using STS2Guide.ReadOnlyExporter;

internal static class InPlaceBadgeLayoutTests
{
    internal static void Run()
    {
        TestFormatTones();
        TestTopRightPlacementAndClipping();
    }

    private static void TestFormatTones()
    {
        var rec = InPlaceBadgeLayout.Format(74.24, recommended: true, baselineScore: 50.0);
        Require(rec.Text == "★ 74.2" && rec.Tone == InPlaceBadgeTone.Recommended, $"Recommended mismatch: {rec}");

        var above = InPlaceBadgeLayout.Format(64.8, recommended: false, baselineScore: 50.0);
        Require(above.Text == "64.8" && above.Tone == InPlaceBadgeTone.Standard, $"Above baseline mismatch: {above}");

        var equal = InPlaceBadgeLayout.Format(50.0, recommended: false, baselineScore: 50.0);
        Require(equal.Text == "50.0" && equal.Tone == InPlaceBadgeTone.Standard, $"Equal baseline mismatch: {equal}");

        var below = InPlaceBadgeLayout.Format(48.2, recommended: false, baselineScore: 50.0);
        Require(below.Text == "48.2" && below.Tone == InPlaceBadgeTone.BelowBaseline, $"Below baseline mismatch: {below}");

        var noBaseline = InPlaceBadgeLayout.Format(48.2, recommended: false, baselineScore: null);
        Require(noBaseline.Text == "48.2" && noBaseline.Tone == InPlaceBadgeTone.Standard, $"No baseline mismatch: {noBaseline}");

        var missing = InPlaceBadgeLayout.Format(null, recommended: true, baselineScore: 50.0);
        Require(missing.Text == "--" && missing.Tone == InPlaceBadgeTone.Missing, $"Missing mismatch: {missing}");

        var nan = InPlaceBadgeLayout.Format(double.NaN, recommended: false);
        Require(nan.Text == "--" && nan.Tone == InPlaceBadgeTone.Missing, $"NaN mismatch: {nan}");
    }

    private static void TestTopRightPlacementAndClipping()
    {
        var clip = new BadgeRect(100F, 120F, 1600F, 760F);

        // Card comfortably inside scroll grid.
        var inside = InPlaceBadgeLayout.PlaceTopRight(
            new BadgeRect(300F, 200F, 220F, 300F), 56F, 24F, clip);
        Require(inside.Visible && MathF.Abs(inside.X - 460F) < 0.01F && MathF.Abs(inside.Y - 204F) < 0.01F,
            $"Inside placement mismatch: {inside}");

        // Card scrolled partially above grid top header: top-right badge must hide cleanly.
        var scrolledAbove = InPlaceBadgeLayout.PlaceTopRight(
            new BadgeRect(300F, 60F, 220F, 300F), 56F, 24F, clip);
        Require(!scrolledAbove.Visible, "Badge above scroll viewport top must hide.");

        // Card scrolled below grid bottom boundary: must hide cleanly.
        var scrolledBelow = InPlaceBadgeLayout.PlaceTopRight(
            new BadgeRect(300F, 870F, 220F, 300F), 56F, 24F, clip);
        Require(!scrolledBelow.Visible, "Badge below scroll viewport bottom must hide.");

        // Narrow shop relic/potion slot: badge clamps to target left edge instead of drifting left.
        var narrow = InPlaceBadgeLayout.PlaceTopRight(
            new BadgeRect(500F, 300F, 48F, 48F), 56F, 24F, clip);
        Require(narrow.Visible && MathF.Abs(narrow.X - 500F) < 0.01F && MathF.Abs(narrow.Y - 304F) < 0.01F,
            $"Narrow slot placement mismatch: {narrow}");

        // Degenerate zero-size target hides.
        var empty = InPlaceBadgeLayout.PlaceTopRight(new BadgeRect(300F, 200F, 0F, 0F), 56F, 24F, clip);
        Require(!empty.Visible, "Zero-size target must hide badge.");

        // Intersect disjoint rectangles yields empty rect.
        var disjoint = InPlaceBadgeLayout.Intersect(
            new BadgeRect(0F, 0F, 100F, 100F),
            new BadgeRect(200F, 200F, 100F, 100F));
        Require(disjoint.Width == 0F && disjoint.Height == 0F, "Disjoint intersect must be empty.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new Exception(message);
    }
}
