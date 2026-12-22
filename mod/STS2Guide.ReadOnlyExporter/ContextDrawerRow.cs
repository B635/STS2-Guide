namespace STS2Guide.ReadOnlyExporter;

internal readonly record struct ContextDrawerRow(
    string Caption,
    double? Score,
    bool Recommended,
    IReadOnlyList<string>? Reasons = null,
    double? BaselineScore = null,
    bool IsBaseline = false
);
