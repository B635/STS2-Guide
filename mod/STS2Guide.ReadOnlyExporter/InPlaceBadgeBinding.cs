using Godot;

namespace STS2Guide.ReadOnlyExporter;

internal enum KeyedAnchorCheck
{
    Emit,
    Skip,
    FailClosed,
}

/// <summary>
/// Per-refresh verification gates for read-only in-place score badges across
/// card rewards, merchant slots, and deck-edit grids. Every refresh checks
/// control liveness before touching Godot properties and fails closed on any
/// same-count replacement, reroll, reorder, duplicate, or mutated candidate so
/// callers clear all badges instead of pinning a score to the wrong card.
/// </summary>
internal static class InPlaceBadgeBinding
{
    internal static bool IsLive(Control? control)
        => control is not null
            && GodotObject.IsInstanceValid(control)
            && control.IsInsideTree();

    internal static bool CanAttach<TAnchor>(
        IReadOnlyList<TAnchor> bound,
        IReadOnlyList<TAnchor> live,
        int expectedCount,
        int rowCount,
        Func<TAnchor, bool> isLive,
        Func<TAnchor, int, bool> showsExpectedCandidate)
        where TAnchor : class
    {
        if (expectedCount <= 0
            || bound.Count != expectedCount
            || live.Count != expectedCount
            || rowCount < expectedCount)
        {
            return false;
        }
        var seen = new HashSet<TAnchor>(ReferenceEqualityComparer.Instance);
        for (var index = 0; index < expectedCount; index++)
        {
            var anchor = bound[index];
            // Liveness first: a freed Godot object must not be dereferenced.
            if (anchor is null
                || !isLive(anchor)
                || !ReferenceEquals(anchor, live[index])
                || !seen.Add(anchor)
                || !showsExpectedCandidate(anchor, index))
            {
                return false;
            }
        }
        return true;
    }

    internal static bool SequencesMatch<TItem>(
        IReadOnlyList<TItem> bound,
        IReadOnlyList<TItem> live,
        Func<TItem, int, bool> matchesSnapshot)
        where TItem : class
    {
        if (bound.Count == 0 || live.Count != bound.Count)
        {
            return false;
        }
        var seen = new HashSet<TItem>(ReferenceEqualityComparer.Instance);
        for (var index = 0; index < bound.Count; index++)
        {
            var item = bound[index];
            if (item is null
                || !ReferenceEquals(item, live[index])
                || !seen.Add(item)
                || !matchesSnapshot(item, index))
            {
                return false;
            }
        }
        return true;
    }

    internal static bool TryResolveKeyed<TAnchor, TKey, TTarget>(
        IEnumerable<TAnchor> anchors,
        Func<TAnchor, bool> isLive,
        Func<TAnchor, bool> isVisible,
        Func<TAnchor, TKey?> readKey,
        bool allowNullKey,
        bool checkHiddenKeys,
        Func<TAnchor, TKey, (KeyedAnchorCheck Status, TTarget Target)> resolve,
        out List<TTarget> targets)
        where TAnchor : class
        where TKey : class
    {
        targets = [];
        var seenAnchors = new HashSet<TAnchor>(ReferenceEqualityComparer.Instance);
        var seenKeys = new HashSet<TKey>(ReferenceEqualityComparer.Instance);
        foreach (var anchor in anchors)
        {
            if (anchor is null || !isLive(anchor) || !seenAnchors.Add(anchor))
            {
                targets = [];
                return false;
            }
            var visible = isVisible(anchor);
            if (!visible && !checkHiddenKeys)
            {
                continue;
            }
            var key = readKey(anchor);
            if (key is null)
            {
                if (!allowNullKey)
                {
                    targets = [];
                    return false;
                }
                continue;
            }
            if (!seenKeys.Add(key))
            {
                targets = [];
                return false;
            }
            var (status, target) = resolve(anchor, key);
            if (status == KeyedAnchorCheck.FailClosed)
            {
                targets = [];
                return false;
            }
            if (status == KeyedAnchorCheck.Emit && visible)
            {
                targets.Add(target);
            }
        }
        return true;
    }
}
