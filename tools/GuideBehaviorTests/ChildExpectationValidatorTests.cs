using System.Text.Json;
using STS2Guide.ReadOnlyExporter;

internal static class ChildExpectationValidatorTests
{
    internal static void Run()
    {
        bool Valid(string json)
        {
            using var doc = JsonDocument.Parse(json);
            return ChildExpectationValidator.HasValidKeySet(doc.RootElement);
        }

        // Exact 7-key card_reward expectation.
        if (!Valid("""
            {
                "parent_decision_id": "d1",
                "parent_candidate_id": "c1",
                "source_type": "neow_choice",
                "source_id": "SOURCE_1",
                "parent_close_sequence": 2,
                "child_decision_type": "card_reward",
                "operation": null
            }
            """))
        {
            throw new Exception("7-key card_reward child_expectation should be valid.");
        }

        // Exact 7-key legacy deck_edit expectation (without deck_edit_targets).
        if (!Valid("""
            {
                "parent_decision_id": "d2",
                "parent_candidate_id": "rest:smith",
                "source_type": "rest_site",
                "source_id": "SOURCE_2",
                "parent_close_sequence": 4,
                "child_decision_type": "deck_edit",
                "operation": "upgrade"
            }
            """))
        {
            throw new Exception("7-key deck_edit child_expectation should be valid.");
        }

        // Exact 8-key deck_edit expectation with optional deck_edit_targets object.
        if (!Valid("""
            {
                "parent_decision_id": "d3",
                "parent_candidate_id": "merchant:card_removal:0",
                "source_type": "merchant",
                "source_id": "SOURCE_3",
                "parent_close_sequence": 6,
                "child_decision_type": "deck_edit",
                "operation": "remove",
                "deck_edit_targets": {
                    "operation": "remove",
                    "source_code": "game_api:merchant_removal_targets",
                    "targets": []
                }
            }
            """))
        {
            throw new Exception("8-key deck_edit child_expectation with deck_edit_targets should be valid.");
        }

        // Reject deck_edit_targets on card_reward.
        if (Valid("""
            {
                "parent_decision_id": "d4",
                "parent_candidate_id": "c4",
                "source_type": "event_choice",
                "source_id": "SOURCE_4",
                "parent_close_sequence": 8,
                "child_decision_type": "card_reward",
                "operation": null,
                "deck_edit_targets": {}
            }
            """))
        {
            throw new Exception("card_reward expectation must reject deck_edit_targets.");
        }

        // Reject null deck_edit_targets, unknown extra key, and missing required key.
        if (Valid("""
            {
                "parent_decision_id": "d5",
                "parent_candidate_id": "c5",
                "source_type": "rest_site",
                "source_id": "SOURCE_5",
                "parent_close_sequence": 9,
                "child_decision_type": "deck_edit",
                "operation": "upgrade",
                "deck_edit_targets": null
            }
            """))
        {
            throw new Exception("Null deck_edit_targets must be rejected.");
        }

        if (Valid("""
            {
                "parent_decision_id": "d6",
                "parent_candidate_id": "c6",
                "source_type": "rest_site",
                "source_id": "SOURCE_6",
                "parent_close_sequence": 10,
                "child_decision_type": "deck_edit",
                "operation": "upgrade",
                "unexpected": true
            }
            """))
        {
            throw new Exception("Unknown extra key in child_expectation must be rejected.");
        }

        if (Valid("""
            {
                "parent_decision_id": "d7",
                "parent_candidate_id": "c7",
                "source_type": "rest_site",
                "source_id": "SOURCE_7",
                "parent_close_sequence": 11,
                "child_decision_type": "deck_edit"
            }
            """))
        {
            throw new Exception("Missing required key in child_expectation must be rejected.");
        }

        // Verify SharedFileIo allows concurrent ReadWrite|Delete handles and atomic replace.
        var directory = Path.Combine(Path.GetTempPath(), "guide-shared-io-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            var filePath = Path.Combine(directory, "payload.json");
            SharedFileIo.WriteAllTextAtomically(filePath, """{"seq":1}""");
            using (var sharedHandle = new FileStream(
                filePath,
                FileMode.Open,
                FileAccess.ReadWrite,
                FileShare.ReadWrite | FileShare.Delete))
            {
                var text = SharedFileIo.ReadAllText(filePath);
                if (text != """{"seq":1}""")
                {
                    throw new Exception($"SharedFileIo.ReadAllText returned unexpected payload: {text}");
                }
            }
            SharedFileIo.WriteAllTextAtomically(filePath, """{"seq":2}""");
            if (SharedFileIo.ReadAllText(filePath) != """{"seq":2}""")
            {
                throw new Exception("SharedFileIo.WriteAllTextAtomically did not replace target.");
            }
        }
        finally
        {
            Directory.Delete(directory, true);
        }
    }
}
