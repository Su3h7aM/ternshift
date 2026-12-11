import unittest

from task_eval import Item, enem_text, fingerprint, generation_items, grade, match_reference, paired_diff


class TaskEvalTest(unittest.TestCase):
    def test_enem_description_order(self):
        row = {"question": "Read [[placeholder]]", "alternatives": ["[[placeholder]]", "text"],
               "description": ["first image", "second image"]}
        self.assertEqual(enem_text(row), ["Read first image", "second image", "text"])
        self.assertIsNone(enem_text({**row, "description": ["first image"]}))

    def test_choice_uses_best_option(self):
        item = Item("id", "enem", "Question", "B")
        scores = [-10.0, -0.5, -7.0, -3.0, -12.0]
        self.assertEqual(grade(item, {"logprobs": scores}, None), ("B", True))
        with self.assertRaises(ValueError):
            grade(item, {"logprobs": [-10.0, float("nan"), -7.0, -3.0, -12.0]}, None)

    def test_tool_call_requires_valid_exact_object(self):
        item = next(item for item in generation_items(True) if item.task == "tool-call")
        correct = '{"name":"lookup_weather","arguments":{"unit":"celsius","city":"Recife"}}'
        self.assertTrue(grade(item, {"text": correct}, None)[1])
        self.assertFalse(grade(item, {"text": "```json\n" + correct + "\n```"}, None)[1])
        duplicate = correct.replace('"city":"Recife"', '"city":"Natal","city":"Recife"')
        self.assertFalse(grade(item, {"text": duplicate}, None)[1])

    def test_reference_checks_prompts_and_tracks_flip_directions(self):
        items = [Item(label, "factual", "Question", [label], 4) for label in "abc"]
        cases = {item.id: fingerprint(item) for item in items}
        reference = {"items": [{"id": item.id, "case_sha256": cases[item.id], "correct": item.id != "a"}
                               for item in items]}
        previous = match_reference(cases, reference)
        result = paired_diff([{"id": item.id, "correct": item.id != "b"} for item in items], previous)
        self.assertEqual(result, {"right_to_wrong": ["b"], "wrong_to_right": ["a"], "delta": 0, "mcnemar_p": 1})
        with self.assertRaisesRegex(ValueError, "mismatched reference item"):
            match_reference({**cases, "a": "different"}, reference)
