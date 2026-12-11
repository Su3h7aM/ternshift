import unittest
from unittest.mock import Mock

from llama_task_eval import TOP_LOGPROBS, choice_logprobs, choice_token_ids, run_request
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


class LlamaTaskEvalTest(unittest.TestCase):
    def test_scores_from_one_raw_prefill_in_option_order(self):
        api = Mock(side_effect=[
            {"tokens": [4, 9]},
            {"tokens": [4, 9, 12]},
            {"tokens": [4, 9, 17]},
            {"truncated": False, "tokens_evaluated": 2, "completion_probabilities": [
                {"top_logprobs": [{"id": 20, "logprob": -1}, {"id": 17, "logprob": -2}, {"id": 12, "logprob": -3}]},
            ]},
        ])
        result = run_request(api, {"id": "exam", "prompt": "Resposta:", "choices": [" A", " B"]}, 64, 1024)
        endpoint, payload = api.call_args.args
        self.assertEqual(endpoint, "/completion")
        self.assertEqual(payload["prompt"], [4, 9])
        self.assertEqual(payload["n_predict"], 1)
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["seed"], 1)
        self.assertFalse(payload["cache_prompt"])
        self.assertFalse(payload["post_sampling_probs"])
        self.assertFalse(result["logprob_retry"])
        self.assertEqual(result["logprobs"], [-3, -2])

    def test_choice_fallback_repeats_identical_prefix_without_bias(self):
        api = Mock(side_effect=[
            {"truncated": False, "tokens_evaluated": 2, "completion_probabilities": [
                {"top_logprobs": [{"id": 17, "logprob": -2}]},
            ]},
            {"truncated": False, "tokens_evaluated": 2, "completion_probabilities": [
                {"top_logprobs": [{"id": 17, "logprob": -2}, {"id": 12, "logprob": -16}]},
            ]},
        ])
        payload = {"prompt": [4, 9], "cache_prompt": False}
        self.assertEqual(choice_logprobs(api, payload, [12, 17], 1024), ([-16, -2], True))
        first, second = [call.args[1] for call in api.call_args_list]
        self.assertEqual(first.pop("n_probs"), TOP_LOGPROBS)
        self.assertEqual(second.pop("n_probs"), 1024)
        self.assertEqual(first, second)

    def test_merging_the_prompt_with_a_choice_is_rejected(self):
        api = Mock(return_value={"tokens": [4, 10, 12]})
        with self.assertRaisesRegex(ValueError, "without changing the prefix"):
            choice_token_ids(api, "Resposta:", [4, 9], [" A"])
