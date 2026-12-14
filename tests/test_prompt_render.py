import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "script"))

from inference_vllm import extract_last_json, validate_parsed
from logprob_inference import collect_diag_logprobs
from prompt_render import REQUIREMENTS, build_prompts, iter_cases, render_history_table
from validate_input import validate_case


class PromptAndParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(iter_cases(ROOT / "examples" / "cases.example.jsonl"))

    def test_examples_cover_both_strata(self):
        self.assertEqual({case["stratum"] for case in self.cases}, {"seen", "new"})
        for case in self.cases:
            self.assertEqual(validate_case(case), [])

    def test_prompts_differ_only_by_history(self):
        for case in self.cases:
            prompts = build_prompts(case)
            history = render_history_table(case["arm_B"]["历史就诊"])
            block = "\n\n【既往就诊记录】（按时间从远到近排列，供了解病情背景）\n" + history
            self.assertEqual(prompts["B"].replace(block, "", 1), prompts["A"])
            self.assertTrue(prompts["A"].endswith(REQUIREMENTS))

    def test_json_extraction_and_validation(self):
        raw = 'prefix ```json\n{"reasoning":"synthetic","top3":[{"diagnosis":"高血压","icd_code":"I10","confidence":80}]}\n```'
        parsed = extract_last_json(raw)
        valid, cleaned = validate_parsed(parsed)
        self.assertTrue(valid)
        self.assertEqual(cleaned["top3"][0]["icd_code"], "I10")

    def test_token_alignment_across_split_utf8_characters(self):
        content = "高血压"
        encoded = content.encode("utf-8")
        entries = [
            {"token": "", "bytes": list(encoded[:2]), "logprob": -0.1},
            {"token": "", "bytes": list(encoded[2:5]), "logprob": -0.2},
            {"token": "", "bytes": list(encoded[5:]), "logprob": -0.3},
        ]
        result = collect_diag_logprobs(content, entries, [content])
        self.assertTrue(result["alignment_ok"])
        self.assertEqual(result["match_fail"], [])
        self.assertAlmostEqual(result["top1_mean"], -0.2)


if __name__ == "__main__":
    unittest.main()
