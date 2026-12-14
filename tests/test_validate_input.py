import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "script"))

from mask_history import mask_case
from validate_input import validate_case, validate_file


class InputValidationTests(unittest.TestCase):
    def setUp(self):
        with (ROOT / "examples" / "cases.example.jsonl").open(encoding="utf-8") as handle:
            self.cases = [json.loads(line) for line in handle if line.strip()]

    def test_valid_file(self):
        count, errors = validate_file(ROOT / "examples" / "cases.example.jsonl")
        self.assertEqual(count, 2)
        self.assertEqual(errors, [])

    def test_missing_field_is_rejected(self):
        case = copy.deepcopy(self.cases[0])
        del case["arm_A"]
        self.assertIn("missing field: arm_A", validate_case(case))

    def test_current_information_must_match(self):
        case = copy.deepcopy(self.cases[0])
        case["arm_B"]["当次信息"]["年龄"] += 1
        self.assertIn("arm_B.当次信息 must exactly equal arm_A", validate_case(case))

    def test_history_codes_and_stratum_are_checked(self):
        case = copy.deepcopy(self.cases[0])
        case["history_all_codes"] = []
        self.assertTrue(any("history_all_codes" in error for error in validate_case(case)))

    def test_masked_case_retains_original_stratum(self):
        masked = mask_case(self.cases[0])
        self.assertEqual(masked["stratum"], "seen")
        self.assertNotIn("I10", masked["history_all_codes"])
        self.assertEqual(masked["history_len"], len(masked["arm_B"]["历史就诊"]))
        self.assertEqual(validate_case(masked), [])

    def test_duplicate_case_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicates.jsonl"
            path.write_text(json.dumps(self.cases[0], ensure_ascii=False) + "\n" + json.dumps(self.cases[0], ensure_ascii=False) + "\n", encoding="utf-8")
            _, errors = validate_file(path)
        self.assertTrue(any("duplicate case key" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
