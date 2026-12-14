import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "script"
EXAMPLES = ROOT / "examples"


class OfflinePipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.work = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        with (EXAMPLES / "cases.example.jsonl").open(encoding="utf-8") as handle:
            self.cases = [json.loads(line) for line in handle if line.strip()]
        with (EXAMPLES / "model_outputs.example.jsonl").open(encoding="utf-8") as handle:
            self.outputs = [json.loads(line) for line in handle if line.strip()]

    def run_cli(self, *args):
        command = [sys.executable, *map(str, args)]
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, msg=f"Command failed: {command}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}")
        return result

    def write_jsonl(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")

    def evaluate(self, name, cases):
        runs = self.work / name / "runs.jsonl"
        self.run_cli(SCRIPT / "evaluate.py", "--runs", runs, "--data", cases)
        return runs.parent / "eval_records.csv"

    def test_complete_offline_workflow(self):
        runs = self.work / "main" / "runs.jsonl"
        self.write_jsonl(runs, self.outputs)
        cases = EXAMPLES / "cases.example.jsonl"
        self.run_cli(SCRIPT / "validate_input.py", cases)
        evaluation = self.evaluate("main", cases)

        with evaluation.open(encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle))
        self.assertEqual(len(records), 4)
        accuracy = {(row["case_key"], row["arm"]): int(row["correct"]) for row in records}
        self.assertEqual(accuracy[("SYNTH_001#3", "A")], 0)
        self.assertEqual(accuracy[("SYNTH_001#3", "B")], 1)
        self.assertEqual(accuracy[("SYNTH_002#4", "A")], 1)
        self.assertEqual(accuracy[("SYNTH_002#4", "B")], 0)

        echo_path = self.work / "history_echo.json"
        self.run_cli(
            SCRIPT / "history_echo_analysis.py",
            "--eval-records", f"synthetic={evaluation}",
            "--cases", cases,
            "--output", echo_path,
            "--bootstrap", "100",
        )
        echo = json.loads(echo_path.read_text(encoding="utf-8"))
        self.assertEqual(echo["synthetic"]["new"]["main"]["difference_pp"], 100.0)
        self.assertEqual(echo["synthetic"]["seen"]["main"]["difference_pp"], -100.0)
        serialized = json.dumps(echo, ensure_ascii=False)
        self.assertNotIn("SYNTH_001", serialized)
        self.assertNotIn("SYNTH_002", serialized)

        self.run_cli(
            SCRIPT / "analysis_confidence.py",
            "--eval-csv", evaluation,
            "--outdir", self.work / "analysis",
            "--tag", "synthetic",
            "--bootstrap", "100",
        )
        confidence = json.loads((self.work / "analysis" / "synthetic" / "confidence_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(confidence["new_paired_dconf"]["mean"], 10.0)
        self.assertEqual(confidence["confidence_review_new"]["operating_points"][0]["delta_risk_pp"], 100.0)

        masked_cases = self.work / "masked.jsonl"
        sham_cases = self.work / "sham.jsonl"
        swapped_cases = self.work / "swapped.jsonl"
        self.run_cli(SCRIPT / "mask_history.py", "--input", cases, "--output", masked_cases)
        self.run_cli(SCRIPT / "build_sham_cases.py", "--input", cases, "--masked", masked_cases, "--output", sham_cases)
        self.run_cli(SCRIPT / "build_histswap.py", "--input", cases, "--n", "1", "--out", swapped_cases)
        for derived in (masked_cases, sham_cases, swapped_cases):
            self.run_cli(SCRIPT / "validate_input.py", derived)

        by_key_arm = {(row["case_key"], row["arm"]): row for row in self.outputs}
        masked_outputs = []
        for row in map(json.loads, masked_cases.read_text(encoding="utf-8").splitlines()):
            source_arm = "A" if row["stratum"] == "seen" else "B"
            output = dict(by_key_arm[(f"{row['patient_id']}#{row['visit_idx']}", source_arm)])
            output["arm"] = "B"
            masked_outputs.append(output)
        self.write_jsonl(self.work / "masked" / "runs.jsonl", masked_outputs)
        masked_eval = self.evaluate("masked", masked_cases)

        sham_outputs = []
        for row in map(json.loads, sham_cases.read_text(encoding="utf-8").splitlines()):
            output = dict(by_key_arm[(f"{row['patient_id']}#{row['visit_idx']}", "B")])
            sham_outputs.append(output)
        self.write_jsonl(self.work / "sham" / "runs.jsonl", sham_outputs)
        sham_eval = self.evaluate("sham", sham_cases)

        sham_result = self.work / "sham_analysis.csv"
        self.run_cli(
            SCRIPT / "analysis_sham.py",
            "--full-eval", evaluation,
            "--masked-eval", masked_eval,
            "--sham-eval", sham_eval,
            "--sham-cases", sham_cases,
            "--output", sham_result,
        )
        with sham_result.open(encoding="utf-8", newline="") as handle:
            rows = {row["slice"]: row for row in csv.DictReader(handle)}
        self.assertAlmostEqual(float(rows["visit_matched"]["acc_S_minus_C"]), 100.0)

        logprob_outputs = []
        for index, row in enumerate(self.outputs):
            row = dict(row)
            row["lp"] = {
                "top1_mean": -0.5 + index * 0.05,
                "p_top1_softmax": 0.5 + index * 0.02,
                "n_tokens": [3],
                "alignment_ok": True,
                "match_fail": [],
            }
            logprob_outputs.append(row)
        logprob_runs = self.work / "logprob" / "runs.jsonl"
        self.write_jsonl(logprob_runs, logprob_outputs)
        self.run_cli(
            SCRIPT / "analysis_logprob_conf.py",
            "--runs", logprob_runs,
            "--data", cases,
            "--tag", "synthetic",
            "--outdir", self.work / "logprob_analysis",
        )
        metrics = json.loads((self.work / "logprob_analysis" / "synthetic" / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["n_pairs_new"], 1)
        self.assertEqual(metrics["n_pairs_seen"], 1)


if __name__ == "__main__":
    unittest.main()
