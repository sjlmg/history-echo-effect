#!/usr/bin/env python3
"""Compute paired non-reference history echo effects from evaluation records."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

CODE3_RE = re.compile(r"^[A-Z][0-9][0-9]$")


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def case_key(case):
    return f"{case['patient_id']}#{case['visit_idx']}"


def load_eval_pairs(path):
    paired = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["case_key"]
            arm = row["arm"]
            if arm not in {"A", "B"}:
                raise ValueError(f"Unexpected arm {arm!r} in {path}")
            if arm in paired[key]:
                raise ValueError(f"Duplicate {key}/{arm} in {path}")
            paired[key][arm] = row
    incomplete = [key for key, arms in paired.items() if set(arms) != {"A", "B"}]
    if incomplete:
        raise ValueError(f"Incomplete A/B pairs in {path}: {len(incomplete)}")
    return paired


def code3(value):
    return value.strip()[:3].upper() if value and value.strip() else ""


def patient_bootstrap(entries, iterations, seed):
    clusters = defaultdict(lambda: [0, 0])
    for entry in entries:
        clusters[entry["patient_id"]][0] += int(entry["match_b"]) - int(entry["match_a"])
        clusters[entry["patient_id"]][1] += 1
    matrix = np.asarray(list(clusters.values()), dtype=int)
    if not len(matrix):
        return [None, None], 0
    rng = np.random.default_rng(seed)
    estimates = []
    remaining = iterations
    while remaining:
        size = min(100, remaining)
        weights = rng.multinomial(len(matrix), np.full(len(matrix), 1 / len(matrix)), size=size)
        estimates.extend((weights @ matrix[:, 0]) / (weights @ matrix[:, 1]))
        remaining -= size
    low, high = np.quantile(estimates, [0.025, 0.975])
    return [100 * float(low), 100 * float(high)], len(matrix)


def summarize(entries, iterations, seed):
    planned = len(entries)
    nonempty = [entry for entry in entries if entry["code_a"] and entry["code_b"]]
    standard = [entry for entry in nonempty if CODE3_RE.fullmatch(entry["code_a"]) and CODE3_RE.fullmatch(entry["code_b"])]
    result = {"planned_pairs": planned, "pairs_nonempty": len(nonempty), "excluded_empty": planned - len(nonempty)}
    for name, selected in (("main", nonempty), ("all_planned", entries), ("valid_code3", standard)):
        if not selected:
            result[name] = None
            continue
        count_a = sum(entry["match_a"] for entry in selected)
        count_b = sum(entry["match_b"] for entry in selected)
        difference = 100 * (count_b - count_a) / len(selected)
        interval, patients = patient_bootstrap(selected, iterations, seed)
        switch_in = sum(not entry["match_a"] and entry["match_b"] for entry in selected)
        switch_out = sum(entry["match_a"] and not entry["match_b"] for entry in selected)
        denominator = switch_in + switch_out
        result[name] = {
            "pairs": len(selected),
            "patients": patients,
            "no_added_match_n": int(count_a),
            "added_match_n": int(count_b),
            "difference_pp": difference,
            "cluster_bootstrap_95_pp": interval,
            "bootstrap_iterations": iterations,
            "seed": seed,
            "switch_in": switch_in,
            "switch_out": switch_out,
            "mcnemar_exact_p_unadjusted": float(binomtest(min(switch_in, switch_out), denominator, 0.5).pvalue) if denominator else 1.0,
        }
    return result


def analyze(path, cases, iterations, seed):
    pairs = load_eval_pairs(path)
    missing = [key for key in pairs if key not in cases]
    if missing:
        raise ValueError(f"Evaluation records absent from cases: {len(missing)}")
    output = {}
    for stratum in ("new", "seen"):
        entries = []
        for key, arms in pairs.items():
            if arms["A"]["stratum"] != stratum:
                continue
            if arms["A"]["stratum"] != arms["B"]["stratum"]:
                raise ValueError(f"Stratum mismatch for {key}")
            case = cases[key]
            reference = arms["A"]["gt_code3"].strip().upper()
            if reference != case["primary_diagnosis"]["code3"] or arms["B"]["gt_code3"].strip().upper() != reference:
                raise ValueError(f"Reference diagnosis mismatch for {key}")
            history = set(case["history_all_codes"])
            if (reference in history) != (stratum == "seen"):
                raise ValueError(f"History coverage mismatch for {key}")
            codes = {arm: code3(arms[arm]["top1_code"]) for arm in ("A", "B")}
            entries.append({
                "patient_id": case["patient_id"],
                "code_a": codes["A"],
                "code_b": codes["B"],
                "match_a": bool(codes["A"] and codes["A"] != reference and codes["A"] in history),
                "match_b": bool(codes["B"] and codes["B"] != reference and codes["B"] in history),
            })
        output[stratum] = summarize(entries, iterations, seed)
    return output


def parse_spec(value):
    if "=" in value:
        label, path = value.split("=", 1)
        return label, Path(path)
    path = Path(value)
    return path.parent.name, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-records", action="append", required=True,
                        help="Evaluation CSV, optionally prefixed with LABEL=")
    parser.add_argument("--cases", type=Path, default=Path("examples/cases.example.jsonl"))
    parser.add_argument("--output", type=Path, required=True, help="Aggregate JSON output")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    cases = {case_key(case): case for case in read_jsonl(args.cases)}
    results = {}
    for spec in args.eval_records:
        label, path = parse_spec(spec)
        if label in results:
            parser.error(f"Duplicate label: {label}")
        results[label] = analyze(path, cases, args.bootstrap, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"Saved aggregate results to {args.output}")


if __name__ == "__main__":
    main()
