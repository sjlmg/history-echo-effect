#!/usr/bin/env python3
"""Compare no-added, full, masked and count-matched sham history arms."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def mcnemar(reference, comparison):
    n01 = int(np.sum((reference == 0) & (comparison == 1)))
    n10 = int(np.sum((reference == 1) & (comparison == 0)))
    difference = (comparison.mean() - reference.mean()) * 100
    p_value = stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return difference, float(p_value)


def paired_confidence(reference, comparison):
    valid = ~(np.isnan(reference) | np.isnan(comparison))
    if valid.sum() < 2:
        return float(np.mean(comparison[valid] - reference[valid])) if valid.any() else None, None
    result = stats.ttest_rel(comparison[valid], reference[valid])
    return float(np.mean(comparison[valid] - reference[valid])), float(result.pvalue)


def load_arm(path, arm=None):
    frame = pd.read_csv(path, dtype={"patient_id": str})
    if arm:
        frame = frame[frame["arm"] == arm]
    if frame["case_key"].duplicated().any():
        raise ValueError(f"Duplicate case keys in {path}")
    return frame.set_index("case_key")[["correct", "top1_conf"]]


def summarize(frame, label):
    row = {"slice": label, "n": len(frame)}
    for arm in ("a", "b", "c", "s"):
        row[f"acc_{arm}"] = float(frame[arm].mean() * 100)
        row[f"conf_{arm}"] = float(frame[f"conf_{arm}"].mean())
    for name, (reference, comparison) in {
        "B_minus_A": ("a", "b"),
        "C_minus_B": ("b", "c"),
        "C_minus_A": ("a", "c"),
        "S_minus_C": ("c", "s"),
        "S_minus_A": ("a", "s"),
        "B_minus_S": ("s", "b"),
    }.items():
        row[f"acc_{name}"], row[f"p_{name}"] = mcnemar(frame[reference].values, frame[comparison].values)
        row[f"conf_{name}"], row[f"confp_{name}"] = paired_confidence(
            frame[f"conf_{reference}"].values.astype(float),
            frame[f"conf_{comparison}"].values.astype(float),
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-eval", type=Path, required=True, help="CSV containing original A and B arms")
    parser.add_argument("--masked-eval", type=Path, required=True, help="CSV containing masked B responses")
    parser.add_argument("--sham-eval", type=Path, required=True, help="CSV containing sham B responses")
    parser.add_argument("--sham-cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Aggregate CSV output")
    parser.add_argument("--summary-json", type=Path)
    args = parser.parse_args()

    a = load_arm(args.full_eval, "A")
    b = load_arm(args.full_eval, "B")
    c = load_arm(args.masked_eval)
    s = load_arm(args.sham_eval)
    frame = a.join(b, rsuffix="_b").join(c, rsuffix="_c").join(s, rsuffix="_s", how="inner")
    frame.columns = ["a", "conf_a", "b", "conf_b", "c", "conf_c", "s", "conf_s"]
    metadata = {
        f"{case['patient_id']}#{case['visit_idx']}": case
        for case in read_jsonl(args.sham_cases)
    }
    frame["visit_matched"] = [metadata[key]["sham_visit_matched"] for key in frame.index]
    frame["k"] = [metadata[key]["sham_true_k"] for key in frame.index]
    rows = [summarize(frame, "all"), summarize(frame[frame["visit_matched"]], "visit_matched")]
    for k in sorted(frame["k"].unique()):
        selected = frame[frame["visit_matched"] & (frame["k"] == k)]
        if len(selected):
            rows.append(summarize(selected, f"matched_k={k}"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(6).to_csv(args.output, index=False)
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"Saved aggregate results to {args.output}")


if __name__ == "__main__":
    main()
