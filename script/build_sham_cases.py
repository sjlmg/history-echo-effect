#!/usr/bin/env python3
"""Remove non-reference history visits as a count-matched masking control."""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

CODE3_RE = re.compile(r"^([A-Z]\d{2})")


def code3_of(code):
    if not code:
        return None
    match = CODE3_RE.match(str(code).strip().replace(" ", ""))
    return match.group(1) if match else None


def visit_code3s(visit):
    return {code for code in (code3_of(item.get("code")) for item in visit.get("诊断", [])) if code}


def sham_case(case, rng):
    reference = case["primary_diagnosis"]["code3"]
    visits = case["arm_B"]["历史就诊"]
    carrying = [visit for visit in visits if reference and reference in visit_code3s(visit)]
    non_carrying = [visit for visit in visits if not (reference and reference in visit_code3s(visit))]
    k = len(carrying)
    n_remove = min(k, len(non_carrying))
    removed = rng.sample(non_carrying, n_remove) if n_remove else []
    removed_ids = {id(visit) for visit in removed}
    kept = [visit for visit in visits if id(visit) not in removed_ids]
    sham = json.loads(json.dumps(case, ensure_ascii=False))
    sham["arm_B"]["历史就诊"] = kept
    sham["history_len"] = len(kept)
    sham["history_all_codes"] = sorted({code for visit in kept for code in visit_code3s(visit)})
    sham["sham_removed_visits"] = n_remove
    sham["sham_true_k"] = k
    sham["sham_visit_matched"] = n_remove == k
    if sum(reference in visit_code3s(visit) for visit in kept) != k:
        raise ValueError("A reference-supporting visit was removed")
    if any(reference in visit_code3s(visit) for visit in removed):
        raise ValueError("A removed visit contained the reference category")
    return sham


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/cases.example.jsonl"))
    parser.add_argument("--masked", type=Path, default=Path("examples/masked_cases.example.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("examples/sham_cases.example.jsonl"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with args.masked.open(encoding="utf-8") as handle:
        eligible = {
            f"{case['patient_id']}#{case['visit_idx']}"
            for case in map(json.loads, (line for line in handle if line.strip()))
            if case["stratum"] == "seen"
        }
    rng = random.Random(args.seed)
    counts = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            case = json.loads(line)
            key = f"{case['patient_id']}#{case['visit_idx']}"
            if case["stratum"] != "seen" or key not in eligible:
                continue
            sham = sham_case(case, rng)
            target.write(json.dumps(sham, ensure_ascii=False) + "\n")
            counts["output"] += 1
            counts["visit_matched"] += sham["sham_visit_matched"]
            counts["removed_visits"] += sham["sham_removed_visits"]
    print(json.dumps(dict(counts), ensure_ascii=False))
    print(f"Saved sham cases to {args.output}")


if __name__ == "__main__":
    main()
