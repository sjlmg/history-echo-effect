#!/usr/bin/env python3
"""Remove history visits containing the current reference ICD-10 category."""

import argparse
import json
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


def mask_case(case):
    reference = case["primary_diagnosis"]["code3"]
    kept, removed = [], 0
    for visit in case["arm_B"]["历史就诊"]:
        if reference and reference in visit_code3s(visit):
            removed += 1
        else:
            kept.append(visit)
    if not kept:
        return None
    masked = json.loads(json.dumps(case, ensure_ascii=False))
    masked["arm_B"]["历史就诊"] = kept
    masked["history_len"] = len(kept)
    masked["history_all_codes"] = sorted({code for visit in kept for code in visit_code3s(visit)})
    masked["masked_removed_visits"] = removed
    if any(reference in visit_code3s(visit) for visit in kept):
        raise ValueError("Reference category remained in masked history")
    return masked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("examples/cases.example.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("examples/masked_cases.example.jsonl"))
    args = parser.parse_args()
    counts = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            case = json.loads(line)
            counts["input"] += 1
            masked = mask_case(case)
            if masked is None:
                counts["dropped_empty"] += 1
                continue
            counts[f"kept_{case['stratum']}"] += 1
            counts["removed_visits"] += masked["masked_removed_visits"]
            target.write(json.dumps(masked, ensure_ascii=False) + "\n")
    print(json.dumps(dict(counts), ensure_ascii=False))
    print(f"Saved masked cases to {args.output}")


if __name__ == "__main__":
    main()
