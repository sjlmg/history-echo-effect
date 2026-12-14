#!/usr/bin/env python3
"""Validate JSONL cases before prompt rendering or model inference."""

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_render import REQUIREMENTS, build_prompts, render_history_table  # noqa: E402

CODE3_RE = re.compile(r"^[A-Z]\d{2}$")
REQUIRED_FIELDS = {
    "patient_id": str,
    "visit_idx": int,
    "stratum": str,
    "trivial_match": bool,
    "history_len": int,
    "gap_days": int,
    "dept": str,
    "age": (int, float),
    "gender": str,
    "has_chief_complaint": bool,
    "primary_diagnosis": dict,
    "all_diagnoses": list,
    "history_all_codes": list,
    "arm_A": dict,
    "arm_B": dict,
    "ground_truth": list,
}


def diagnosis_code3(diagnosis):
    code = str(diagnosis.get("code") or "").strip().upper().replace(".", "")
    match = re.match(r"^([A-Z]\d{2})", code)
    return match.group(1) if match else None


def validate_case(case):
    errors = []
    if not isinstance(case, dict):
        return ["case must be a JSON object"]

    for field, expected in REQUIRED_FIELDS.items():
        if field not in case:
            errors.append(f"missing field: {field}")
        else:
            valid_type = isinstance(case[field], expected)
            if expected is not bool and isinstance(case[field], bool):
                valid_type = False
            if not valid_type:
                errors.append(f"invalid type for {field}")
    if errors:
        return errors

    if not case["patient_id"].strip():
        errors.append("patient_id must be nonempty")
    if case["visit_idx"] < 0:
        errors.append("visit_idx must be nonnegative")
    if case["stratum"] not in {"seen", "new"}:
        errors.append("stratum must be 'seen' or 'new'")
    if case["history_len"] < 1:
        errors.append("history_len must be at least 1")
    if case["gap_days"] < 1:
        errors.append("gap_days must be at least 1")
    if not case["dept"].strip() or not case["gender"].strip():
        errors.append("dept and gender must be nonempty")

    primary = case["primary_diagnosis"]
    for field in ("code", "code3", "name", "type"):
        if not isinstance(primary.get(field), str) or not primary[field].strip():
            errors.append(f"primary_diagnosis.{field} must be a nonempty string")
    reference = primary.get("code3", "")
    if not CODE3_RE.fullmatch(reference):
        errors.append("primary_diagnosis.code3 must match [A-Z][0-9][0-9]")

    arm_a = case["arm_A"]
    narrative = arm_a.get("病例信息")
    if not isinstance(narrative, dict) or not str(narrative.get("现病史") or "").strip():
        errors.append("arm_A.病例信息.现病史 must be nonempty")
    if case["arm_B"].get("当次信息") != arm_a:
        errors.append("arm_B.当次信息 must exactly equal arm_A")

    history = case["arm_B"].get("历史就诊")
    if not isinstance(history, list) or not history:
        errors.append("arm_B.历史就诊 must be a nonempty list")
        return errors
    if len(history) != case["history_len"]:
        errors.append("history_len must equal len(arm_B.历史就诊)")

    computed_codes = set()
    for index, visit in enumerate(history):
        if not isinstance(visit, dict):
            errors.append(f"history visit {index} must be an object")
            continue
        for field in ("日期", "科室"):
            if not isinstance(visit.get(field), str) or not visit[field].strip():
                errors.append(f"history visit {index} missing {field}")
        diagnoses = visit.get("诊断")
        if not isinstance(diagnoses, list):
            errors.append(f"history visit {index} 诊断 must be a list")
            continue
        for diagnosis in diagnoses:
            if not isinstance(diagnosis, dict):
                errors.append(f"history visit {index} contains a non-object diagnosis")
                continue
            if not str(diagnosis.get("name") or "").strip():
                errors.append(f"history visit {index} contains an empty diagnosis name")
            code3 = diagnosis_code3(diagnosis)
            if code3:
                computed_codes.add(code3)

    if "swap_provenance" in case:
        donor_codes = set(case["swap_provenance"].get("donor_codes3") or [])
        if donor_codes != computed_codes:
            errors.append("swap_provenance.donor_codes3 does not match the displayed donor history")
    elif set(case["history_all_codes"]) != computed_codes:
        errors.append("history_all_codes does not match the history diagnoses")
    expected_stratum = "seen" if reference in computed_codes else "new"
    derived_markers = {"masked_removed_visits", "sham_removed_visits", "swap_provenance"}
    if not derived_markers.intersection(case) and case["stratum"] != expected_stratum:
        errors.append(f"stratum should be {expected_stratum}")

    try:
        prompts = build_prompts(case)
        history_text = render_history_table(history)
        label = str(case.get("history_label") or "").strip()
        body = f"{label}\n{history_text}" if label and history_text else history_text
        history_block = "\n\n【既往就诊记录】（按时间从远到近排列，供了解病情背景）\n" + body if body else ""
        suffix = "\n\n" + REQUIREMENTS
        expected_b = prompts["A"][:-len(suffix)] + history_block + suffix
        if prompts["B"] != expected_b:
            errors.append("A/B prompts differ beyond the added history block")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"prompt rendering failed: {exc}")
    return errors


def validate_file(path):
    errors = []
    case_keys = set()
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            count += 1
            try:
                case = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {line_number}: invalid JSON: {exc.msg}")
                continue
            for message in validate_case(case):
                errors.append(f"line {line_number}: {message}")
            if isinstance(case, dict) and "patient_id" in case and "visit_idx" in case:
                key = f"{case['patient_id']}#{case['visit_idx']}"
                if key in case_keys:
                    errors.append(f"line {line_number}: duplicate case key {key}")
                case_keys.add(key)
    if count == 0:
        errors.append("input contains no cases")
    return count, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL file to validate")
    args = parser.parse_args()
    count, errors = validate_file(args.input)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        print(f"Validation failed: {count} cases, {len(errors)} errors")
        raise SystemExit(1)
    print(f"Validation passed: {count} cases")


if __name__ == "__main__":
    main()
