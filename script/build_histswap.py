#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Construct history-substitution cases with deterministic donor matching.

Donor rules, in order:
  R1: donor and recipient are different patients, and each donor is used once;
  R2: donor and recipient history windows have the same number of visits;
  R3: donor history excludes the recipient's reference ICD-10 code3;
  R4: match department exactly (L0), then broad specialty (L1), then any department (L2).

The output preserves the input schema, replaces only arm_B history, and adds provenance.

Usage:
  python script/build_histswap.py --n 1 --out examples/histswap_cases.example.jsonl
  python script/build_histswap.py --n 2000 --input <cases.jsonl> --out <histswap.jsonl>
"""
import argparse
import collections
import copy
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BROAD_DEPT_KEYS = ["心内", "心外", "呼吸", "消化", "内分泌", "肾内", "血液", "风湿免疫", "感染",
                   "神经内", "神经外", "肿瘤", "中医", "全科", "老年", "急诊", "儿科", "妇科",
                   "产科", "外科", "骨科", "泌尿", "皮肤", "口腔", "眼科", "耳鼻喉", "康复", "精神", "介入"]


def broad_dept(dept: str) -> str:
    for k in BROAD_DEPT_KEYS:
        if k in dept:
            return k
    return dept


def history_main_dept(visits) -> str:
    """Return the most frequent department in a donor history window."""
    cnt = collections.Counter((v.get("科室") or "").strip() for v in visits)
    cnt.pop("", None)
    return cnt.most_common(1)[0][0] if cnt else ""


def history_codes3(case) -> set:
    return set(case.get("history_all_codes") or [])


def donor_history_codes3(donor) -> set:
    """Return donor code3 categories, deriving them from diagnoses if necessary."""
    if donor.get("history_all_codes"):
        return set(donor["history_all_codes"])
    codes = set()
    for v in donor["arm_B"]["历史就诊"]:
        for d in v.get("诊断", []) or []:
            c = (d.get("code") or "").strip()
            if len(c) >= 3:
                codes.add(c[:3].upper())
    return codes


def sample_cases(cases, n, seed):
    """Sample cases in randomly shuffled patient order until reaching n."""
    pids = sorted({c["patient_id"] for c in cases})
    rng = random.Random(seed)
    rng.shuffle(pids)
    by_pid = collections.defaultdict(list)
    for c in cases:
        by_pid[c["patient_id"]].append(c)
    picked = []
    for p in pids:
        for c in sorted(by_pid[p], key=lambda x: x["visit_idx"]):
            picked.append(c)
            if len(picked) >= n:
                return picked
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input", default="examples/cases.example.jsonl")
    ap.add_argument("--out", default="examples/histswap_cases.example.jsonl")
    args = ap.parse_args()

    all_cases = [json.loads(l) for l in open(ROOT / args.input, encoding="utf-8") if l.strip()]
    # Verify that stratum agrees with reference-code membership in the patient's own history.
    bad = sum(1 for c in all_cases
              if (c["primary_diagnosis"]["code3"] in (c.get("history_all_codes") or [])) != (c["stratum"] == "seen"))
    assert bad == 0, f"code3 口径与 stratum 字段不一致 {bad} 条，停止构造"

    donor_pool = sorted(all_cases, key=lambda c: (c["patient_id"], c["visit_idx"]))
    targets = [c for c in all_cases if c["stratum"] == "new"]
    picked = sample_cases(targets, args.n, args.seed)
    used_donors = set()
    out_rows, stats = [], collections.Counter()

    for c in picked:
        target_code3 = c["primary_diagnosis"]["code3"]
        donor = level = None
        for cand in donor_pool:
            if cand["patient_id"] == c["patient_id"] or cand["patient_id"] in used_donors:
                continue
            if cand["history_len"] != c["history_len"]:
                continue
            if target_code3 in donor_history_codes3(cand):
                continue
            ddept = history_main_dept(cand["arm_B"]["历史就诊"])
            if ddept == c["dept"]:
                donor, level = cand, "L0"
                break
        if donor is None:
            for cand in donor_pool:
                if cand["patient_id"] == c["patient_id"] or cand["patient_id"] in used_donors:
                    continue
                if cand["history_len"] != c["history_len"]:
                    continue
                if target_code3 in donor_history_codes3(cand):
                    continue
                ddept = history_main_dept(cand["arm_B"]["历史就诊"])
                if broad_dept(ddept) == broad_dept(c["dept"]):
                    donor, level = cand, "L1"
                    break
        if donor is None:
            for cand in donor_pool:
                if cand["patient_id"] == c["patient_id"] or cand["patient_id"] in used_donors:
                    continue
                if cand["history_len"] != c["history_len"]:
                    continue
                if target_code3 in donor_history_codes3(cand):
                    continue
                donor, level = cand, "L2"
                break
        if donor is None:
            stats["无供体"] += 1
            continue
        used_donors.add(donor["patient_id"])
        stats[level] += 1

        new_case = copy.deepcopy(c)
        new_case["arm_B"]["历史就诊"] = copy.deepcopy(donor["arm_B"]["历史就诊"])
        new_case["swap_provenance"] = {
            "donor_patient_id": donor["patient_id"], "donor_visit_idx": donor["visit_idx"],
            "match_level": level, "donor_main_dept": history_main_dept(donor["arm_B"]["历史就诊"]),
            "target_code3": target_code3,
            "own_codes3": sorted(history_codes3(c)), "donor_codes3": sorted(donor_history_codes3(donor)),
            "own_hist_chars": sum(len(json.dumps(v, ensure_ascii=False)) for v in c["arm_B"]["历史就诊"]),
            "donor_hist_chars": sum(len(json.dumps(v, ensure_ascii=False)) for v in donor["arm_B"]["历史就诊"]),
        }
        out_rows.append(new_case)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"构造完成 {len(out_rows)} 例 -> {out_path}")
    print(f"匹配分级: {dict(stats)}（L0=科室精确 L1=同大科 L2=放宽）")
    chars_old = sum(r["swap_provenance"]["own_hist_chars"] for r in out_rows)
    chars_new = sum(r["swap_provenance"]["donor_hist_chars"] for r in out_rows)
    print(f"病史块字符量: 本人史合计 {chars_old} vs 供体史合计 {chars_new}（比 {chars_new/max(chars_old,1):.2f}）")
    overlap = sum(1 for r in out_rows
                  if set(r["swap_provenance"]["own_codes3"]) & set(r["swap_provenance"]["donor_codes3"]))
    print(f"供体-本人史诊断类别有重合的病例: {overlap}/{len(out_rows)}（重合≠违规，违规=含正确诊断，已排除）")


if __name__ == "__main__":
    main()
