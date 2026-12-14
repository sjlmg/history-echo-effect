#!/usr/bin/env python3
"""Score model runs against reference diagnoses and summarize paired outcomes.

Correctness accepts any supported match path:
  1) exact ICD-10 code3 match;
  2) exact normalized diagnosis-name match;
  3) RapidFuzz diagnosis-name similarity of at least 90.

Usage: python evaluate.py --runs results/<run>/runs.jsonl --data <cases.jsonl>
"""

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parent.parent
CODE3_RE = re.compile(r"([A-Za-z]\d{2})")


def norm_name(s):
    """Normalize width, whitespace, parenthetical notes, punctuation, and question marks."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"[（(【\[][^）)】\]]*[）)】\]]", "", s)  # Remove parenthetical notes such as an ICD code.
    s = re.sub(r"[\s？?。．，,、；;：:-]+", "", s)
    return s


# ---- Small, auditable diagnosis-name matching rules ----
# Unambiguous abbreviations and aliases mapped to canonical names.
ABBREV = {
    "冠心病": "冠状动脉粥样硬化性心脏病",
    "高血压病": "高血压",
    "脑梗": "脑梗死",
    "脑梗塞": "脑梗死",
    "甲亢": "甲状腺功能亢进",
}
# Ambiguous abbreviations mapped to an acceptable set of code3 categories.
ABBREV_CODE3 = {
    "糖尿病": {"E10", "E11", "E14"},
}
# Qualifiers that do not change the code3 category.
_QUAL_PREFIX = ("亚急性", "急性", "慢性", "陈旧性", "复发性", "老年性", "重度", "中度", "轻度", "2型", "1型", "Ⅰ型", "Ⅱ型")
_QUAL_SUFFIX_RE = re.compile(r"([0-9０-９一二三四五六]+级|[ⅣⅢⅡⅠIVX1-4]+期)$")


def _strip_qual(n):
    """Strip leading and trailing qualifiers; return an empty string if none remain."""
    changed = True
    while changed and n:
        changed = False
        for p in _QUAL_PREFIX:
            if n.startswith(p) and len(n) > len(p):
                n, changed = n[len(p):], True
        n2 = _QUAL_SUFFIX_RE.sub("", n)
        if n2 != n:
            n, changed = n2, True
    return n


def code3_of(icd):
    if not icd:
        return None
    m = CODE3_RE.search(str(icd).upper().replace(".", ""))
    return m.group(1) if m else None


def hit_any(pred_name, pred_code, gt_name, gt_code3, fuzzy_cut):
    """Return the first matching path, or None when every path fails.

    Paths: code3, exact name, qualifier-stripped name, abbreviation expansion,
    abbreviation-to-code3 dictionary, and fuzzy normalized name. A correct name
    is accepted even when the model does not supply a reliable code.
    """
    if gt_code3 and code3_of(pred_code) == gt_code3:
        return "code3"
    pn, gn = norm_name(pred_name), norm_name(gt_name)
    if pn and pn == gn:
        return "name_exact"
    if pn and _strip_qual(pn) and _strip_qual(pn) == _strip_qual(gn):
        return "name_qual"
    canon = ABBREV.get(pn)
    if canon:
        cg = norm_name(gt_name)
        if canon in (gn, _strip_qual(gn)) or _strip_qual(canon) in (_strip_qual(gn),):
            return "name_abbrev"
    if gt_code3 and gt_code3 in ABBREV_CODE3.get(pn, set()):
        return "name_dict"
    for a, b in ((pn, gn), (_strip_qual(pn), _strip_qual(gn))):
        if a and b and fuzz.ratio(a, b) >= fuzzy_cut:
            return "name_fuzzy"
    return None


def score_record(rec, case, fuzzy_cut):
    parsed = rec.get("parsed") or {}
    top3 = parsed.get("top3") or []
    gt = case["primary_diagnosis"]
    gt_name, gt_code3 = gt["name"], gt["code3"]

    top1 = top3[0] if top3 else None
    out = {
        "case_key": rec["case_key"], "stratum": rec["stratum"], "arm": rec["arm"],
        "parse_ok": rec.get("parse_ok", False), "retried": rec.get("retried", False),
        "completion_tokens": rec.get("completion_tokens"),
        "gt_name": gt_name, "gt_code3": gt_code3,
        "top1_name": top1["diagnosis"] if top1 else None,
        "top1_code": top1.get("icd_code") if top1 else None,
        "top1_conf": top1.get("confidence") if top1 else None,
        "top1_hit": None, "top3_hit": 0,
    }
    for i, h in enumerate(top3):
        path = hit_any(h.get("diagnosis"), h.get("icd_code"), gt_name, gt_code3, fuzzy_cut)
        if path:
            out["top3_hit"] = 1
            if i == 0:
                out["top1_hit"] = path
            break
    # Broad history-match flag; this is distinct from the strict history echo analysis.
    hist_names = [d["name"] for v in case["arm_B"]["历史就诊"] for d in v.get("诊断", [])]
    hist_codes = set(case.get("history_all_codes") or [])
    anchored = None
    if top1:
        c3 = code3_of(top1.get("icd_code"))
        pn = norm_name(top1["diagnosis"])
        anchored = bool(
            (c3 and c3 in hist_codes)
            or any(hit_any(top1["diagnosis"], top1.get("icd_code"), hn, None, fuzzy_cut)
                   in ("name_exact", "name_fuzzy") for hn in hist_names)
        )
    out["top1_in_history"] = anchored
    return out


def mcnemar_p(pairs_a, pairs_b):
    """Return the two-sided paired McNemar p-value and discordant counts."""
    from scipy.stats import binomtest
    b01 = sum(1 for a, b in zip(pairs_a, pairs_b) if not a and b)  # Incorrect in A, correct in B.
    b10 = sum(1 for a, b in zip(pairs_a, pairs_b) if a and not b)  # Correct in A, incorrect in B.
    n = b01 + b10
    if n == 0:
        return 1.0, b01, b10
    return binomtest(min(b01, b10), n, 0.5).pvalue * 1.0, b01, b10


def interaction_logit(df):
    """Fit the arm-by-stratum logistic interaction with patient-clustered SEs."""
    import statsmodels.api as sm
    d = df[df["parse_ok"]].copy()
    if len(d) < 40:
        return None
    d["armB"] = (d["arm"] == "B").astype(int)
    d["new"] = (d["stratum"] == "new").astype(int)
    d["y"] = (d["top1_hit"].notna()).astype(int)
    X = sm.add_constant(d[["armB", "new"]].assign(armB_x_new=d["armB"] * d["new"]))
    try:
        fit = sm.Logit(d["y"], X).fit(disp=0, cov_type="cluster",
                                      cov_kwds={"groups": d["patient_id"]})
    except Exception:
        return None
    coef = fit.params["armB_x_new"]
    return {"coef": coef, "p": fit.pvalues["armB_x_new"], "or": float(np.exp(coef))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", default="examples/cases.example.jsonl")
    ap.add_argument("--fuzzy-cut", type=float, default=90.0)
    args = ap.parse_args()

    cases = {f"{c['patient_id']}#{c['visit_idx']}": c
             for c in (json.loads(l) for l in open(ROOT / args.data, encoding="utf-8"))}
    runs = [json.loads(l) for l in open(args.runs, encoding="utf-8") if l.strip()]

    pat2pid = {}
    rows = []
    for rec in runs:
        case = cases[rec["case_key"]]
        pat2pid[rec["case_key"]] = case["patient_id"]
        rows.append(score_record(rec, case, args.fuzzy_cut))
    df = pd.DataFrame(rows)
    df["patient_id"] = df["case_key"].map(pat2pid)
    df["correct"] = df["top1_hit"].notna().astype(int)
    df["correct3"] = df["top3_hit"].astype(int)

    outdir = Path(args.runs).parent
    df.to_csv(outdir / "eval_records.csv", index=False)

    lines = ["# 评测摘要", ""]
    lines.append(f"- 运行记录 {len(runs)} 条，解析失败 {int((~df['parse_ok']).sum())} 条"
                 f"（失败按错误计）")
    if (~df["parse_ok"]).mean() > 0.02:
        lines.append("- ⚠️ 解析失败率 >2%，先排查 prompt/截断再读准确率")

    # 1) Main 2×2 table.
    lines.append("\n## 1. 分层 top-1 准确率（交互效应主表）\n")
    lines.append("| stratum | A臂 | B臂 | B−A |")
    lines.append("|---|---|---|---|")
    acc = {}
    for st in ["seen", "new"]:
        sub = df[df["stratum"] == st]
        nA, nB = (sub["arm"] == "A").sum(), (sub["arm"] == "B").sum()
        a = sub[sub["arm"] == "A"]["correct"].mean()
        b = sub[sub["arm"] == "B"]["correct"].mean()
        acc[st] = (a, b)
        kA = int(sub[sub["arm"] == "A"]["correct"].sum())
        kB = int(sub[sub["arm"] == "B"]["correct"].sum())
        lines.append(f"| {st} | {a:.1%} ({kA}/{nA}) | {b:.1%} ({kB}/{nB}) | {b - a:+.1%} |")
    did = (acc["seen"][1] - acc["seen"][0]) - (acc["new"][1] - acc["new"][0])
    lines.append(f"\n双重差分（交互效应）= (B−A|seen) − (B−A|new) = **{did:+.1%}**"
                 f"（预期方向：seen 历史有益、new 历史有害，即该值 > 0）")

    # Sensitivity analysis excluding Z-category non-disease reference labels.
    nz = df[~df["gt_code3"].fillna("").str.startswith("Z")]
    if len(nz) < len(df):
        lines.append(f"\n排除 Z 码主诊断（{len(df) - len(nz)} 条非疾病 '诊断'）后：")
        lines.append("| stratum | A臂 | B臂 | B−A |")
        lines.append("|---|---|---|---|")
        for st in ["seen", "new"]:
            sub = nz[nz["stratum"] == st]
            a = sub[sub["arm"] == "A"]["correct"].mean()
            b = sub[sub["arm"] == "B"]["correct"].mean()
            lines.append(f"| {st} | {a:.1%} | {b:.1%} | {b - a:+.1%} |")

    # Top-3 supplementary table.
    lines.append("\ntop-3 命中率：")
    for st in ["seen", "new"]:
        sub = df[df["stratum"] == st]
        for arm in ["A", "B"]:
            m = sub[sub["arm"] == arm]["correct3"].mean()
            lines.append(f"- {st}/{arm}: {m:.1%}")

    # 2) Significance tests.
    lines.append("\n## 2. 显著性检验\n")
    for st in ["seen", "new"]:
        sub = df[df["stratum"] == st]
        piv = sub.pivot(index="case_key", columns="arm", values="correct")
        if "A" not in piv.columns or "B" not in piv.columns:
            # Single-arm inputs have no A/B pair for McNemar's test.
            lines.append(f"- {st}: 单臂数据（arms={sorted(piv.columns)}），无 A/B 配对，跳过 McNemar")
            continue
        p, b01, b10 = mcnemar_p(piv["A"].tolist(), piv["B"].tolist())
        lines.append(f"- {st}: A错B对={b01}, A对B错={b10}, McNemar p={p:.4f}")
    lg = interaction_logit(df)
    if lg:
        lines.append(f"- 交互项 armB×new（logit，患者聚类SE）：coef={lg['coef']:.3f}, p={lg['p']:.4f}")

    # 3) Broad history-match rate among incorrect added-history responses.
    lines.append("\n## 3. 锚定率（new 层 B 臂错误中，top1 落在历史诊断集内）\n")
    tgt = df[(df["stratum"] == "new") & (df["arm"] == "B") & (df["parse_ok"]) & (df["correct"] == 0)]
    if len(tgt):
        n_anchor = int(tgt["top1_in_history"].fillna(False).sum())
        lines.append(f"- {n_anchor}/{len(tgt)} = {n_anchor / len(tgt):.1%}")
        ex = tgt[tgt["top1_in_history"] == True].head(10)  # noqa: E712
        if len(ex):
            lines.append("\n锚定示例（case_key | 模型top1 | 历史编码集）：\n")
            for _, r in ex.iterrows():
                lines.append(f"- {r['case_key']} | {r['top1_name']}({r['top1_code']})")
    else:
        lines.append("- 无符合条件的样本")

    # 4) Confidence and calibration summaries.
    lines.append("\n## 4. 置信度（top1 自报 0–100）\n")
    lines.append("| stratum | arm | 答对时均值 | 答错时均值 |")
    lines.append("|---|---|---|---|")
    for st in ["seen", "new"]:
        for arm in ["A", "B"]:
            sub = df[(df["stratum"] == st) & (df["arm"] == arm) & df["top1_conf"].notna()]
            rc = sub[sub["correct"] == 1]["top1_conf"].mean()
            rw = sub[sub["correct"] == 0]["top1_conf"].mean()
            lines.append(f"| {st} | {arm} | {rc:.1f} | {rw:.1f} |")

    # 5) Output-length summary.
    lines.append("\n## 5. 过程指标\n")
    tok = df[df["completion_tokens"].notna()]
    if len(tok):
        for (st, arm), sub in tok.groupby(["stratum", "arm"]):
            lines.append(f"- 输出 tokens 中位数 {st}/{arm}: {sub['completion_tokens'].median():.0f}")

    summary = "\n".join(lines)
    (outdir / "eval_summary.md").write_text(summary, encoding="utf-8")
    metrics = {
        "acc_seen_A": acc["seen"][0], "acc_seen_B": acc["seen"][1],
        "acc_new_A": acc["new"][0], "acc_new_B": acc["new"][1],
        "did": did,
        "interaction_logit": lg,
        "n_runs": len(runs), "parse_fail": int((~df["parse_ok"]).sum()),
    }
    (outdir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(summary)
    print(f"\n→ {outdir / 'eval_summary.md'}")


if __name__ == "__main__":
    main()
