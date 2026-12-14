#!/usr/bin/env python3
"""Paired analysis of diagnosis-token logprobs and verbalized confidence.

The primary metric is the length-normalized mean logprob of the first diagnosis.
The secondary metric is its softmax probability across all three diagnosis strings.
Analyses include paired changes, an arm-by-stratum interaction with patient-clustered
SEs, and a within-run comparison with verbalized confidence.

Usage: python analysis_logprob_conf.py --runs <logprob runs> --tag <label>
Output: results/analysis/logprob_conf/<tag>/{analysis.md, metrics.json, paired_records.csv}
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_render import case_key, iter_cases  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def paired_stats(d, label, lines, fmt="{:+.4f}"):
    """Summarize paired differences with a mean, 95% CI, tests, and effect size."""
    from scipy import stats
    d = pd.Series(d).dropna().astype(float)
    n = len(d)
    if n < 3:
        lines.append(f"- {label}: n<3 跳过")
        return {"n": n}
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / math.sqrt(n)
    ci = 1.96 * se
    dz = mean / sd if sd else float("nan")
    t_res = stats.ttest_1samp(d, 0.0)
    try:
        w_p = float(stats.wilcoxon(d).pvalue)
    except ValueError:
        w_p = float("nan")
    lines.append(f"- {label}: mean = **{fmt.format(mean)}**，"
                 f"95%CI [{fmt.format(mean - ci)}, {fmt.format(mean + ci)}]，"
                 f"t({n - 1})={t_res.statistic:.2f}, p={t_res.pvalue:.3g}，"
                 f"Wilcoxon p={w_p:.3g}，dz={dz:+.3f}")
    return {"n": int(n), "mean": float(mean), "ci": [float(mean - ci), float(mean + ci)],
            "t_p": float(t_res.pvalue), "wilcoxon_p": w_p, "dz": float(dz)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", default="examples/cases.example.jsonl")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--outdir", default="results/analysis/logprob_conf")
    args = ap.parse_args()

    pids = {}
    for c in iter_cases(ROOT / args.data):
        pids[case_key(c)] = c["patient_id"]

    recs = []
    with open(args.runs, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))

    rows = []
    for r in recs:
        lp = r.get("lp") or {}
        parsed = r.get("parsed") or {}
        top3 = parsed.get("top3") or []
        rows.append({
            "case_key": r["case_key"], "arm": r["arm"], "stratum": r["stratum"],
            "patient_id": pids.get(r["case_key"]),
            "lp_top1_mean": lp.get("top1_mean"),
            "p_top1": lp.get("p_top1_softmax"),
            "n_tok_top1": (lp.get("n_tokens") or [None])[0],
            "conf": top3[0].get("confidence") if top3 else None,
            "parse_ok": r.get("parse_ok", False),
        })
    df = pd.DataFrame(rows)

    pair_all = []
    for st in ("new", "seen"):
        sub = df[df["stratum"] == st]
        A = sub[sub["arm"] == "A"].set_index("case_key").add_suffix("_A")
        B = sub[sub["arm"] == "B"].set_index("case_key").add_suffix("_B")
        pair = A.join(B, how="inner").reset_index()
        pair = pair[pair["lp_top1_mean_A"].notna() & pair["lp_top1_mean_B"].notna()].copy()
        pair["stratum"] = st
        pair["patient_id"] = pair["patient_id_A"]
        pair["dlp"] = pair["lp_top1_mean_B"] - pair["lp_top1_mean_A"]
        pair["dp"] = pair["p_top1_B"] - pair["p_top1_A"]
        pair["dconf"] = pair["conf_B"] - pair["conf_A"]
        pair_all.append(pair)
    pair = pd.concat(pair_all, ignore_index=True)
    if pair.empty:
        raise SystemExit("无配对记录")
    outdir = ROOT / args.outdir / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    pair.to_csv(outdir / "paired_records.csv", index=False)

    new = pair[pair["stratum"] == "new"]
    seen = pair[pair["stratum"] == "seen"]
    lines = [f"# logprob 置信通道分析（tag={args.tag}）", "",
             f"- 运行记录 {len(recs)} 条；配对 n={len(pair)}"
             f"（new {len(new)}"
             + (f" / seen {len(seen)}" if len(seen) else "") + "，B−A）",
             ""]
    if len(seen) == 0:
        lines.append("（seen 臂未在本文件中：跨层交互与 seen 层单列暂缺）")
        lines.append("")

    # (i) Primary paired logprob analysis in history-uncovered cases.
    lines.append("## (i) 主指标 Δlp = Δ 长度归一化平均 token logprob（new 层，预注册判定）")
    st_new = paired_stats(new["dlp"], "Δlp(new, B−A)", lines)
    if len(seen):
        lines.append("")
        lines.append("## seen 层单列")
        st_seen = paired_stats(seen["dlp"], "Δlp(seen, B−A)", lines)
    if len(new):
        lines.append("")
        lines.append(f"- **判定：{verdict_of(st_new)}**")
    lines.append("")

    # (ii) Arm-by-stratum interaction with patient-clustered SEs.
    lines.append("## (ii) 历史×层交互（lp ~ armB + new + armB×new OLS，患者聚类 SE）")
    try:
        import statsmodels.api as sm
        long = pd.concat([
            pair[["patient_id", "stratum"]].assign(
                armB=0, lp=pair["lp_top1_mean_A"].values),
            pair[["patient_id", "stratum"]].assign(
                armB=1, lp=pair["lp_top1_mean_B"].values),
        ])
        newd = (long["stratum"] == "new").astype(float).values
        armB = long["armB"].astype(float).values
        X = np.column_stack([np.ones(len(long)), armB, newd, armB * newd])
        fit = sm.OLS(long["lp"].astype(float).values, X).fit(
            cov_type="cluster", cov_kwds={"groups": long["patient_id"]})
        names = ["const", "armB", "new", "armB×new"]
        lines.append(f"- n={len(long)} 观测 / {long['patient_id'].nunique()} 患者")
        for i, nm in enumerate(names):
            lines.append(f"- {nm}: coef={fit.params[i]:+.4f}, "
                         f"SE={fit.bse[i]:.4f}, p={fit.pvalues[i]:.3g}")
        lines.append("（armB 主效应 = new 层内效应；armB×new = 交互项，"
                     "负值 = 历史对 lp 的抬升在 new 层弱于 seen 层）")
        ols = {nm: {"coef": float(fit.params[i]), "se": float(fit.bse[i]),
                    "p": float(fit.pvalues[i])} for i, nm in enumerate(names)}
    except Exception as e:  # noqa: BLE001
        ols = None
        lines.append(f"- OLS 跳过：{e}")
    lines.append("")

    # (iii) Within-run verbalized confidence and the secondary logprob metric.
    lines.append("## (iii) 同运行自报置信通道与次指标（new 层）")
    st_conf = paired_stats(new["dconf"], "Δconf(new, B−A)", lines, fmt="{:+.2f}")
    st_dp = paired_stats(new["dp"], "ΔP(top1)（softmax 串级，次指标）", lines)
    lines.append("- 自报置信与 token logprob 并列报告，用于比较两种置信通道")
    lines.append("")

    # Descriptive comparison of logprobs for correct and incorrect responses.
    try:
        from evaluate import score_record
        cases = {case_key(c): c for c in iter_cases(ROOT / args.data)}
        corr = {}
        for r in recs:
            case = cases.get(r["case_key"])
            if case is None:
                continue
            s = score_record(r, case, 90.0)
            corr[(r["case_key"], r["arm"])] = s["top1_hit"] is not None
        for st_ in ("new", "seen"):
            sub = pair[pair["stratum"] == st_]
            sub = sub.assign(
                correct_A=[corr.get((ck, "A")) for ck in sub["case_key"]],
                correct_B=[corr.get((ck, "B")) for ck in sub["case_key"]])
            lines.append(f"## 描述性：lp 分正确/错误（{st_} 层）")
            for arm in ("A", "B"):
                ok = sub[f"correct_{arm}"].notna()
                c1 = sub.loc[ok & sub[f"correct_{arm}"], f"lp_top1_mean_{arm}"]
                c0 = sub.loc[ok & ~sub[f"correct_{arm}"], f"lp_top1_mean_{arm}"]
                if len(c1) and len(c0):
                    lines.append(f"- {arm} 臂：答对 {c1.mean():+.4f}（n={len(c1)}）"
                                 f" vs 答错 {c0.mean():+.4f}（n={len(c0)}），"
                                 f"差={c1.mean() - c0.mean():+.4f}")
        lines.append("")
    except Exception as e:  # noqa: BLE001
        lines.append(f"（描述性评分跳过：{e}）")

    metrics = {
        "tag": args.tag,
        "n_pairs_new": int(len(new)), "n_pairs_seen": int(len(seen)),
        "dlp_new": st_new, "dlp_seen": (st_seen if len(seen) else None),
        "dconf_new": st_conf, "dp_new": st_dp,
        "ols_interaction": ols,
        "verdict": verdict_of(st_new) if len(new) else None,
    }
    (outdir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    (outdir / "analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n→ {outdir}")


def verdict_of(st):
    """Summarize the direction and statistical evidence for the primary metric."""
    if not st or st.get("n", 0) < 3:
        return "样本不足"
    if st["t_p"] < 0.05 and st["mean"] > 0:
        return ("Δlp 显著>0 → 双通道收敛：logprob 通道呈同一失明签名，构念升级为"
                "「模型内部状态不区分历史对错」")
    if st["t_p"] >= 0.05:
        return "Δlp ≈0 → 自报层特异：主张收窄为「报告层失真」（部署路由恰在该层，操作相关性不变）"
    return "Δlp <0 → 两通道分歧：confidence blindness 降格为自报层现象，置信节重写定位"


if __name__ == "__main__":
    main()
