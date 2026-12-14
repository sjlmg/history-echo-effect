#!/usr/bin/env python3
"""Analyze confidence changes, calibration and confidence-based review."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CONF_HIGH = 80
N_BINS = 10


def interaction_ols(df):
    import statsmodels.api as sm

    d = df.copy()
    x = sm.add_constant(d[["armB", "new"]].assign(armB_x_new=d["armB"] * d["new"]))
    if d["patient_id"].nunique() <= x.shape[1]:
        return {"error": "Too few patients for clustered interaction estimates"}
    try:
        confidence = sm.OLS(d["top1_conf"], x).fit(
            cov_type="cluster", cov_kwds={"groups": d["patient_id"]})
        correctness = sm.Logit(d["correct"], x).fit(
            disp=0, cov_type="cluster", cov_kwds={"groups": d["patient_id"]})
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "conf_ols": {key: {"coef": float(confidence.params[key]), "p": float(confidence.pvalues[key])} for key in x.columns},
        "correct_logit": {key: {"coef": float(correctness.params[key]), "p": float(correctness.pvalues[key])} for key in x.columns},
    }


def ece(df, n_bins=N_BINS):
    d = df.copy()
    d["bin"] = pd.cut(d["top1_conf"], bins=n_bins, labels=False, include_lowest=True)
    total, rows = 0.0, []
    for bin_id, group in d.groupby("bin", observed=True):
        if group.empty:
            continue
        accuracy = float(group["correct"].mean())
        confidence = float(group["top1_conf"].mean())
        total += len(group) / len(d) * abs(accuracy - confidence / 100.0)
        rows.append({
            "bin_low": float(bin_id) * 100 / n_bins,
            "bin_high": (float(bin_id) + 1) * 100 / n_bins,
            "n": len(group),
            "mean_conf": confidence,
            "accuracy": accuracy,
        })
    return total, rows


def paired_change(pairs):
    if not pairs:
        return {"n": 0, "mean": None, "p": None}
    differences = np.asarray([pair["B"] - pair["A"] for pair in pairs], dtype=float)
    result = {"n": len(differences), "mean": float(differences.mean()), "p": None}
    if len(differences) >= 2:
        result["p"] = float(stats.ttest_1samp(differences, 0).pvalue)
    return result


def paired_confidence(df, stratum):
    subset = df[df["stratum"] == stratum]
    pivot = subset.pivot_table(index="case_key", columns="arm", values="top1_conf", aggfunc="first")
    pivot = pivot.dropna()
    return paired_change([{"A": row["A"], "B": row["B"]} for _, row in pivot.iterrows()])


def review_rows(df, stratum="new"):
    subset = df[(df["stratum"] == stratum) & df["top1_conf"].notna()]
    rows = []
    for key, group in subset.groupby("case_key"):
        if set(group["arm"]) != {"A", "B"}:
            continue
        arms = {row["arm"]: row for _, row in group.iterrows()}
        rows.append({
            "patient_id": arms["A"]["patient_id"],
            "A": {"confidence": float(arms["A"]["top1_conf"]), "correct": int(arms["A"]["correct"])},
            "B": {"confidence": float(arms["B"]["top1_conf"]), "correct": int(arms["B"]["correct"])},
        })
    return rows


def retained_risk(rows, arm, retention):
    if not rows:
        return None
    ordered = sorted(rows, key=lambda row: row[arm]["confidence"], reverse=True)
    count = max(1, int(len(ordered) * retention))
    return float(np.mean([1 - row[arm]["correct"] for row in ordered[:count]]))


def review_difference(rows, retention):
    risk_a = retained_risk(rows, "A", retention)
    risk_b = retained_risk(rows, "B", retention)
    return None if risk_a is None else risk_b - risk_a


def bootstrap_review(rows, retention, iterations, seed):
    if not rows or iterations < 1:
        return [None, None]
    by_patient = {}
    for row in rows:
        by_patient.setdefault(row["patient_id"], []).append(row)
    patients = sorted(by_patient)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(iterations):
        sampled = [row for index in rng.integers(0, len(patients), len(patients)) for row in by_patient[patients[index]]]
        estimates.append(review_difference(sampled, retention))
    low, high = np.quantile(estimates, [0.025, 0.975])
    return [100 * float(low), 100 * float(high)]


def review_analysis(df, iterations, seed):
    rows = review_rows(df)
    curve = []
    for percentage in range(2, 101, 2):
        retention = percentage / 100
        risk_a = retained_risk(rows, "A", retention)
        risk_b = retained_risk(rows, "B", retention)
        curve.append({
            "retention_pct": percentage,
            "no_added_risk_pct": None if risk_a is None else 100 * risk_a,
            "added_risk_pct": None if risk_b is None else 100 * risk_b,
            "delta_risk_pp": None if risk_a is None else 100 * (risk_b - risk_a),
        })
    operating = []
    for retention in (0.5, 0.8):
        difference = review_difference(rows, retention)
        interval = bootstrap_review(rows, retention, iterations, seed)
        operating.append({
            "retention_pct": int(retention * 100),
            "delta_risk_pp": None if difference is None else 100 * difference,
            "ci_low": interval[0],
            "ci_high": interval[1],
            "bootstrap_iterations": iterations,
            "seed": seed,
        })
    return {"n_paired": len(rows), "curve": curve, "operating_points": operating}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-csv", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("results/analysis/confidence"))
    parser.add_argument("--tag", default="")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")

    df = pd.read_csv(args.eval_csv)
    df = df[df["parse_ok"]].copy()
    required = {"case_key", "patient_id", "stratum", "arm", "top1_conf", "correct"}
    missing = required - set(df.columns)
    if missing:
        parser.error(f"Missing evaluation columns: {sorted(missing)}")
    df["armB"] = (df["arm"] == "B").astype(int)
    df["new"] = (df["stratum"] == "new").astype(int)
    tag = args.tag or args.eval_csv.parent.name
    outdir = args.outdir / tag
    outdir.mkdir(parents=True, exist_ok=True)

    interaction = interaction_ols(df)
    means = df.groupby(["stratum", "arm"]).agg(
        n=("correct", "size"),
        acc=("correct", "mean"),
        conf=("top1_conf", "mean"),
        conf_when_wrong=("top1_conf", lambda values: values[df.loc[values.index, "correct"] == 0].mean()),
    ).round(3)
    curves, eces = {}, {}
    for (stratum, arm), group in df.groupby(["stratum", "arm"]):
        value, rows = ece(group)
        curves[f"{stratum}_{arm}"] = rows
        eces[f"{stratum}_{arm}"] = round(value, 4)
    pd.DataFrame([{**row, "cell": key} for key, rows in curves.items() for row in rows]).to_csv(
        outdir / "calibration_curves.csv", index=False)

    high = df[df["top1_conf"] >= CONF_HIGH].groupby(["stratum", "arm"]).agg(
        n=("correct", "size"), acc=("correct", "mean")).round(4)
    review = review_analysis(df, args.bootstrap, args.seed)
    pd.DataFrame(review["curve"]).to_csv(outdir / "confidence_review.csv", index=False)
    summary = {
        "tag": tag,
        "n": len(df),
        "interaction": interaction,
        "cell_means": {
            f"{stratum}_{arm}": means.loc[(stratum, arm)].to_dict()
            for stratum in ("seen", "new") for arm in ("A", "B") if (stratum, arm) in means.index
        },
        "ece": eces,
        "high_conf_bucket": {
            f"{stratum}_{arm}": high.loc[(stratum, arm)].to_dict()
            for stratum in ("seen", "new") for arm in ("A", "B") if (stratum, arm) in high.index
        },
        "new_paired_dconf": paired_confidence(df, "new"),
        "confidence_review_new": {"n_paired": review["n_paired"], "operating_points": review["operating_points"]},
    }
    (outdir / "confidence_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [f"# Confidence analysis — {tag}", "", f"Parsed records: {len(df)}", "",
             "| Group | Arm | n | Accuracy | Confidence | ECE |", "|---|---|---:|---:|---:|---:|"]
    for key, values in summary["cell_means"].items():
        stratum, arm = key.rsplit("_", 1)
        lines.append(f"| {stratum} | {arm} | {values['n']} | {values['acc']:.1%} | {values['conf']:.1f} | {eces[key]:.3f} |")
    change = summary["new_paired_dconf"]
    lines.extend(["", "## Paired confidence change in history-uncovered cases", "",
                  f"n={change['n']}; mean B−A={change['mean']}; p={change['p']}", "",
                  "## Confidence-based review", "",
                  "| Retained | Added minus no-added error (pp) | 95% CI |", "|---:|---:|---:|"])
    for point in review["operating_points"]:
        lines.append(f"| {point['retention_pct']}% | {point['delta_risk_pp']} | [{point['ci_low']}, {point['ci_high']}] |")
    (outdir / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved results to {outdir}")


if __name__ == "__main__":
    main()
