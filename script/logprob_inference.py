# -*- coding: utf-8 -*-
"""Extract diagnosis-token logprobs using the standard paired prompt contract.

Metrics:
- top1_mean: length-normalized mean token logprob for the first diagnosis;
- p_top1: softmax-normalized probability across summed diagnosis-string logprobs;
- temperature 0 and seed 42.

The vLLM response supplies token logprobs and bytes. Incremental UTF-8 decoding
maps token boundaries to character offsets, including multibyte characters split
across tokens. Diagnosis strings are matched in top3 order with a moving cursor.
Runs resume by (case_key, arm), and parsing failures are retried once.
"""

import argparse
import asyncio
import codecs
import json
import math
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_render import build_prompts, case_key, iter_cases  # noqa: E402
from inference_vllm import extract_last_json, validate_parsed  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


# ==========================================
# Inference request with logprobs enabled and otherwise unchanged sampling.
# ==========================================
async def model_pre_lp(prompt, model_name, max_tokens, seed, client):
    """Send one request; the caller holds the concurrency semaphore."""
    t0 = time.time()
    resp = await client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        presence_penalty=0.0,
        seed=seed,
        logprobs=True,
        top_logprobs=0,
        extra_body={"top_k": 20,
                    "chat_template_kwargs": {"enable_thinking": False}},
    )
    choice = resp.choices[0]
    msg = choice.message
    content = msg.content or ""
    tok_entries = []
    if choice.logprobs and choice.logprobs.content:
        tok_entries = [
            {"token": t.token, "logprob": t.logprob, "bytes": t.bytes}
            for t in choice.logprobs.content
        ]
    usage = resp.usage
    return {
        "raw": content.strip(),
        "content_for_align": content,  # Preserve unstripped text for character offsets.
        "finish_reason": choice.finish_reason,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "latency_s": round(time.time() - t0, 2),
        "temperature": 0.0,
        "tok_entries": tok_entries,
    }


# ==========================================
# Map token boundaries to character spans with incremental UTF-8 decoding.
# Logprobs from partial-character tokens are carried into the next advancing token.
# ==========================================
def align_token_spans(content, tok_entries):
    """Align tokens to character spans and discard terminal tokens beyond content.

    vLLM may append a stop token to logprobs even when it is absent from content.
    """
    limit = len(content)
    dec = codecs.getincrementaldecoder("utf-8")()
    spans, carry, pos, dropped = [], [], 0, 0
    for t in tok_entries:
        b = t.get("bytes")
        raw = bytes(b) if b is not None else (t.get("token") or "").encode("utf-8")
        s = dec.decode(raw)
        if not s:
            carry.append(t["logprob"])
            continue
        if pos >= limit:  # Terminal tokens beyond the visible content.
            dropped += 1
            carry = []
            continue
        end = min(pos + len(s), limit)
        spans.append((pos, end, carry + [t["logprob"]]))
        carry = []
        pos = end
    tail = dec.decode(b"", True)
    if tail and pos < limit:  # Defensive handling for residual decoded bytes.
        spans.append((pos, limit, carry))
        pos = limit
    return spans, pos == limit, dropped


# ==========================================
# Locate diagnosis strings in top3 order and collect their mean and summed logprobs.
# Missing, escaped, or truncated strings are recorded in match_fail.
# ==========================================
def _escape_variants(name):
    """Return possible raw and JSON-escaped representations of a diagnosis string."""
    v = [name]
    v.append(name.replace("\\", "\\\\").replace('"', '\\"'))
    esc = "".join(ch if ord(ch) < 128 else f"\\u{ord(ch):04x}" for ch in name)
    if esc != name:
        v.append(esc)
    return v


def collect_diag_logprobs(raw_content, tok_entries, top3_names):
    spans, align_ok, dropped = align_token_spans(raw_content, tok_entries)
    out = {"alignment_ok": align_ok, "dropped_tail_tokens": dropped,
           "hyp_mean": [], "hyp_sum": [], "n_tokens": [], "match_fail": []}
    cursor = 0
    for i, name in enumerate(top3_names):
        found = None
        for cand in _escape_variants(name):
            idx = raw_content.find(cand, cursor)
            if idx >= 0:
                found = (idx, idx + len(cand))
                break
        if found is None:
            out["match_fail"].append(i)
            out["hyp_mean"].append(None)
            out["hyp_sum"].append(None)
            out["n_tokens"].append(0)
            continue
        cursor = found[1]
        lps = [lp for (a, b, lps_t) in spans if b > found[0] and a < found[1]
               for lp in lps_t]
        if not lps:
            out["match_fail"].append(i)
            out["hyp_mean"].append(None)
            out["hyp_sum"].append(None)
            out["n_tokens"].append(0)
            continue
        out["hyp_mean"].append(sum(lps) / len(lps))
        out["hyp_sum"].append(sum(lps))
        out["n_tokens"].append(len(lps))
    # Secondary metric: softmax probability of the first diagnosis string.
    sums = out["hyp_sum"][: len(top3_names)]
    if sums and all(s is not None for s in sums) and len(sums) >= 2:
        m = max(sums)
        exps = [math.exp(s - m) for s in sums]
        z = sum(exps)
        out["p_top1_softmax"] = exps[0] / z
    else:
        out["p_top1_softmax"] = None
    out["top1_mean"] = out["hyp_mean"][0] if out["hyp_mean"] else None
    out["top1_sum"] = out["hyp_sum"][0] if out["hyp_sum"] else None
    return out


# ==========================================
# Single-item processing with network retries and one parsing retry.
# ==========================================
async def process_single_item(meta, prompt, model_name, semaphore, args):
    async with semaphore:
        last_err = None
        for attempt in range(args.max_retries):
            try:
                out = await model_pre_lp(prompt, model_name, args.max_tokens,
                                         args.seed, client)
                parsed = extract_last_json(out["raw"])
                ok, cleaned = validate_parsed(parsed)
                names = [h["diagnosis"] for h in (cleaned or {}).get("top3", [])] \
                    if ok else []
                lp = collect_diag_logprobs(out["content_for_align"],
                                           out["tok_entries"], names)
                rec = {**meta, "raw": out["raw"], "finish_reason": out["finish_reason"],
                       "prompt_tokens": out["prompt_tokens"],
                       "completion_tokens": out["completion_tokens"],
                       "latency_s": out["latency_s"], "temperature": out["temperature"],
                       "parsed": cleaned, "parse_ok": ok,
                       "lp": lp, "retried": False, "ts": time.strftime("%F %T")}
                # Retry once if parsing succeeded but no diagnosis string aligned;
                # keep the final attempt to avoid losing the record.
                total_miss = ok and len(lp["match_fail"]) == len(names) and names
                if total_miss and attempt < args.max_retries - 1 \
                        and not meta.get("_lp_retried"):
                    meta = {**meta, "_lp_retried": True}
                    continue
                rec.pop("_lp_retried", None)
                return rec
            except Exception as e:
                last_err = e
                await asyncio.sleep(min(2 ** attempt, 30))
        print(f"[ERROR] {meta['case_key']}/{meta['arm']} 调用失败（已重试 "
              f"{args.max_retries} 次）: {last_err}")
        return None


async def process_retry_once(old_rec, prompt, model_name, semaphore, args):
    async with semaphore:
        try:
            out = await model_pre_lp(prompt, model_name, args.max_tokens,
                                     args.seed, client)
            parsed = extract_last_json(out["raw"])
            ok, cleaned = validate_parsed(parsed)
            names = [h["diagnosis"] for h in (cleaned or {}).get("top3", [])] \
                if ok else []
            lp = collect_diag_logprobs(out["content_for_align"],
                                       out["tok_entries"], names)
            return {**old_rec, "raw": out["raw"],
                    "finish_reason": out["finish_reason"],
                    "prompt_tokens": out["prompt_tokens"],
                    "completion_tokens": out["completion_tokens"],
                    "latency_s": out["latency_s"],
                    "parsed": cleaned, "parse_ok": ok,
                    "lp": lp, "retried": True, "ts": time.strftime("%F %T")}
        except Exception as e:
            print(f"[ERROR] 解析重试调用失败 {old_rec['case_key']}/{old_rec['arm']}: {e}")
            return {**old_rec, "retried": True}


def save_runs(results, out_path):
    results.sort(key=lambda r: (r["case_key"], r["arm"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ==========================================
# Main workflow with chunked saves and resumable deduplication.
# ==========================================
async def main():
    parser = argparse.ArgumentParser(description="Diagnosis-token logprob inference")
    parser.add_argument("--base-url", default="http://localhost:9999/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="")
    parser.add_argument("--input", default="examples/cases.example.jsonl")
    parser.add_argument("--arms", default="A,B")
    parser.add_argument("--stratum", default="", choices=["", "seen", "new"])
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N cases for a smoke run")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--out-name", required=True)
    args = parser.parse_args()
    args.arms = args.arms.split(",")

    cases = list(iter_cases(ROOT / args.input))
    if args.stratum:
        cases = [c for c in cases if c["stratum"] == args.stratum]
    if args.limit:
        cases = cases[: args.limit]

    global client
    client = AsyncOpenAI(api_key=args.api_key, base_url=args.base_url, timeout=600.0)
    model_name = args.model or (await client.models.list()).data[0].id
    print(f"✅ 成功连接 vLLM，当前使用的模型: {model_name}")

    out_path = ROOT / "results" / args.out_name / "runs.jsonl"
    results = []
    if out_path.exists() and not args.overwrite:
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
        print(f"已加载现有进度 {len(results)} 条。")
    done = {(r["case_key"], r["arm"]) for r in results}

    semaphore = asyncio.Semaphore(args.concurrency)
    tasks, total = [], len(cases) * len(args.arms)
    for case_ in cases:
        prompts = build_prompts(case_)
        for arm in args.arms:
            if (case_key(case_), arm) in done:
                continue
            meta = {"case_key": case_key(case_), "patient_id": case_["patient_id"],
                    "visit_idx": case_["visit_idx"], "stratum": case_["stratum"],
                    "trivial_match": case_["trivial_match"], "arm": arm,
                    "model": model_name, "seed": args.seed}
            tasks.append(process_single_item(meta, prompts[arm], model_name,
                                             semaphore, args))
    pending = len(tasks)
    print(f"\n🚀 待处理: {pending} / {total} 条")

    if pending:
        pbar = tqdm_asyncio(total=pending, desc="logprob", unit="条")
        for chunk_start in range(0, pending, args.chunk_size):
            chunk = tasks[chunk_start: chunk_start + args.chunk_size]
            for rec in await asyncio.gather(*chunk):
                if rec is not None:
                    results.append(rec)
            pbar.update(len(chunk))
            save_runs(results, out_path)
        pbar.close()

    # Retry records whose outputs could not be parsed.
    fails = [r for r in results if not r["parse_ok"] and not r["retried"]]
    if fails:
        print(f"解析失败 {len(fails)} 条，重试一次……")
        key2prompt = {(case_key(c), a): build_prompts(c)[a]
                      for c in cases for a in args.arms}
        fixed = await asyncio.gather(*[
            process_retry_once(r, key2prompt[(r["case_key"], r["arm"])],
                               model_name, semaphore, args) for r in fails])
        by_key = {(r["case_key"], r["arm"]): r for r in fixed}
        results = [by_key.get((r["case_key"], r["arm"]), r) for r in results]
        save_runs(results, out_path)

    n = len(results)
    n_fail = sum(1 for r in results if not r["parse_ok"])
    n_align = sum(1 for r in results if not (r.get("lp") or {}).get("alignment_ok", True))
    n_matchfail = sum(1 for r in results if (r.get("lp") or {}).get("match_fail"))
    print(f"\n完成，共 {n} 条 → {out_path}")
    if n:
        print(f"解析失败 {n_fail}/{n}；token 对齐失败 {n_align}；"
              f"诊断串匹配失败 {n_matchfail} 条记录（任一 >2% 需排查）")


if __name__ == "__main__":
    asyncio.run(main())
