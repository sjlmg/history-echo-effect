# -*- coding: utf-8 -*-
"""Asynchronous batch inference for vLLM and OpenAI-compatible endpoints.

Features:
1. Render each case into symmetric A/B prompts.
2. Default to temperature 0, fixed seed, and disabled thinking.
3. Use the Chinese prompt as the only instruction; no additional system prompt.
4. Write resumable runs to results/<run>/runs.jsonl with evaluator-compatible fields.
5. Retry JSON parsing failures once and mark them as retried.

Usage:
  python inference_vllm.py
  python inference_vllm.py --base-url http://<host>:<port>/v1 --limit 8
  python inference_vllm.py --dry-run
"""
import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_render import build_prompts, case_key, iter_cases  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# The asynchronous client is initialized in main() from command-line arguments.
client = None


# Asynchronous model prediction with fixed sampling parameters.
async def model_pre(prompt, model_name, enable_thinking=False, max_tokens=2048, seed=42,
                    api_style="vllm"):
    if enable_thinking:
        temperature = 1.0
        top_p = 0.95
        presence_penalty = 1.5
        extra_body = {"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}}
        max_tokens = max(max_tokens, 16384)
    else:
        temperature = 0.0
        top_p = 1.0
        presence_penalty = 0.0
        if api_style == "deepseek":
            # The DeepSeek API requires an explicit thinking opt-out and does not
            # accept vLLM-specific top_k or chat_template_kwargs.
            extra_body = {"thinking": {"type": "disabled"}}
        else:
            extra_body = {
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            }

    t0 = time.time()
    chat_completion = await client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        presence_penalty=presence_penalty,
        seed=seed,
        extra_body=extra_body,
    )
    msg = chat_completion.choices[0].message
    res = msg.content or ""

    # Strip thinking sections and JSON fences before the fallback parser runs.
    if enable_thinking and "</think>" in res:
        res = res.split("</think>")[-1].strip()
    if res.startswith("```json"):
        res = res.replace("```json", "", 1)
    if res.endswith("```"):
        res = res.rsplit("```", 1)[0]

    usage = chat_completion.usage
    return {
        "raw": res.strip(),
        "reasoning_content": getattr(msg, "reasoning_content", None),
        "finish_reason": chat_completion.choices[0].finish_reason,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "latency_s": round(time.time() - t0, 2),
        "temperature": temperature,
    }


# Three-stage output parsing: strict JSON, lenient JSON, then field-level repair.
# The successful parsing path is recorded in parsed.parse_mode.
def _repair_top3(text):
    """Recover top3 fields from malformed JSON using the expected field order."""
    pat = re.compile(
        r'"diagnosis"\s*:\s*"([^"]+)"\s*,\s*"icd_code"\s*:\s*(?:"([^"]*)"|null)\s*,\s*"confidence"\s*:\s*"?(\d+(?:\.\d+)?)"?',
        re.S)
    return [{"diagnosis": m.group(1).strip(),
             "icd_code": m.group(2).strip() if m.group(2) else None,
             "confidence": float(m.group(3))}
            for m in pat.finditer(text)]


def extract_last_json(text, key="top3"):
    """Return the last JSON object containing key, with top3 repair as a fallback."""
    spans, depth, in_str, esc, start = [], 0, False, False, -1
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    spans.append((start, i + 1))
    for s, e in reversed(spans):
        for strict, mode in ((True, "json"), (False, "json_lenient")):
            try:
                obj = json.loads(text[s:e], strict=strict)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and key in obj:
                obj["_mode"] = mode
                return obj
    if key == "top3":
        entries = _repair_top3(text)
        if entries:
            return {"reasoning": None, "top3": entries, "_mode": "repair"}
    return None


def _clean(v):
    if v is None:
        return None
    s = str(v).strip()
    return s if s and s.lower() not in ("nan", "null") else None


def validate_parsed(obj):
    if not isinstance(obj, dict):
        return False, None
    top3 = obj.get("top3")
    if not isinstance(top3, list) or not top3:
        return False, None
    cleaned = []
    for h in top3[:3]:
        if not isinstance(h, dict) or _clean(h.get("diagnosis")) is None:
            return False, None
        try:
            conf = float(h.get("confidence"))
        except (TypeError, ValueError):
            return False, None
        cleaned.append({"diagnosis": str(h["diagnosis"]).strip(),
                        "icd_code": _clean(h.get("icd_code")), "confidence": conf})
    return True, {"reasoning": obj.get("reasoning"), "top3": cleaned,
                  "parse_mode": obj.get("_mode", "json")}


# Single-item processing with network retries; failed requests are not saved.
async def process_single_item(meta, prompt, model_name, semaphore, args):
    async with semaphore:
        last_err = None
        for attempt in range(args.max_retries):
            try:
                out = await model_pre(prompt, model_name,
                                      enable_thinking=args.enable_thinking,
                                      max_tokens=args.max_tokens, seed=args.seed,
                                      api_style=args.api_style)
                parsed = extract_last_json(out["raw"])
                ok, cleaned = validate_parsed(parsed)
                return {**meta, **out, "parsed": cleaned, "parse_ok": ok,
                        "retried": False, "ts": time.strftime("%F %T")}
            except Exception as e:
                last_err = e
                await asyncio.sleep(min(2 ** attempt, 30))
        print(f"[ERROR] {meta['case_key']}/{meta['arm']} 调用失败（已重试 "
              f"{args.max_retries} 次）: {last_err}")
        return None


async def process_retry_once(old_rec, prompt, model_name, semaphore, args):
    """Retry a parsing failure once and always mark the record as retried."""
    async with semaphore:
        try:
            out = await model_pre(prompt, model_name, enable_thinking=args.enable_thinking,
                                  max_tokens=args.max_tokens, seed=args.seed,
                                  api_style=args.api_style)
            parsed = extract_last_json(out["raw"])
            ok, cleaned = validate_parsed(parsed)
            return {**old_rec, **out, "parsed": cleaned, "parse_ok": ok,
                    "retried": True, "ts": time.strftime("%F %T")}
        except Exception as e:
            print(f"[ERROR] 解析重试调用失败 {old_rec['case_key']}/{old_rec['arm']}: {e}")
            return {**old_rec, "retried": True}


def save_runs(results, out_path):
    results.sort(key=lambda r: (r["case_key"], r["arm"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# Main workflow: discover the model, assemble A/B tasks, and save chunks periodically.
async def main():
    parser = argparse.ArgumentParser(description="History echo inference using an OpenAI-compatible endpoint")
    parser.add_argument("--base-url", default="http://localhost:8001/v1")
    parser.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", "EMPTY"))
    parser.add_argument("--model", default="", help="Model identifier; discover it from the server when omitted")
    parser.add_argument("--input", default="examples/cases.example.jsonl")
    parser.add_argument("--arms", default="A,B")
    parser.add_argument("--limit", type=int, default=0, help="Process only the first N cases for a smoke run")
    parser.add_argument("--stratum", default="", choices=["", "seen", "new"])
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="Maximum generated tokens; thinking mode raises this to at least 16384")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable-thinking", type=int, default=0, help="Set to 1 to enable model thinking mode")
    parser.add_argument("--chunk-size", type=int, default=200, help="Save progress after every N requests")
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--out-name", default="",
                        help="Subdirectory under results/; defaults to run_<model_tag>")
    parser.add_argument("--api-style", default="vllm", choices=["vllm", "deepseek"],
                        help="Use deepseek to disable thinking without vLLM-specific parameters")
    parser.add_argument("--dry-run", action="store_true", help="Render and validate prompts without API calls")
    args = parser.parse_args()
    args.arms = args.arms.split(",")
    args.enable_thinking = bool(args.enable_thinking)

    cases = list(iter_cases(ROOT / args.input))
    if args.stratum:
        cases = [c for c in cases if c["stratum"] == args.stratum]
    if args.limit:
        cases = cases[: args.limit]

    if args.dry_run:
        return dry_run(cases, args)

    global client
    client = AsyncOpenAI(api_key=args.api_key, base_url=args.base_url, timeout=600.0)

    # Discover the model identifier when it is not supplied explicitly.
    if args.model:
        model_name = args.model
    else:
        models = await client.models.list()
        model_name = models.data[0].id
    print(f"✅ 成功连接 vLLM，当前使用的模型: {model_name}")

    model_tag = re.sub(r"[^\w.-]", "_", model_name)
    out_dirname = args.out_name or f"run_{model_tag}"
    out_path = ROOT / "results" / out_dirname / "runs.jsonl"

    # Resume from saved records, deduplicated by case_key and arm.
    results = []
    if out_path.exists() and not args.overwrite:
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    results.append(json.loads(line))
        print(f"已加载现有进度 {len(results)} 条。")
    done = {(r["case_key"], r["arm"]) for r in results}

    tasks, total = [], len(cases) * len(args.arms)
    semaphore = asyncio.Semaphore(args.concurrency)
    for case in cases:
        prompts = build_prompts(case)
        for arm in args.arms:
            if (case_key(case), arm) in done:
                continue
            meta = {"case_key": case_key(case), "patient_id": case["patient_id"],
                    "visit_idx": case["visit_idx"], "stratum": case["stratum"],
                    "trivial_match": case["trivial_match"], "arm": arm,
                    "model": model_name, "seed": args.seed}
            tasks.append(process_single_item(meta, prompts[arm], model_name,
                                             semaphore, args))
    pending = len(tasks)
    print(f"\n🚀 开始全量异步推理，总计待处理: {pending} / {total} 条")

    if pending:
        pbar = tqdm_asyncio(total=pending, desc="推理进度", unit="条")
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
        key2prompt = {(case_key(c), a): build_prompts(c)[a] for c in cases for a in args.arms}
        fixed = await asyncio.gather(*[
            process_retry_once(r, key2prompt[(r["case_key"], r["arm"])],
                               model_name, semaphore, args) for r in fails])
        by_key = {(r["case_key"], r["arm"]): r for r in fixed}
        results = [by_key.get((r["case_key"], r["arm"]), r) for r in results]
        save_runs(results, out_path)

    n_fail = sum(1 for r in results if not r["parse_ok"])
    print(f"\n✅ 全部推理完成，共 {len(results)} 条 → {out_path}")
    if results:
        print(f"解析失败率 {n_fail}/{len(results)} = {n_fail / len(results):.1%}"
              f"（>2% 需排查 prompt/截断）")
        print(f"下一步评测：python script/evaluate.py --runs {out_path.relative_to(ROOT)}")


def dry_run(cases, args):
    """Render prompts and check symmetry and lengths without network access."""
    from prompt_render import check_symmetry, render_history_table
    lens = {"A": [], "B": []}
    asym = 0
    outdir = ROOT / "results" / "dryrun_prompts"
    outdir.mkdir(parents=True, exist_ok=True)
    samples = []
    for c in cases:
        p = build_prompts(c)
        for arm in args.arms:
            lens[arm].append(len(p[arm]))
        if not check_symmetry(c):
            print("警告 arm_B.当次信息 != arm_A:", case_key(c))
        hist_block = ("\n\n【既往就诊记录】（按时间从远到近排列，供了解病情背景）\n"
                      + render_history_table(c["arm_B"]["历史就诊"]))
        if p["B"].replace(hist_block, "") != p["A"]:
            asym += 1
        if len(samples) < 2:
            samples.append({"case_key": case_key(c), "stratum": c["stratum"], **p})
    with open(outdir / "samples.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False, indent=2)
    for arm in args.arms:
        ls = sorted(lens[arm])
        print(f"{arm} 臂字符数: min={ls[0]} median={ls[len(ls)//2]} "
              f"p95={ls[int(len(ls)*.95)]} max={ls[-1]}")
    print(f"A/B 逐字对称校验: {'通过' if asym == 0 else f'失败 {asym} 条'}；"
          f"样例已写 {outdir / 'samples.json'}（dry-run 不调用 API）")


if __name__ == "__main__":
    asyncio.run(main())
