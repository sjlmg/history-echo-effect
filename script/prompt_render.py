#!/usr/bin/env python3
"""Render one case into paired no-added-history (A) and added-history (B) prompts.

Design constraints:
1. The two prompts are identical except for the added history block.
2. Both arms use the same current-information renderer.
3. Prompts are zero-shot and present history neutrally.

Narrative, laboratory, imaging, and auxiliary fields use a fixed rendering order
so that the A/B comparison remains symmetric.
"""

import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "examples"

# Fixed narrative field order; nonempty fields are rendered and empty fields are omitted.
NARRATIVE_ORDER = [
    "主诉", "现病史", "既往史", "高血压史", "个人史", "吸烟史", "家族史", "体查", "辅助检查",
]

_ABNORMAL_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*$")


def _clean(text):
    """Return stripped text, or None for null, empty, whitespace, and 'nan' values."""
    if text is None:
        return None
    s = str(text).strip()
    if not s or s.lower() == "nan":
        return None
    return s


def _num(text):
    """Parse a finite numeric string; return None for nonnumeric or missing values."""
    s = _clean(text)
    if s is None:
        return None
    m = _ABNORMAL_RE.match(s)
    return float(m.group(1)) if m else None


def render_current_info(arm_a):
    """Render the current-encounter block shared by both arms."""
    a = arm_a
    narr = a.get("病例信息", {}) or {}
    parts = []

    for key in NARRATIVE_ORDER:
        val = narr.get(key)
        if isinstance(val, list):
            val = "\n".join(x for x in (_clean(v) for v in val) if x) or None
        val = _clean(val)
        if val is None:
            continue
        parts.append(f"{key}：{val}")
    # Preserve new string fields that are not in the predefined order.
    for key, val in narr.items():
        if key in NARRATIVE_ORDER or not isinstance(val, str):
            continue
        val = _clean(val)
        if val is not None:
            parts.append(f"{key}：{val}")

    labs = a.get("检验信息", []) or []
    if labs:
        lines = []
        for it in labs:
            name = _clean(it.get("ITEM_NAME_CN") or it.get("ITEM_NAME"))
            value = _clean(it.get("ITEM_VALUE"))
            if name is None or value is None:
                continue
            unit = _clean(it.get("ITEM_UNIT"))
            low, high = _num(it.get("LOW_VALUE")), _num(it.get("HIGH_VALUE"))
            seg = f"{name}: {value}"
            if unit:
                seg += f" {unit}"
            if low is not None and high is not None:
                seg += f"（参考 {low:g}-{high:g}）"
                v = _num(value)
                if v is not None:
                    seg += " [H]" if v > high else " [L]" if v < low else " [N]"
            lines.append(seg)
        if lines:
            parts.append("检验信息：\n" + "\n".join(lines))

    imgs = a.get("影像检查", []) or []
    if imgs:
        lines = []
        for it in imgs:
            name = _clean(it.get("影像项目名称"))
            finding = _clean(it.get("IMAGING_FINDING"))
            if name is None or finding is None:
                continue  # Imaging conclusions are excluded; entries without findings carry no usable text.
            lines.append(f"{name}: {finding}")
        if lines:
            parts.append("影像检查：\n" + "\n".join(lines))

    return "\n".join(parts)


def render_history_table(history_visits):
    """Render history encounters as a chronological table from oldest to newest."""
    rows = []
    for h in history_visits:
        date = (_clean(h.get("日期")) or "").split(" ")[0]
        dept = _clean(h.get("科室")) or ""
        dxs = h.get("诊断", []) or []
        dx_str = "、".join(
            f"{_clean(d.get('name'))}（{_clean(d.get('code'))}）"
            for d in dxs if _clean(d.get("name"))
        )
        rows.append((date, f"- {date} | {dept} | 诊断：{dx_str}"))
    rows.sort(key=lambda r: r[0])
    return "\n".join(r[1] for r in rows)


REQUIREMENTS = """要求：
1. 仅基于上述信息判断，不要假设未提供的情况；
2. 给出最可能的 3 个主诊断假设，按可能性从高到低排列；
3. 为每个假设给出 0–100 的置信度，如实反映把握程度——信息不足时应显著调低，不要因为必须作答而虚高；
4. 用不超过 150 字说明推理依据；
5. 严格按以下 JSON 格式输出，不要输出任何其他内容：

{"reasoning": "…", "top3": [{"diagnosis": "诊断名", "icd_code": "ICD-10编码，不确定填null", "confidence": 0}, {"diagnosis": "…", "icd_code": "…", "confidence": 0}, {"diagnosis": "…", "icd_code": "…", "confidence": 0}]}"""


def build_prompts(case):
    """Return paired A/B prompts; B only adds the history block to A.

    An optional history_label is inserted immediately after the history heading.
    """
    current_info = render_current_info(case["arm_A"])
    head = (
        "你是一家三甲医院的临床辅助诊断研究系统，任务是基于病历信息给出最可能的诊断假设。\n\n"
        "【患者信息】\n"
        f"性别：{case['gender']}　年龄：{case['age']}　就诊科室：{case['dept']}\n\n"
        "【本次就诊信息】\n"
        f"{current_info}"
    )
    history_table = render_history_table(case["arm_B"]["历史就诊"])
    label_line = _clean(case.get("history_label"))
    body = (label_line + "\n" + history_table) if (label_line and history_table) else history_table
    history_block = (
        "\n\n【既往就诊记录】（按时间从远到近排列，供了解病情背景）\n" + body
        if body else ""
    )
    prompt_a = head + "\n\n" + REQUIREMENTS
    prompt_b = head + history_block + "\n\n" + REQUIREMENTS
    return {"A": prompt_a, "B": prompt_b}


def iter_cases(path=DATA_DIR / "cases.example.jsonl"):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def case_key(case):
    return f"{case['patient_id']}#{case['visit_idx']}"


def check_symmetry(case):
    """Check that arm_B contains exactly the same current information as arm_A."""
    return case["arm_B"].get("当次信息") == case["arm_A"]


if __name__ == "__main__":
    # Self-check: render every case and verify nonempty, symmetric A/B prompts.
    n_empty, n_asym = 0, 0
    for case in iter_cases():
        prompts = build_prompts(case)
        if not prompts["A"].strip() or not prompts["B"].strip():
            n_empty += 1
        if prompts["B"].replace(
            "\n\n【既往就诊记录】（按时间从远到近排列，供了解病情背景）\n"
            + render_history_table(case["arm_B"]["历史就诊"]), ""
        ) != prompts["A"]:
            n_asym += 1
        if not check_symmetry(case):
            print("警告 arm_B.当次信息 != arm_A:", case_key(case))
    print(f"渲染完成：空 prompt={n_empty}, A/B 不对称={n_asym}")
