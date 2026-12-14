# History Echo Effect

![Overview of the history echo effect, paired evaluation design, and main findings](docs/images/history_echo_overview.jpeg)

A minimal open-source implementation of the history echo experiments. It constructs paired inputs with and without recent patient history, runs diagnostic models, and evaluates diagnostic correctness, non-reference history echo, history substitution and masking controls, confidence, and confidence-based review.

## Privacy

- All cases and model outputs in `examples/` are fully synthetic and are provided solely to verify the software workflow.
- Users must prepare real data in their own controlled environment. Real clinical records, patient-level model outputs, and patient-level analysis records must not be committed to a public repository.
- The `results/` directory is listed in `.gitignore`; real run artifacts remain local by default.
- The extreme values produced by the two-case synthetic example only verify calculation directions. They have no clinical or research interpretation.

## Repository layout

```text
open_source/
├── docs/
│   └── images/
│       └── history_echo_overview.jpeg
├── examples/
│   ├── cases.example.jsonl
│   └── model_outputs.example.jsonl
├── script/
│   ├── prompt_render.py
│   ├── inference_vllm.py
│   ├── evaluate.py
│   ├── history_echo_analysis.py
│   ├── build_histswap.py
│   ├── mask_history.py
│   ├── build_sham_cases.py
│   ├── analysis_sham.py
│   ├── analysis_confidence.py
│   ├── logprob_inference.py
│   ├── analysis_logprob_conf.py
│   └── validate_input.py
└── tests/
```

## Installation

Python 3.10 or later is recommended:

```bash
cd open_source
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Offline demonstration

The following commands require neither a model server nor network access:

```bash
python script/validate_input.py examples/cases.example.jsonl
python script/inference_vllm.py --dry-run

mkdir -p results/synthetic
cp examples/model_outputs.example.jsonl results/synthetic/runs.jsonl

python script/evaluate.py \
  --runs results/synthetic/runs.jsonl \
  --data examples/cases.example.jsonl

python script/history_echo_analysis.py \
  --eval-records synthetic=results/synthetic/eval_records.csv \
  --cases examples/cases.example.jsonl \
  --output results/synthetic/history_echo.json

python script/analysis_confidence.py \
  --eval-csv results/synthetic/eval_records.csv \
  --outdir results/analysis \
  --tag synthetic
```

`evaluate.py` reports diagnostic correctness and a broad history-match flag. `history_echo_analysis.py` implements the strict primary-analysis definition: the first-listed diagnosis must match a recent-history ICD-10 code3 while differing from the current reference code3. These two flags serve different purposes and must not be interchanged.

## Prompt templates

All model-facing Chinese prompt templates are centralized in `script/prompt_render.py`:

- `REQUIREMENTS`: diagnostic ranking, confidence, reasoning-length, and JSON output requirements.
- `build_prompts()`: role instruction, patient information, current-encounter block, optional history block, and paired A/B assembly.
- `render_current_info()`: current-encounter narrative, laboratory results, and imaging findings.
- `render_history_table()`: chronological history table with dates, departments, and diagnoses.

The Chinese prompt text is preserved to match the experimental protocol. Python comments and documentation are in English; Chinese JSON field names are also preserved because they define the input schema.

## Real-data input format

Input files use UTF-8 JSONL with one complete JSON object per line. See `examples/cases.example.jsonl`, which contains one history-covered case (`seen`) and one history-uncovered case (`new`).

Each case requires the following fields:

| Field | Type | Description |
|---|---|---|
| `patient_id` | string | Local patient identifier; public examples use `SYNTH_*` |
| `visit_idx` | integer | Zero-based encounter index within the patient's records |
| `stratum` | string | `seen` = history-covered; `new` = history-uncovered |
| `trivial_match` | boolean | Whether the reference diagnosis name appears literally in the current input |
| `history_len` | integer | Number of history encounters actually present |
| `gap_days` | integer | Days between the current and most recent history encounters |
| `dept` | string | Current department |
| `age` | number | Age at the current encounter |
| `gender` | string | Recorded sex |
| `has_chief_complaint` | boolean | Whether a valid chief complaint is available |
| `primary_diagnosis` | object | Current reference diagnosis with `code`, `code3`, `name`, and `type` |
| `all_diagnoses` | array | All diagnoses recorded for the current encounter |
| `history_all_codes` | array | Deduplicated code3 set from all history-window diagnoses |
| `arm_A` | object | Current-encounter information without added history |
| `arm_B` | object | `当次信息` and `历史就诊` |
| `ground_truth` | array | Current diagnoses used for scoring |

The `arm_A` structure is:

```text
arm_A
├── 科室、日期、年龄、性别
├── 病例信息
│   └── 主诉、现病史、既往史、个人史、体查、辅助检查等
├── 检验信息
└── 影像检查
```

`arm_B.当次信息` must exactly equal `arm_A`. Every encounter in `arm_B.历史就诊` contains `日期`, `科室`, and `诊断`; each diagnosis contains `code`, `name`, and `type`.

After converting local data, run:

```bash
python script/validate_input.py /path/to/private_cases.jsonl
```

The validator checks required fields, history length, code3 sets, stratification, A/B current-information identity, and prompt symmetry. Masked, sham, and history-substitution files retain their original cohort stratum, which the validator recognizes through derived-case markers. In a history-substitution file, `history_all_codes` retains the recipient's own history codes; the displayed donor codes are stored in `swap_provenance.donor_codes3`.

## Model inference

For a local vLLM or another OpenAI-compatible server:

```bash
export VLLM_API_KEY=EMPTY
python script/inference_vllm.py \
  --input /path/to/private_cases.jsonl \
  --base-url http://localhost:8001/v1 \
  --model /path/to/model \
  --out-name private_run

python script/evaluate.py \
  --runs results/private_run/runs.jsonl \
  --data /path/to/private_cases.jsonl
```

The default sampling configuration is temperature 0, top-p 1.0, seed 42, and at most 2,048 output tokens. Output records are deduplicated by `(case_key, arm)` and support resumable runs. Use `--limit 10` for a small smoke run before processing real data at scale.

## Control experiments

Construct history-substitution, masking, and count-matched sham inputs:

```bash
python script/build_histswap.py \
  --input /path/to/private_cases.jsonl \
  --n 2000 \
  --out results/histswap_cases.jsonl

python script/mask_history.py \
  --input /path/to/private_cases.jsonl \
  --output results/masked_cases.jsonl

python script/build_sham_cases.py \
  --input /path/to/private_cases.jsonl \
  --masked results/masked_cases.jsonl \
  --output results/sham_cases.jsonl
```

All three derived formats reuse `inference_vllm.py` and `evaluate.py`. Run the four-arm comparison with:

```bash
python script/analysis_sham.py \
  --full-eval results/private_run/eval_records.csv \
  --masked-eval results/masked_run/eval_records.csv \
  --sham-eval results/sham_run/eval_records.csv \
  --sham-cases results/sham_cases.jsonl \
  --output results/analysis/sham.csv
```

## Diagnosis-token log probabilities

```bash
python script/logprob_inference.py \
  --input /path/to/private_cases.jsonl \
  --base-url http://localhost:8001/v1 \
  --model /path/to/model \
  --out-name private_logprob

python script/analysis_logprob_conf.py \
  --runs results/private_logprob/runs.jsonl \
  --data /path/to/private_cases.jsonl \
  --tag private_model
```

This feature requires the server to return token-level log probabilities and token bytes.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover input validation, A/B symmetry, JSON parsing, diagnostic correctness, history echo, control construction, confidence-based review, logprob alignment, and the complete offline workflow.

## Citation and license

The code is distributed under the MIT License. `CITATION.cff` currently lists only the confirmed corresponding contact. Complete the author list, release date, and software DOI before public release.
