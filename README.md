# History Echo Effect

![Overview of the history echo effect, paired evaluation design, and main findings](docs/images/history_echo_overview.jpeg)

A minimal implementation of the history echo experiments: paired diagnostic inputs with and without recent patient history, model inference, diagnostic evaluation, history echo analysis, and confidence-based review.

## Installation

Python 3.10 or later is recommended.

```bash
git clone https://github.com/sjlmg/history-echo-effect.git
cd history-echo-effect
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

Run the offline demonstration with the included synthetic cases:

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

The two synthetic cases only verify the software workflow; their results have no clinical or research interpretation.

## Use your own data

Prepare a UTF-8 JSONL file with one case per line, following [`examples/cases.example.jsonl`](examples/cases.example.jsonl). The example includes one history-covered case (`seen`) and one history-uncovered case (`new`). Chinese field names are part of the input schema and should be preserved.

`arm_A` contains the current encounter without added history. `arm_B.当次信息` must be identical to `arm_A`, while `arm_B.历史就诊` contains previous encounters.

Validate the file before inference:

```bash
python script/validate_input.py /path/to/private_cases.jsonl
```

Run inference with a local vLLM or another OpenAI-compatible server, then evaluate the outputs:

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

Use `--limit 10` for a small smoke run. Run `python script/<script_name>.py --help` for control experiments, log-probability analysis, and other options.

## Prompts

All model-facing Chinese prompts are in [`script/prompt_render.py`](script/prompt_render.py). See `REQUIREMENTS` for the output requirements and `build_prompts()` for the complete paired-input prompt.

## Privacy

All examples are fully synthetic. Clinical records, patient-level model outputs, and patient-level analysis records must remain in a controlled environment and must not be committed to this repository. The `data/` and `results/` directories are ignored by Git.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Citation and license

The code is released under the MIT License. Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
