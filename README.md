# VOW Artifact

This directory contains the VOW reference implementation, runnable experiment
recipes, and the small static fixtures needed by those recipes.

The reference VOW configuration is:

- context window `h = 2`;
- green-list fraction `gamma = 0.5`;
- watermark strength `delta = 3.0`.

The checked-in plans are reference recipes for each evaluation family. They
specify the algorithms, datasets, model family, and evaluation stages. Sample
counts and batch sizes may be reduced to fit the evaluator's hardware.

## Quick start

Run all commands from this directory. Python 3.13, `uv`, a Rust toolchain,
Git, a C compiler, GNU Make, OpenMP, and OpenSSL development headers are
required. A CUDA GPU is recommended for the reference plans. See the
environment checklist in [ARTIFACT.md](ARTIFACT.md#2-environment) before
installation.

```bash
uv sync --frozen --no-dev
uv run --no-dev python scripts/build_native.py
uv run --no-dev python scripts/check_environment.py
uv run --no-dev python scripts/download_assets.py
uv run --no-dev wmexp check experiments/plans/quickstart.yaml
uv run --no-dev wmexp run experiments/plans/quickstart.yaml
uv run --no-dev wmexp status experiments/plans/quickstart.yaml
```

The default download command fetches only the model needed by the quick start.
Use `scripts/download_assets.py --full` before running the remaining plans; it
also prepares the model assets, ELI5, GSM8K, and the NLTK POS tagger. HumanEval
data is supplied by the locked `human-eval` package. The fixed C4 generation
subset is bundled under `data/`; the larger streaming C4 source used by the FPR
plan requires network access when that plan is run.

## Included plans

| Plan | Purpose |
| --- | --- |
| `quickstart.yaml` | Small VOW generation/detection smoke run |
| `tpr-token.yaml` | TPR as a function of detected token length |
| `tpr-ppl.yaml` | TPR/perplexity trade-off for selected VOW and KGW settings |
| `fpr.yaml` | Null-corpus false-positive calibration |
| `downstream.yaml` | GSM8K and HumanEval evaluation |
| `robustness.yaml` | Synonym and hosted-model transformations |
| `adaptive-forgery.yaml` | Adaptive forgery evaluation |

The latency experiment remains a standalone entry point:

```bash
uv run --no-dev python experiments/run_inter_token_latency.py vow
```

See [ARTIFACT.md](ARTIFACT.md) for hardware notes, plan scaling, external API
requirements, data provenance, and deterministic source packaging.

## Outputs

Running a plan creates a local `output/` directory. The `wmexp` aggregation
stages write machine-readable summaries there for completed runs.
