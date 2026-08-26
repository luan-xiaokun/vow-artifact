# Artifact Guide

## 1. Package contents

The package contains:

- the Python implementation in `src/watermark_suite/`;
- the Rust/PyO3 VOPRF extension in `voprf-py/`;
- VOW and the evaluated LeftHash, SelfHash, RDF, PDW, and UPV baselines;
- reference plans under `experiments/plans/`;
- two standalone performance utilities under `experiments/`;
- fixed C4 prompts, public evaluation keys, and UPV evaluation weights under
  `data/`;
- implementation and experiment-engine tests under `tests/`.

## 2. Environment

The locked environment targets Python 3.13 on Linux. The following host tools
and development libraries are required:

- `uv` and Git;
- a recent stable Rust toolchain providing Cargo and `rustc`;
- GCC, GNU Make, and OpenMP for the RDF native kernel;
- a general C/C++ build toolchain, `pkg-config`, OpenSSL development headers,
  and libffi development headers for Python dependencies with native code;
- an NVIDIA driver compatible with the locked CUDA 12.8 PyTorch build for GPU
  experiments.

For example, the non-Python prerequisites on Ubuntu/Debian can be installed
with:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git pkg-config \
  libssl-dev libffi-dev libgomp1
```

Install Rust separately with the platform's package manager or `rustup`. Then
install the locked Python environment and build the standalone RDF kernel:

```bash
uv sync --frozen --no-dev
uv run --no-dev python scripts/build_native.py
```

The experiment plans use BF16 on CUDA by default.

The recommended full-run profile is one 48 GiB GPU. On smaller GPUs, reduce
generation and downstream `batch_size` values first. Perplexity evaluation in
`tpr-ppl.yaml` uses batch size 16 and is the most memory-intensive default.
Changing a plan creates a different plan identity, which is expected.

Run the offline fixture and toolchain check with:

```bash
uv run --no-dev python scripts/check_environment.py --require-cuda
```

To inspect the host and obtain suggested FPR parallelism without running the
benchmark:

```bash
uv run --no-dev python experiments/benchmark_fpr_calibration.py \
  --environment-only
```

## 3. External assets

The quick start requires `Qwen/Qwen2.5-3B`:

```bash
uv run --no-dev python scripts/download_assets.py
```

The full downloader additionally fetches or prepares:

- `Qwen/Qwen2.5-3B-Instruct`;
- `Qwen/Qwen2.5-7B` as the conditional-perplexity evaluator;
- `distilbert/distilbert-base-uncased` for synonym replacement;
- `sentence-transformers/eli5` into `data/eli5`;
- the `openai/gsm8k` `main` test split in the Hugging Face dataset cache;
- NLTK's `averaged_perceptron_tagger_eng` resource.

```bash
uv run --no-dev python scripts/download_assets.py --full
```

HumanEval data is installed with the locked `human-eval` Python package. The
FPR plan identifies its `allenai/c4` streaming source directly in the YAML and
downloads it when the plan runs. Except for identifiers explicitly present in
a plan, the asset downloader follows the current upstream repository state;
model and dataset revisions are intentionally not fixed by the downloader.

By default, Hugging Face and NLTK use their standard user caches. For a shared
or offline cache, set `HF_HOME` and `NLTK_DATA` consistently for both setup and
execution:

```bash
export HF_HOME=/path/to/huggingface-cache
export NLTK_DATA=/path/to/nltk-data
uv run --no-dev python scripts/download_assets.py --full
```

The downloader also accepts `--cache-dir` and `--nltk-data-dir` for explicit
cache management; the same locations must remain visible during plan checking
and execution.

Network access is required during initial setup and for the streaming FPR
source unless these caches are already populated.

## 4. Bundled fixtures

`data/CHECKSUMS.sha256` authenticates all bundled fixtures. In particular:

- `server_seed` is a public evaluation key, not a deployment secret;
- `pdw/{params,pk,sk}` are public reproducibility fixtures;
- `upv/combine_model.pt` and `upv/private_detector.pt` are needed only for the
  UPV evaluation baseline;
- `c4_realnewslike_subset_1000.jsonl` fixes the prompt population used by the
  generation-oriented reference plans. It is derived from the AllenAI C4
  `realnewslike` configuration and retains source text and metadata; see
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for provenance and scope.

## 5. Running plans

Always run commands from the artifact root so relative fixture paths resolve
correctly. Validate a recipe before starting it:

```bash
uv run --no-dev wmexp check experiments/plans/tpr-token.yaml
uv run --no-dev wmexp run experiments/plans/tpr-token.yaml
```

The experiment ledger supports resume, status, and error inspection:

```bash
uv run --no-dev wmexp status experiments/plans/tpr-token.yaml
uv run --no-dev wmexp errors PLAN_SHA256_DIGEST --traceback
```

For a fast functional check, use `quickstart.yaml`. For full runs, review and
adjust `batch_size`, `num_samples`, worker counts, and API-backed stages before
launching.

## 6. Plan-specific notes

- Unless a plan labels a setting as an alternative or an ablation, the VOW
  reference operating point is `h = 2`, `gamma = 0.5`, `delta = 3.0`.
- `tpr-token.yaml` evaluates the default VOW configuration and the four baseline
  implementations over token-length checkpoints.
- `tpr-ppl.yaml` evaluates four representative VOW points plus LeftHash and
  SelfHash under multinomial sampling, as well as an unwatermarked PPL baseline.
- `fpr.yaml` is intentionally large: it constructs up to one million null
  windows. Lower all matching `sample_num` values for a functional run.
- `downstream.yaml` contains the VOW default and quality-oriented alternative,
  together with the available baselines.
- `robustness.yaml` contains optional hosted transformations and embedding
  evaluation. Those stages require an `OPENAI_API_KEY`, incur external cost,
  and may exhibit service-side model drift.
- `adaptive-forgery.yaml` is computationally expensive because its construction
  loop is sequential and detector-adaptive.

## 7. Validation

Run the bundled unit tests with:

```bash
uv sync --frozen --group dev
uv run pytest tests
```

Successful installation, native-kernel compilation, fixture verification, plan
validation, and completion of the quick-start generation/detection chain
constitute the basic functional check for this source artifact.

## 8. Building the release archive

Do not package this directory with an unrestricted recursive `tar` command:
that can preserve workstation owner names and can accidentally include caches
or downloaded assets. The release builder uses an explicit source allowlist,
rejects unexpected files and local home-directory paths, normalizes modes,
timestamps, owners, and groups, and writes an in-archive SHA-256 manifest:

```bash
uv run --no-dev python scripts/build_release_archive.py
```

The default output is `dist/vow-artifact-source.tar.gz`; the command prints the
archive SHA-256. Set `SOURCE_DATE_EPOCH` or pass `--source-date-epoch` if the
release process requires a timestamp other than zero. Run the validation suite
before building the final archive. Do not substitute a previously built wheel
or sdist: this source archive deliberately includes `voprf-py/Cargo.lock` and
the RDF C source; native libraries are built during environment setup.
