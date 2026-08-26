#!/usr/bin/env python3
"""Download external model and dataset assets used by the reference plans."""

from __future__ import annotations

import argparse
from pathlib import Path

import nltk
from datasets import load_dataset
from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
QUICKSTART_MODELS = ("Qwen/Qwen2.5-3B",)
FULL_MODELS = (
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B",
    "distilbert/distilbert-base-uncased",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also download assets for PPL, downstream, robustness, and forgery.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help=(
            "Optional Hugging Face model and dataset cache directory; keep "
            "the corresponding Hugging Face cache variables set when running."
        ),
    )
    parser.add_argument(
        "--nltk-data-dir",
        type=Path,
        help="Optional NLTK data directory (also set NLTK_DATA when running).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    models = QUICKSTART_MODELS + (FULL_MODELS if args.full else ())
    for repository in models:
        print(f"Downloading model: {repository}")
        snapshot_download(
            repo_id=repository,
            repo_type="model",
            cache_dir=args.cache_dir,
        )

    if args.full:
        eli5_dir = ROOT / "data" / "eli5"
        print(f"Downloading dataset: sentence-transformers/eli5 -> {eli5_dir}")
        snapshot_download(
            repo_id="sentence-transformers/eli5",
            repo_type="dataset",
            local_dir=eli5_dir,
        )

        print("Downloading dataset: openai/gsm8k (main/test)")
        load_dataset(
            "openai/gsm8k",
            "main",
            split="test",
            cache_dir=(str(args.cache_dir) if args.cache_dir else None),
        )

        nltk_data_dir = args.nltk_data_dir
        if nltk_data_dir is not None:
            nltk_data_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading NLTK resource: averaged_perceptron_tagger_eng")
        downloaded = nltk.download(
            "averaged_perceptron_tagger_eng",
            download_dir=(str(nltk_data_dir) if nltk_data_dir else None),
        )
        if not downloaded:
            raise RuntimeError("NLTK POS-tagger download failed")

    print("Asset download complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
