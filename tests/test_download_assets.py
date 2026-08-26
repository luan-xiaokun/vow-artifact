from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "download_assets.py"
SPEC = importlib.util.spec_from_file_location("download_assets", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_full_asset_download_prepares_models_gsm8k_and_nltk(tmp_path, monkeypatch):
    snapshots = []
    datasets = []
    nltk_resources = []

    monkeypatch.setattr(
        MODULE,
        "parse_args",
        lambda: argparse.Namespace(
            full=True,
            cache_dir=tmp_path / "huggingface",
            nltk_data_dir=tmp_path / "nltk",
        ),
    )
    monkeypatch.setattr(
        MODULE,
        "snapshot_download",
        lambda **kwargs: snapshots.append(kwargs),
    )
    monkeypatch.setattr(
        MODULE,
        "load_dataset",
        lambda *args, **kwargs: datasets.append((args, kwargs)),
    )
    def download_nltk(resource, **kwargs):
        nltk_resources.append((resource, kwargs))
        return True

    monkeypatch.setattr(MODULE.nltk, "download", download_nltk)

    assert MODULE.main() == 0
    assert {item["repo_id"] for item in snapshots} == {
        "Qwen/Qwen2.5-3B",
        "Qwen/Qwen2.5-3B-Instruct",
        "Qwen/Qwen2.5-7B",
        "distilbert/distilbert-base-uncased",
        "sentence-transformers/eli5",
    }
    assert datasets[0][0] == ("openai/gsm8k", "main")
    assert datasets[0][1]["split"] == "test"
    assert nltk_resources[0][0] == "averaged_perceptron_tagger_eng"
