# Third-Party Notices and Provenance

The names and organizations in this document identify upstream projects and
copyright holders only. They do not identify the creators of this artifact.

The top-level [MIT license](LICENSE) applies to the original VOW
implementation, experiment harness, and supporting code unless a file or
subtree is identified below. It does not replace third-party terms.

## Code with a declared upstream license

- **KGW / LeftHash / SelfHash.** Files under
  `src/watermark_suite/schemes/kgw/` are adapted from
  <https://github.com/jwkirchenbauer/lm-watermarking>. Their file headers retain
  the upstream copyright notice and apply the Apache License 2.0. The complete
  license is included as [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt).
- **NLTK-derived normalization code.** The attribution retained in
  `src/watermark_suite/schemes/kgw/detection.py` identifies the relevant NLTK
  authors. NLTK is distributed under the Apache License 2.0, included above.
- **Transformers-derived sampling code.** The rejection-sampling generation
  loop in `src/watermark_suite/schemes/vow/rejection_sampling.py` is adapted
  from Hugging Face Transformers' `GenerationMixin`. Transformers is
  distributed under the Apache License 2.0, included above.
- **PDW.** The `src/watermark_suite/schemes/pdw/` subtree is adapted from
  <https://github.com/jfairoze/publicly-detectable-watermark> and is provided
  under GPL-3.0-only. The complete license is included as
  [`licenses/GPL-3.0-only.txt`](licenses/GPL-3.0-only.txt). The top-level MIT
  license does not override the terms of this subtree.

## Upstream code without a declared repository license

The following upstream repositories did not contain an explicit license file
when this artifact was assembled:

- **RDF:** <https://github.com/jthickstun/watermark>;
- **MTP pseudorandom generator used by RDF:** <https://github.com/james727/MTP>;
- **UPV:** <https://github.com/THU-BPM/unforgeable_watermark>.

The source URLs are retained for provenance. Their inclusion here does not
create or expand redistribution rights. Permission or another valid legal basis
must be confirmed before redistributing these adaptations or the UPV weight
files beyond the evaluation context for which this artifact is supplied. If
that confirmation is unavailable, remove the RDF and UPV implementations,
their plans and tests, and `data/upv/*.pt` from a public redistribution.

## Data and externally downloaded assets

- `data/c4_realnewslike_subset_1000.jsonl` is a fixed subset derived from the
  [AllenAI C4](https://huggingface.co/datasets/allenai/c4) `realnewslike`
  configuration, which in turn contains cleaned web
  content collected from Common Crawl. It is included to preserve the prompt
  population used by the reference generation plans. Its `text`, URL,
  timestamp, prompt, and completion fields remain source-corpus content;
  downstream use remains subject to the C4/Common Crawl documentation and any
  rights associated with the underlying pages.
- `data/server_seed` and `data/pdw/{params,pk,sk}` are public evaluation
  fixtures, not deployment secrets.
- `data/upv/combine_model.pt` and `data/upv/private_detector.pt` are evaluation
  weights derived from the UPV baseline. Their redistribution status follows
  the unresolved UPV item above.
- Qwen, DistilBERT, ELI5, GSM8K, HumanEval, and streaming C4 assets are
  retrieved from their upstream hosts by the environment and download tools,
  where their respective terms apply.

Dependencies listed in `pyproject.toml`, `uv.lock`, and `voprf-py/Cargo.lock`
are obtained from their upstream package registries and remain under their own
licenses. This notice records provenance and license boundaries; it is not a
substitute for upstream license texts or legal review.
