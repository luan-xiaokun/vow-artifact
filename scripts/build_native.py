#!/usr/bin/env python3
"""Build the standalone OpenMP kernel used by the RDF detector."""

from __future__ import annotations

import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RDF_SOURCE = ROOT / "src" / "watermark_suite" / "schemes" / "rdf"


def main() -> int:
    subprocess.run(["make"], cwd=RDF_SOURCE, check=True)
    library = RDF_SOURCE / "optimized_levenshtein_c.so"
    if not library.is_file():
        raise RuntimeError(f"native build did not create {library}")
    print(f"Built {library.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
