"""Clone the Goel digit dataset into data/goel (gitignored).

The upstream repository has no SPDX license. This script prints the required
citation and does not copy images into the git tree.

    pip install -e ".[dev]"
    python scripts/fetch_goel_digits.py --dest data/goel
"""

from __future__ import annotations

from gujarati_hcr.fetch import goel_main

if __name__ == "__main__":
    raise SystemExit(goel_main())
