"""Download Meet1265 akshar crops into data/meet1265 (gitignored).

Requires an editable install so ``gujarati_hcr`` imports::

    pip install -e ".[dev]"
    python scripts/fetch_meet1265.py --dest data/meet1265
"""

from __future__ import annotations

from gujarati_hcr.fetch import meet_main

if __name__ == "__main__":
    raise SystemExit(meet_main())
