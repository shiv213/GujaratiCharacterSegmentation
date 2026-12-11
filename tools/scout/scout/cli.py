"""Command line: `python -m scout {discover,report,harvest,show,queries}`."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .http import Http
from .store import Store


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / ".git").exists():
            return p
    return Path.cwd()


def _common(ap: argparse.ArgumentParser):
    ap.add_argument("--data-dir", type=Path, default=None, help="default: <repo>/data/scout")
    ap.add_argument("-v", "--verbose", action="store_true")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scout", description="Discover handwritten Gujarati datasets.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("discover", help="search sources, score, dedup, export")
    _common(d)
    from .sources import DEFAULT_SOURCES
    d.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES, help=f"subset of {DEFAULT_SOURCES}")
    d.add_argument("--max-queries", type=int, default=25)
    d.add_argument("--per-query", type=int, default=20, help="results per query per source")
    d.add_argument("--query", action="append", default=[], help="extra query (repeatable)")
    d.add_argument("--requery-days", type=float, default=7.0, help="re-run a query/source pair after N days")
    d.add_argument("--max-papers", type=int, default=25, help="papers to mine for dataset links per run")
    d.add_argument("--max-enrich", type=int, default=60)
    d.add_argument("--no-fulltext", action="store_true", help="don't mine papers' OA PDFs/landing pages")
    d.add_argument("--no-llm", action="store_true", help="ignore ANTHROPIC_API_KEY")
    d.add_argument("--max-llm", type=int, default=80)
    d.add_argument("--no-expand", action="store_true")
    d.add_argument("--cache-ttl-hours", type=float, default=24 * 7)
    d.add_argument("--catalog", type=Path, default=None, help="curated catalog to read seeds from "
                                                              "(default <repo>/data/catalog.json, read-only)")

    r = sub.add_parser("report", help="re-score and re-export candidates.json + REPORT.md")
    _common(r)
    r.add_argument("--top", type=int, default=150)

    h = sub.add_parser("harvest", help="download approved candidates (dry-run unless --execute)")
    _common(h)
    h.add_argument("--id", action="append", default=[], dest="ids")
    h.add_argument("--min-score", type=float, default=None)
    h.add_argument("--licenses", default="permissive",
                   help="comma list of: permissive,copyleft,noncommercial,noderivatives,any")
    h.add_argument("--allow-unknown-license", action="store_true")
    h.add_argument("--max-gb", type=float, default=2.0, help="per-item size cap")
    h.add_argument("--reserve-gb", type=float, default=5.0, help="keep at least this much disk free")
    h.add_argument("--no-extract", action="store_true")
    h.add_argument("--execute", action="store_true", help="actually download (default: dry run)")
    h.add_argument("--raw-dir", type=Path, default=None, help="default: <repo>/data/raw")

    s = sub.add_parser("show", help="print one candidate as JSON")
    _common(s)
    s.add_argument("id")

    q = sub.add_parser("queries", help="show query log and expansion pool")
    _common(q)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    root = repo_root()
    data_dir = args.data_dir or root / "data" / "scout"
    data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(data_dir / "catalog.sqlite")

    if args.cmd == "discover":
        from .discover import DiscoverConfig, Discoverer
        from .report import export
        http = Http(data_dir / "cache", ttl_hours=args.cache_ttl_hours)
        catalog = args.catalog or root / "data" / "catalog.json"
        cfg = DiscoverConfig(sources=args.sources, max_queries=args.max_queries, per_query_limit=args.per_query,
                             requery_days=args.requery_days, max_papers=args.max_papers,
                             max_enrich=args.max_enrich, mine_papers=True, fulltext=not args.no_fulltext,
                             use_llm=not args.no_llm, max_llm=args.max_llm, expand=not args.no_expand,
                             catalog_path=catalog if catalog.exists() else None, extra_queries=args.query)
        summary = Discoverer(http, store, cfg).run()
        js, md = export(store, data_dir)
        print(json.dumps(summary, indent=1, ensure_ascii=False))
        print(f"wrote {js} and {md}")
        _print_top(store)
        return 0

    if args.cmd == "report":
        from .report import export
        from .scoring import score
        for c in store.all():
            score(c)
            store.save(c)
        store.commit()
        js, md = export(store, data_dir, top=args.top)
        print(f"wrote {js} and {md}")
        _print_top(store)
        return 0

    if args.cmd == "harvest":
        from .harvest import HarvestConfig, harvest
        if not args.ids and args.min_score is None:
            print("specify --id ID (repeatable) or --min-score N", file=sys.stderr)
            return 2
        cfg = HarvestConfig(ids=args.ids, min_score=args.min_score,
                            licenses={x.strip() for x in args.licenses.split(",") if x.strip()},
                            allow_unknown_license=args.allow_unknown_license, max_bytes=int(args.max_gb * 2**30),
                            reserve_bytes=int(args.reserve_gb * 2**30), dry_run=not args.execute,
                            extract=not args.no_extract, raw_dir=args.raw_dir or root / "data" / "raw")
        harvest(store, Http(data_dir / "cache"), cfg)
        return 0

    if args.cmd == "show":
        c = store.get(args.id)
        if not c:
            print("not found", file=sys.stderr)
            return 1
        print(json.dumps(c.to_dict(), indent=1, ensure_ascii=False))
        return 0

    if args.cmd == "queries":
        for row in store.query_log():
            print("\t".join(str(x) for x in row))
        print("\n# pool")
        for q, o, p in store.pool():
            print(f"{p:.2f}\t{q}\t{o}")
        return 0
    return 1


def _print_top(store: Store, n: int = 15):
    print("\nTop candidates:")
    for c in [c for c in store.all() if c.item_type != "paper"][:n]:
        print(f"  {c.score:5.1f}  {c.kind:13s} {str(c.license or '?')[:14]:14s} {c.id:45s} {c.title[:60]}")


if __name__ == "__main__":
    sys.exit(main())
