# gujarati-hw-scout

Continuously discovers **handwritten Gujarati** datasets on the open web, ranks them, and (only when you
ask) downloads approved ones.

```
tools/scout/
  scout/sources/   pluggable backends: github, huggingface, zenodo, figshare, datacite, kaggle,
                   openalex, semanticscholar, arxiv, mendeley, datagovin
  scout/scoring.py heuristic 0–100 relevance + kind inference
  scout/llm.py     optional Claude judge (only if ANTHROPIC_API_KEY is set)
  scout/store.py   SQLite catalog + dedup (normalized URLs, DOIs, Zenodo/arXiv/Mendeley ids, forks)
  scout/discover.py pipeline: queries → score → dedup → enrich → mine papers → expand queries
  scout/harvest.py opt-in downloader (dry-run default) + scout/safe_extract.py
```

Outputs (in `data/scout/`): `catalog.sqlite` (state, query log, expansion pool), `candidates.json`,
`REPORT.md`, `cache/` (HTTP cache, gitignored). Harvested data goes to `data/raw/<id>/`.
The tool **reads** `data/catalog.json` (hand-curated, if present) for extra seeds and never writes it.

## Setup

```sh
cd tools/scout
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
```

## Use

```sh
cd tools/scout
.venv/bin/python -m scout discover                       # all sources, 25 queries
.venv/bin/python -m scout discover --sources github huggingface zenodo --max-queries 10
.venv/bin/python -m scout discover --query "gujarati signature dataset"
.venv/bin/python -m scout report                         # re-score + re-export only (no network)
.venv/bin/python -m scout show zenodo-1234567            # full JSON for one candidate
.venv/bin/python -m scout queries                        # query log + expansion pool

# harvesting — dry run by default
.venv/bin/python -m scout harvest --id zenodo-1234567
.venv/bin/python -m scout harvest --min-score 70 --licenses permissive
.venv/bin/python -m scout harvest --id kaggle-x-y --licenses permissive,noncommercial --execute
```

Each run picks up to `--max-queries` queries that haven't run against a source in `--requery-days`
(default 7): first CLI queries, then seeds, then names from the curated catalog, then auto-expanded
queries (dataset names cited in papers, names/tags of relevant repos, Gujarati phrases, authors of
relevant papers). So repeated scheduled runs gradually explore further.

### Credentials (all optional; sources without them are skipped gracefully)

| env / file | effect |
|---|---|
| `GITHUB_TOKEN` or `gh auth token` | higher GitHub limits + code search |
| `HF_TOKEN` | Hugging Face gated metadata |
| `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY` | enables Kaggle |
| `S2_API_KEY` | Semantic Scholar (the anonymous pool is often rate-limited) |
| `OPENALEX_API_KEY` | OpenAlex own budget |
| `DATA_GOV_IN_API_KEY` | enables data.gov.in |
| `ANTHROPIC_API_KEY` | enables the LLM judge (`claude-haiku-5-5`, override `SCOUT_LLM_MODEL`) |

Mendeley Data has no anonymous search API and its web API path is disallowed by robots.txt, so the
module reports itself as unavailable. Mendeley datasets (DOI prefix `10.17632`) are found through
DataCite instead.

### Politeness and privacy

* Every request sends the generic User-Agent `gujarati-hw-scout/0.1`, with no name or email.
* Requests are rate-limited per host (for example arXiv ≥3 s, Semantic Scholar ≥3.5 s). The client
  retries with backoff on 429/5xx and honors `Retry-After`.
* Before fetching any HTML or PDF that isn't an API endpoint (paper full text, generic download links),
  the tool checks `robots.txt`.
* Responses are cached on disk for 7 days (`--cache-ttl-hours`). Cached URLs never include query
  strings, so API keys passed as parameters aren't written to the cache.
* The LLM judge receives only public candidate metadata: title, description, a README excerpt, file
  names and links.

## Scoring

The heuristic score runs from 0 to 100. The components are:

| component | max points | how it's earned |
|---|---|---|
| Gujarati signal | 35 | "gujarati" in the title or name, Gujarati-script (U+0A80–U+0AFF) character count, the `gu` language tag. "Indic/multi-script" earns partial credit. |
| Handwriting signal | 25 | handwriting terms in the title or text, online/stroke terms, barakhadi. |
| Data signal | 15 | dataset terms in the title or text; the item is a dataset. |
| Recognition/OCR terms | 4 | |
| File evidence | 10 | 100+ images, archives over 5 MB, or InkML/stroke files. |
| License | 6 | permissive scores higher than other known licenses. |

Penalties apply for off-topic NLP or speech, printed or synthetic-only data, no Gujarati signal, no
handwriting signal, papers (×0.6), and forks.

`kind` is one of `offline_char`, `online_stroke`, `word`, `line`, `printed`, `code_only`, `paper_only`
or `irrelevant`.

With an LLM key, final score = 0.5 × heuristic + 0.5 × LLM verdict.

## Harvest safety

* Dry run unless `--execute`.
* License gate: `--licenses` takes a comma list of `permissive`, `copyleft`, `noncommercial`,
  `noderivatives` or `any`. Unknown licenses are refused unless `--allow-unknown-license`.
* Per-item cap `--max-gb` (default 2). The cap is checked against the advertised sizes and enforced
  again while streaming.
* Free disk must stay above `--reserve-gb` (default 5) after the download plus extraction.
* Every file gets a sha256, and `manifest.json` records the source URL, license, date and hashes.
* Archives are extracted with `safe_extract`. It rejects absolute paths, `..`, symlinks and hardlinks,
  device files, oversize content and zip-bomb headers. Extracted files are written 0644, and nothing
  is ever executed.

## Scheduling

cron (daily at 03:17):

```cron
17 3 * * * cd /path/to/repo/tools/scout && .venv/bin/python -m scout discover --max-queries 20 >> ../../data/scout/cron.log 2>&1
```

launchd (macOS) — `~/Library/LaunchAgents/local.gujarati-hw-scout.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>local.gujarati-hw-scout</string>
  <key>WorkingDirectory</key><string>/path/to/repo/tools/scout</string>
  <key>ProgramArguments</key><array>
    <string>/path/to/repo/tools/scout/.venv/bin/python</string><string>-m</string><string>scout</string>
    <string>discover</string><string>--max-queries</string><string>20</string>
  </array>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>3</integer><key>Minute</key><integer>17</integer></dict>
  <key>StandardOutPath</key><string>/path/to/repo/data/scout/launchd.log</string>
  <key>StandardErrorPath</key><string>/path/to/repo/data/scout/launchd.log</string>
</dict></plist>
```

Load it with `launchctl load ~/Library/LaunchAgents/local.gujarati-hw-scout.plist`. Harvesting is never
scheduled automatically.

## Tests

```sh
cd tools/scout && .venv/bin/python -m pytest -q
```

The tests cover scoring, license classification, URL/DOI normalization and dedup (including fork
collapse and bridging merges), safe extraction (traversal, symlinks, devices, size caps), the sources
and pipeline against mocked HTTP (`responses`), robots handling, and the harvester's dry-run, license,
size and disk gates.
