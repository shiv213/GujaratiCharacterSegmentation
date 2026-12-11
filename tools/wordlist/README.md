# Gujarati word list builder

Builds `data/wordlist/gu_freq.tsv` (unigram counts, read by the iOS and Android Suggester) and `data/wordlist/gu_bigrams.tsv` (next-word counts). Sources, licenses and attribution are in `data/wordlist/SOURCES.md`.

```sh
cd tools/wordlist
uv venv -p 3.12 .venv && uv pip install -p .venv requests
cd ../..
tools/wordlist/.venv/bin/python tools/wordlist/build.py            # ~2 min, ~80 MB download + 500 MB stream
tools/wordlist/.venv/bin/python tools/wordlist/build.py --help     # --indiccorp-mb, --top-words, --top-bigrams, ...
```

- The Leipzig tarballs (about 76 MB) are cached in `data/raw/wordlist_src/`, which is gitignored. You can delete them after a build.
- IndicCorp v2 `gu.txt` (14 GB) is **streamed** with an HTTP Range request. Nothing is written to disk. Pass `--indiccorp-mb 0` to skip it, or a larger value for more data.
- An output larger than `--gzip-over-mb` (20 MB) is written as `.tsv.gz` instead.
- Output is deterministic for a fixed set of inputs.

## A tiny prediction model for the candidate bar

- **Completion:** among words with the typed prefix, rank by `count` from `gu_freq.tsv`.
- **Next word:** look up `P(w2|w1) = c(w1,w2)/c(w1)` in `gu_bigrams.tsv`. If `w1` has no bigrams, back off to `0.4 * c(w2)/N` (stupid backoff), where `N` = sum of the counts in `gu_freq.tsv`.
- **Prefix + previous word:** score each candidate as `log P_backoff(w|prev)` and add it to the recognizer's log-probability.
