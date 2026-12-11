#!/usr/bin/env python3
"""Build a Gujarati word-frequency list and bigram table for the keyboard candidate bar.

Sources (all counted from raw sentences, tokenized identically):
  * Leipzig Corpora Collection, Gujarati (CC BY 4.0): newscrawl 2011 300K + Wikipedia 2021 100K
  * IndicCorp v2 gu.txt (AI4Bharat, CC0): streamed via HTTP, only the first --indiccorp-mb MB

Outputs (in --out, default data/wordlist/):
  gu_freq.tsv     word<TAB>count, sorted by count desc (top --top-words, count >= --min-count)
  gu_bigrams.tsv  w1<TAB>w2<TAB>count, sorted desc (top --top-bigrams, both words in gu_freq)
  stats.json      counts used by SOURCES.md

Usage:
  uv run -p tools/wordlist/.venv python tools/wordlist/build.py [--indiccorp-mb 500]
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import re
import sys
import tarfile
import time
import unicodedata
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "wordlist_src"
LEIPZIG_URL = "https://downloads.wortschatz-leipzig.de/corpora/{name}.tar.gz"
LEIPZIG = ["guj_newscrawl_2011_300K", "guj_wikipedia_2021_100K"]
INDICCORP_URL = "https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/main/data/gu.txt"

ZW = "‌‍"
# A word: Gujarati letters/marks (U+0A81-U+0AEF minus digits handled below), with ZWJ/ZWNJ allowed inside.
GU_CHAR = "઀-૿"
WORD_RE = re.compile(f"^[{GU_CHAR}][{GU_CHAR}{ZW}]*$")
DIGITS_OR_SIGNS = re.compile("^[૦-૯૰૱]+$")  # digits, abbreviation sign, rupee sign
# Characters stripped from the edges of whitespace tokens (punctuation, quotes, danda, etc.)
EDGE_STRIP = re.compile(f"^[^{GU_CHAR}]+|[^{GU_CHAR}]+$")
VOWEL_SIGN = "ા-ૌૢૣ"
BAD_SEQ = re.compile(f"[{VOWEL_SIGN}્][{VOWEL_SIGN}્]")
LEAD_PUNCT = re.compile(f"^[^{GU_CHAR}{ZW}]")
TRAIL_PUNCT = re.compile(f"[^{GU_CHAR}{ZW}]$")


def normalize_token(tok: str) -> str | None:
    """Return the NFC Gujarati word for a whitespace token, or None if it isn't one."""
    tok = EDGE_STRIP.sub("", tok)
    tok = tok.strip(ZW + "૰")  # stray joiners / abbreviation sign at edges
    # ZWJ/ZWNJ are accepted inside words but folded away: in Gujarati text they are almost
    # always virama rendering hints (ત્‍યારે == ત્યારે) and would create duplicate candidates.
    tok = tok.replace("‌", "").replace("‍", "")
    if not tok or not WORD_RE.match(tok) or DIGITS_OR_SIGNS.match(tok):
        return None
    # must start with a letter (not a matra/virama/anusvara: broken-encoding artefacts),
    # use only assigned code points, and not stack two vowel signs / vowel sign + virama
    if unicodedata.category(tok[0]) != "Lo" or BAD_SEQ.search(tok):
        return None
    if any(unicodedata.category(c) == "Cn" for c in tok):
        return None
    return tok


class Counter2:
    def __init__(self, prune_at: int):
        self.uni: collections.Counter[str] = collections.Counter()
        self.bi: collections.Counter[tuple[str, str]] = collections.Counter()
        self.prune_at = prune_at
        self.pruned_below = 0  # bigram counts below this were dropped at some point (approximate)

    def add_line(self, line: str) -> int:
        line = unicodedata.normalize("NFC", line)
        prev = None
        n = 0
        for raw in line.split():
            w = normalize_token(raw)
            if w is None:
                prev = None  # non-Gujarati token breaks the bigram chain
                continue
            self.uni[w] += 1
            n += 1
            # punctuation/quotes before or after the word (e.g. "," "." "।" '"') break the chain
            if prev is not None and not LEAD_PUNCT.match(raw):
                self.bi[(prev, w)] += 1
            prev = None if TRAIL_PUNCT.search(raw) else w
        if len(self.bi) > self.prune_at:
            self._prune()
        return n

    def _prune(self):
        before = len(self.bi)
        self.bi = collections.Counter({k: v for k, v in self.bi.items() if v > 1})
        self.pruned_below = max(self.pruned_below, 2)
        print(f"  pruned bigrams {before:,} -> {len(self.bi):,}", file=sys.stderr)


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"downloading {url}", file=sys.stderr)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    return dest


def leipzig_sentences(name: str):
    """Yield sentence strings from a Leipzig tarball's *-sentences.txt (id<TAB>sentence)."""
    tgz = download(LEIPZIG_URL.format(name=name), RAW / f"{name}.tar.gz")
    with tarfile.open(tgz, "r:gz") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith("-sentences.txt"):
                f = tf.extractfile(m)
                assert f is not None
                for bline in f:
                    parts = bline.decode("utf-8", "replace").rstrip("\n").split("\t", 1)
                    if len(parts) == 2:
                        yield parts[1]
                return
    raise RuntimeError(f"no sentences file in {tgz}")


def indiccorp_lines(max_bytes: int):
    """Stream the first max_bytes of IndicCorp v2 gu.txt without storing it."""
    print(f"streaming first {max_bytes / 1e6:.0f} MB of IndicCorp v2 gu.txt", file=sys.stderr)
    headers = {"Range": f"bytes=0-{max_bytes - 1}"}
    with requests.get(INDICCORP_URL, headers=headers, stream=True, timeout=60) as r:
        r.raise_for_status()
        buf = b""
        for chunk in r.iter_content(1 << 20):
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for bl in lines:
                if bl.strip():
                    yield bl.decode("utf-8", "replace")
        # the final partial line is dropped on purpose (cut mid-line by the Range)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "wordlist")
    ap.add_argument("--indiccorp-mb", type=int, default=500, help="0 disables IndicCorp")
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--top-words", type=int, default=100_000)
    ap.add_argument("--top-bigrams", type=int, default=200_000)
    ap.add_argument("--min-bigram-count", type=int, default=3)
    ap.add_argument("--prune-at", type=int, default=25_000_000)
    ap.add_argument("--gzip-over-mb", type=float, default=20.0)
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    c = Counter2(args.prune_at)
    stats: dict = {"sources": {}}

    def run(label, it):
        t = time.time()
        lines = toks = 0
        for line in it:
            toks += c.add_line(line)
            lines += 1
            if lines % 500_000 == 0:
                print(f"  {label}: {lines:,} lines, {toks:,} tokens", file=sys.stderr)
        stats["sources"][label] = {"lines": lines, "gujarati_tokens": toks}
        print(f"{label}: {lines:,} lines, {toks:,} tokens ({time.time() - t:.0f}s)", file=sys.stderr)

    for name in LEIPZIG:
        run(name, leipzig_sentences(name))
    if args.indiccorp_mb > 0:
        run(f"IndicCorpV2_gu_first_{args.indiccorp_mb}MB", indiccorp_lines(args.indiccorp_mb * 1_000_000))

    words = [(w, n) for w, n in c.uni.most_common() if n >= args.min_count][: args.top_words]
    vocab = {w for w, _ in words}
    bigrams = [
        (a, b, n)
        for (a, b), n in c.bi.most_common()
        if n >= args.min_bigram_count and a in vocab and b in vocab
    ][: args.top_bigrams]

    def write(path: Path, rows):
        text = "".join("\t".join(map(str, r)) + "\n" for r in rows).encode("utf-8")
        if len(text) > args.gzip_over_mb * 1e6:
            path = path.with_suffix(path.suffix + ".gz")
            path.write_bytes(gzip.compress(text, 9, mtime=0))
        else:
            path.write_bytes(text)
        print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB, {len(rows):,} rows)", file=sys.stderr)
        return path.name

    stats.update(
        total_gujarati_tokens=sum(c.uni.values()),
        distinct_types=len(c.uni),
        words_written=len(words),
        min_word_count_in_list=words[-1][1] if words else 0,
        token_coverage_of_list=round(sum(n for _, n in words) / max(1, sum(c.uni.values())), 4),
        bigrams_written=len(bigrams),
        freq_file=write(args.out / "gu_freq.tsv", words),
        bigram_file=write(args.out / "gu_bigrams.tsv", bigrams),
    )
    (args.out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
