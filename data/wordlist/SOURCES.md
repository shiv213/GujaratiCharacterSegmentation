# Gujarati word list: sources and licenses

Built by `tools/wordlist/build.py` on 2026-12-07 (see `tools/wordlist/README.md`). Counts are in `stats.json`.

| File | Format | Rows | Size |
|---|---|---|---|
| `gu_freq.tsv` | `word<TAB>count`, sorted by count desc, UTF-8 NFC | 100,000 (min count 13) | 2.5 MB |
| `gu_bigrams.tsv` | `w1<TAB>w2<TAB>count`, sorted desc; both words are in `gu_freq.tsv`, count ≥ 3 | 200,000 | 6.7 MB |

Both files are plain text, not gzipped.

## Sources

| Source | License | Amount used | Gujarati tokens |
|---|---|---|---|
| Leipzig Corpora Collection, `guj_newscrawl_2011_300K` | CC BY 4.0 | all 300,000 sentences | 4,168,959 |
| Leipzig Corpora Collection, `guj_wikipedia_2021_100K` | CC BY 4.0 | all 100,000 sentences | 1,441,203 |
| AI4Bharat IndicCorp v2, `data/gu.txt` | CC0 1.0 | first 500 MB streamed over HTTP (772,436 lines of 14.1 GB) | 30,681,297 |
| **Total** | | | **36,291,459 tokens, 887,101 types** |

The 100k list covers 95.4% of all Gujarati tokens in the combined corpus. The 1M-sentence Leipzig corpus `guj_newscrawl_2014_1M` is listed in the Leipzig API, but its tarball has no public download URL (404), so it is not included. Per-source token counts are in `stats.json`.

Leipzig's Wikipedia sample is derived from Wikipedia (CC BY-SA). Only aggregate word and bigram counts are shipped here, not text. Word frequencies are generally treated as non-copyrightable facts, but the Leipzig attribution below is still required.

## Attribution (include in the app's acknowledgements)

> Gujarati word frequencies derived from the Leipzig Corpora Collection (Gujarati newscrawl 2011 and Wikipedia 2021 corpora), © Universität Leipzig / Deutscher Wortschatz, licensed under CC BY 4.0: D. Goldhahn, T. Eckart & U. Quasthoff (2012), "Building Large Monolingual Dictionaries at the Leipzig Corpora Collection: From 100 to 200 Languages", Proc. LREC 2012. https://wortschatz.uni-leipzig.de/
> Additional counts from AI4Bharat IndicCorp v2 (CC0): Doddapaneni et al. (2023), "Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages", ACL 2023.

## Processing

- Each line is NFC-normalized, then split on whitespace. Punctuation, quotes and similar characters are stripped from the edges of each token.
- A token is kept only if every character is in the Gujarati block (U+0A80–U+0AFF) or is ZWJ/ZWNJ. It must also:
  - start with a letter,
  - contain no unassigned code points,
  - contain no stacked vowel signs or vowel sign + virama (these come from broken legacy-font conversions),
  - not consist only of digits or signs.
- ZWJ/ZWNJ are accepted inside words but then **removed**. In this data they are virama rendering hints (`ત્‍યારે` → `ત્યારે`), and keeping them would split one word into duplicate candidates.
- Bigrams count only adjacent Gujarati words with no punctuation between them. Any non-Gujarati token breaks the chain.
- Words with count < 3 are dropped, and the list is capped at the top 100k (the effective cutoff is count ≥ 13).

## Not included

The GujaratiAPI dictionary (`shiv213/GujaratiAPI`, 6,626 unique headwords) has no license yet, so it is **not** part of these files. It was only used to measure coverage:

- 4,605 of 6,626 headwords (69.5%) appear in `gu_freq.tsv`: 339 in the top 1k, 1,850 in the top 10k and 3,829 in the top 50k.
- Most missing headwords are rare or archaic dictionary lemmas (`અકડાવું`, `અગણોતર`), spelling variants (`અંધારીયું`) or the 22 multi-word entries. Corpus text mostly contains inflected forms rather than citation forms.
