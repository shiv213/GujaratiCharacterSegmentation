"""Generate shared/charset.json — the single source of truth for recognizer labels.

Tier 1: standalone glyphs a user draws one at a time (vowels, consonants,
        common conjuncts, digits, vowel signs / modifiers, symbols).
Tier 2: barakhadi — consonant (+ conjunct) combined with each vowel sign,
        which users frequently write as one unit.

Run:  python3 shared/gen_charset.py
"""
import json
import pathlib
import unicodedata

VOWELS = ["અ", "આ", "ઇ", "ઈ", "ઉ", "ઊ", "ઋ", "એ", "ઐ", "ઓ", "ઔ", "ઍ", "ઑ", "અં", "અઃ"]
CONSONANTS = list("કખગઘઙચછજઝઞટઠડઢણતથદધનપફબભમયરલવશષસહળ")
CONJUNCTS = ["ક્ષ", "જ્ઞ", "શ્ર", "ત્ર"]
DIGITS = list("૦૧૨૩૪૫૬૭૮૯")
# Dependent signs drawn on their own (after a base was entered).
SIGNS = ["ા", "િ", "ી", "ુ", "ૂ", "ૃ", "ે", "ૈ", "ો", "ૌ", "ં", "ઃ", "્", "ઁ", "ૅ", "ૉ"]
SYMBOLS = ["ૐ", "૱"]
# Vowel signs used for barakhadi (tier 2). Bare consonant is tier 1.
BARAKHADI_SIGNS = ["ા", "િ", "ી", "ુ", "ૂ", "ે", "ૈ", "ો", "ૌ", "ં", "ઃ"]


def entry(label, group, tier):
    return {
        "label": label,
        "group": group,
        "tier": tier,
        "codepoints": [f"U+{ord(c):04X}" for c in label],
        "names": [unicodedata.name(c, "?") for c in label],
    }


def main():
    out = []
    for g, items in [("vowel", VOWELS), ("consonant", CONSONANTS), ("conjunct", CONJUNCTS),
                     ("digit", DIGITS), ("sign", SIGNS), ("symbol", SYMBOLS)]:
        out += [entry(x, g, 1) for x in items]
    for base in CONSONANTS + CONJUNCTS:
        for s in BARAKHADI_SIGNS:
            out.append(entry(base + s, "barakhadi", 2))
    labels = [e["label"] for e in out]
    assert len(labels) == len(set(labels)), "duplicate labels"
    path = pathlib.Path(__file__).with_name("charset.json")
    path.write_text(json.dumps({
        "version": 1,
        "tier1_count": sum(e["tier"] == 1 for e in out),
        "tier2_count": sum(e["tier"] == 2 for e in out),
        "classes": out,
    }, ensure_ascii=False, indent=1))
    print(f"wrote {path}: {len(out)} classes")


if __name__ == "__main__":
    main()
