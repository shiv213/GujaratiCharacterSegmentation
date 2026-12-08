from scout.models import Candidate, FileEntry
from scout.scoring import score
from scout.textutil import classify_license, detect_license_in_text, gujarati_ratio


def cand(**kw):
    base = dict(source="test", source_id=kw.pop("sid", "x"), url="https://example.org/x")
    base.update(kw)
    return Candidate(**base)


def test_gujarati_handwriting_dataset_scores_high():
    c = score(cand(title="Gujarati Handwritten Character Dataset",
                   description="Scanned images of handwritten ગુજરાતી અક્ષર and numerals from 200 writers.",
                   item_type="dataset", license="cc-by-4.0",
                   files=[FileEntry("chars.zip", "https://x/chars.zip", 80_000_000)]))
    assert c.heuristic_score >= 75
    assert c.kind == "offline_char"
    assert c.license == "CC-BY" and c.license_class == "permissive"


def test_offtopic_gujarati_nlp_scores_low():
    c = score(cand(title="Gujarati news sentiment corpus", description="Gujarati news articles for NLP.",
                   item_type="dataset"))
    assert c.heuristic_score < 35
    assert c.kind == "irrelevant"


def test_non_gujarati_handwriting_scores_low():
    c = score(cand(title="Arabic handwritten digits", description="handwritten digit images dataset",
                   item_type="dataset"))
    assert c.heuristic_score < 45


def test_online_strokes_kind():
    c = score(cand(title="Gujarati online handwriting", item_type="dataset",
                   description="Pen trajectories (strokes) captured on a tablet, InkML format"))
    assert c.kind == "online_stroke"


def test_printed_only_penalized():
    hw = score(cand(title="Gujarati OCR dataset", description="handwritten word images", item_type="dataset"))
    pr = score(cand(title="Gujarati OCR dataset", description="printed synthetic word images rendered from fonts",
                    item_type="dataset"))
    assert pr.heuristic_score < hw.heuristic_score
    assert pr.kind == "printed"


def test_paper_discounted_and_code_only():
    p = score(cand(title="Gujarati handwritten character recognition using CNN", item_type="paper"))
    d = score(cand(title="Gujarati handwritten character recognition dataset", item_type="dataset"))
    assert p.heuristic_score < d.heuristic_score and p.kind == "paper_only"
    code = score(cand(title="gujarati-handwriting-recognizer", item_type="repo",
                      description="Keras CNN for handwriting recognition of Gujarati"))
    assert code.kind == "code_only"


def test_language_tag_and_script_detection():
    n, ratio = gujarati_ratio("ગુજરાતી text")
    assert n == 7 and 0 < ratio < 1
    c = score(cand(title="hw-chars", description="handwritten character images", item_type="dataset",
                   extra={"languages": ["gu"]}))
    assert "language tag gu" in c.score_reasons


def test_license_classification():
    assert classify_license("cc-by-nc-sa-4.0") == ("CC-BY-NC-SA", "noncommercial")
    assert classify_license("MIT")[1] == "permissive"
    assert classify_license("Creative Commons Attribution 4.0 International")[1] == "permissive"
    assert classify_license("CC BY-SA 4.0")[1] == "copyleft"
    assert classify_license("other")[1] == "unknown"
    assert classify_license(None) == (None, "unknown")
    assert detect_license_in_text("## License\nThis data is released under CC0 1.0.") == "CC0-1.0"


def test_printed_in_title_and_other_scripts():
    p = score(cand(title="A synthetic multilingual dataset of printed digit images",
                   description="Includes Gujarati digits; unlike handwritten datasets ...", item_type="dataset"))
    assert p.kind == "printed" and p.heuristic_score < 50
    m = score(cand(title="MODI-HChar: Historical MODI Script Handwritten Character Dataset",
                   description="Indic script handwritten characters", item_type="dataset"))
    assert m.heuristic_score < 40
    # generic "strokes" of a character is not online data
    s = score(cand(title="Gujarati handwritten characters", description="each character has curved strokes",
                   item_type="dataset"))
    assert s.kind == "offline_char"
