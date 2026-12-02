"""Sources, licenses, and the label tables the fetch scripts check against.

No images live here. Counts are what the pinned archives actually contain.
"""

from __future__ import annotations

MEET1265_DATASET = "Meet1265/Gujarati-Handwritten-Characters-Dataset"
MEET1265_HF = (
    "https://huggingface.co/datasets/Meet1265/Gujarati-Handwritten-Characters-Dataset"
)
MEET1265_KAGGLE = (
    "https://www.kaggle.com/datasets/meet1265/gujarati-handwritten-characters-dataset"
)
MEET1265_GITHUB = (
    "https://github.com/MKPTechnicals/Gujarati-Handwritten-Characters-Dataset"
)
# The Hugging Face viewer reports this many rows. Neither zip contains that many files.
MEET1265_VIEWER_ROWS = 8230

MEET1265_ARCHIVES = {
    "preprocessed_images.zip": {
        "url": f"{MEET1265_HF}/resolve/main/preprocessed_images.zip",
        "sha256": "23f9836b2a6a07ebf424f579074b5ab27857531de1f779adbc242594304d0fd4",
        "root": "preprocessed_images",
    },
    "output_boxes.zip": {
        "url": f"{MEET1265_HF}/resolve/main/output_boxes.zip",
        "sha256": "a293cca067a1ecc5120690d6dca4bdf12f66ba46f7396e45081b14a1af03aecb",
        "root": "output_boxes",
    },
}
MEET1265_CLASSES = 432
MEET1265_IMAGES = 3330

GOEL_URL = "https://github.com/Parth-Goel/gujarati-handwritten-digit-dataset"
GOEL_COMMIT = "df5aebb89a88d53519acfe0c5f5111b6ce59095d"
GOEL_CLASSES = (
    "0_zero",
    "1_one",
    "2_two",
    "3_three",
    "4_four",
    "5_five",
    "6_six",
    "7_seven",
    "8_eight",
    "9_nine",
)
GOEL_TRAIN_PER_CLASS = 560
GOEL_TEST_PER_CLASS = 240
GOEL_CITATION = (
    "P. Goel and A. Ganatra, \"Handwritten Gujarati Numerals Classification "
    "Based on Deep Convolution Neural Networks Using Transfer Learning "
    "Scenarios,\" IEEE Access, vol. 11, pp. 20202-20215, 2023, "
    "doi: 10.1109/ACCESS.2023.3249787."
)

# Independent vowels as published, then each consonant with the twelve matra slots.
_INDEPENDENT = ("અ", "આ", "ઇ", "ઈ", "ઉ", "ઊ", "ઋ", "એ", "ઐ", "ઓ", "ઔ", "અં")
_CONSONANTS = (
    "ક",
    "ખ",
    "ગ",
    "ઘ",
    "ચ",
    "છ",
    "જ",
    "ઝ",
    "ટ",
    "ઠ",
    "ડ",
    "ઢ",
    "ણ",
    "ત",
    "થ",
    "દ",
    "ધ",
    "ન",
    "પ",
    "ફ",
    "બ",
    "ભ",
    "મ",
    "ય",
    "ર",
    "લ",
    "વ",
    "શ",
    "ષ",
    "સ",
    "હ",
    "ળ",
    "ક્ષ",
    "ત્ર",
    "જ્ઞ",
)
_MATRAS = ("", "ા", "િ", "ી", "ુ", "ૂ", "ે", "ૈ", "ો", "ૌ", "ં", "ઃ")


def akshar_labels() -> tuple[str, ...]:
    """The 432 labels in ``box_<index>`` order from the Meet1265 card."""

    labels = list(_INDEPENDENT)
    for consonant in _CONSONANTS:
        labels.extend(consonant + matra for matra in _MATRAS)
    if len(labels) != MEET1265_CLASSES:
        raise RuntimeError(f"expected {MEET1265_CLASSES} labels, built {len(labels)}")
    return tuple(labels)
