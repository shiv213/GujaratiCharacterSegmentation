"""Build a static page comparing synthetic akshars with Meet1265 crops.

Images are copied into the output directory, which should stay under data/
or another gitignored folder. The page is what the recording scrolls through.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from pathlib import Path

# Spread across vowels, a few consonants, and the conjuncts at the end.
SAMPLE_INDEXES = (0, 1, 7, 12, 13, 24, 36, 60, 108, 168, 228, 300, 360, 396, 408, 420)


def build(summary_path: Path, meet_root: Path, synthetic_root: Path, out_dir: Path) -> Path:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    labels_path_note = summary
    out_dir.mkdir(parents=True, exist_ok=True)
    real_dir = out_dir / "real"
    synth_dir = out_dir / "synth"
    real_dir.mkdir(exist_ok=True)
    synth_dir.mkdir(exist_ok=True)

    from gujarati_hcr.catalog import akshar_labels
    from gujarati_hcr.verify import image_files

    labels = akshar_labels()
    cards = []
    for index in SAMPLE_INDEXES:
        real_files = image_files(meet_root / f"box_{index}")
        synth_files = sorted((synthetic_root / f"box_{index}").glob("*.png"))
        if not real_files or not synth_files:
            continue
        real_name = f"real-{index}.png"
        shutil.copyfile(real_files[0], real_dir / real_name)
        synth_names = []
        for copy_index, source in enumerate(synth_files[:3]):
            name = f"synth-{index}-{copy_index}.png"
            shutil.copyfile(source, synth_dir / name)
            synth_names.append(name)
        cards.append(
            {
                "index": index,
                "label": labels[index],
                "real": real_name,
                "synth": synth_names,
            }
        )

    page = out_dir / "index.html"
    page.write_text(_html(summary, cards, labels_path_note), encoding="utf-8")
    print(f"wrote {page}")
    return page


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _html(summary: dict, cards: list[dict], _note: dict) -> str:
    baseline = summary.get("baseline_b_test_accuracy", 0.06777493606138107)
    zero = summary["zero_shot_test_accuracy"]
    tuned = summary["finetune_test_accuracy"]
    fonts = ", ".join(html.escape(name) for name in summary.get("fonts", []))
    rows = []
    for card in cards:
        synth_imgs = "".join(
            f'<img src="synth/{html.escape(name)}" alt="synthetic {html.escape(card["label"])}">'
            for name in card["synth"]
        )
        rows.append(
            f"""
            <article class="card">
              <header><span class="idx">box_{card["index"]}</span> {html.escape(card["label"])}</header>
              <div class="pair">
                <figure>
                  <img src="real/{html.escape(card["real"])}" alt="real {html.escape(card["label"])}">
                  <figcaption>Meet1265</figcaption>
                </figure>
                <figure class="synth">
                  {synth_imgs}
                  <figcaption>Synthetic</figcaption>
                </figure>
              </div>
            </article>
            """
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Synthetic akshar pretraining</title>
  <style>
    :root {{ color-scheme: light; }}
    body {{
      margin: 0; font-family: "Iowan Old Style", Palatino, Georgia, serif;
      background: #f4f0e6; color: #1c1915;
    }}
    main {{ max-width: 980px; margin: 0 auto; padding: 32px 24px 80px; }}
    h1 {{ font-size: 2rem; margin-bottom: 0.2rem; }}
    p.lead {{ max-width: 42rem; line-height: 1.45; }}
    table {{ border-collapse: collapse; width: 100%; background: white; margin: 1.5rem 0 2rem; }}
    th, td {{ border-bottom: 1px solid #ddd4c4; text-align: left; padding: 0.7rem 0.9rem; }}
    th {{ font-size: 0.85rem; letter-spacing: 0.04em; text-transform: uppercase; }}
    td.num {{ font-variant-numeric: tabular-nums; font-size: 1.25rem; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .card {{ background: white; border: 1px solid #e4dccb; padding: 12px 14px 16px; }}
    .card header {{ font-size: 1.4rem; margin-bottom: 8px; }}
    .idx {{ color: #6d6458; font-size: 0.8rem; margin-right: 8px; }}
    .pair {{ display: flex; gap: 12px; align-items: flex-end; }}
    figure {{ margin: 0; }}
    img {{ width: 96px; height: 96px; background: white; border: 1px solid #ece4d4; object-fit: contain; }}
    figcaption {{ font-family: sans-serif; font-size: 0.72rem; letter-spacing: 0.04em; text-transform: uppercase; color: #6d6458; margin-top: 4px; }}
    .meta {{ font-family: sans-serif; font-size: 0.9rem; line-height: 1.5; color: #3c362e; }}
  </style>
</head>
<body>
  <main>
    <h1>Synthetic akshar pretraining</h1>
    <p class="lead">Same small CNN and the same Meet1265 test split as the 6.78% baseline. Printed OFL glyphs are distorted, the network is pretrained on them, then fine-tuned on the real training crops.</p>
    <table>
      <thead><tr><th>Run</th><th>Test accuracy</th><th>What it saw</th></tr></thead>
      <tbody>
        <tr><td>Baseline B, from scratch</td><td class="num">{_pct(baseline)}</td><td>Meet1265 train only, 30 epochs</td></tr>
        <tr><td>Synthetic zero-shot</td><td class="num">{_pct(zero)}</td><td>Synthetic pretrain, no real gradients</td></tr>
        <tr><td>After fine-tune</td><td class="num">{_pct(tuned)}</td><td>Pretrain, then Meet1265 train</td></tr>
      </tbody>
    </table>
    <p class="meta">
      Seed {summary.get("seed")} for generation and the Meet1265 split.
      Fine-tune data order uses seed {summary.get("finetune_seed")}.
      {summary.get("synthetic_images")} synthetic images,
      {summary.get("per_font")} copies of each OFL font,
      image size {summary.get("image_size")},
      pretrain {summary.get("pretrain_epochs")} epochs at lr {summary.get("pretrain_lr")},
      fine-tune {summary.get("finetune_epochs")} epochs at lr {summary.get("finetune_lr")},
      dropout {summary.get("dropout")},
      device {summary.get("device")}.
      Test size {summary.get("test_size")}.
      Fonts: {fonts}.
    </p>
    <h2>Real crops beside synthetic copies</h2>
    <div class="grid">
      {"".join(rows)}
    </div>
  </main>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Write the results viewer page.")
    parser.add_argument("--summary", type=Path, default=Path("data/runs/synthetic_pretrain/summary.json"))
    parser.add_argument("--meet", type=Path, default=Path("data/meet1265/preprocessed_images"))
    parser.add_argument("--synthetic", type=Path, default=Path("data/synthetic_akshar"))
    parser.add_argument("--out", type=Path, default=Path("data/viewer"))
    args = parser.parse_args()
    build(args.summary, args.meet, args.synthetic, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
