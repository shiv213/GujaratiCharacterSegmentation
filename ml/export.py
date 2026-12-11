"""Export a trained checkpoint to Core ML, ONNX (and optionally TFLite) + labels/meta.

    python ml/export.py --ckpt ml/runs/<run>/last.pt [--out model] [--tflite]

Outputs (MODEL_CONTRACT.md v1):
    model/GujaratiHW.mlpackage   input `image` [1,1,64,64] float32, output `logits` [1,N]
    model/gujarati_hw.onnx       same names, opset 17
    model/labels.json            index -> label
    model/meta.json
Parity is verified (PyTorch vs ONNX Runtime vs Core ML) on random and real-like inputs.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gujhw.model import build_model  # noqa: E402
from gujhw.raster import BOX, LINE_WIDTH, SIZE  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
warnings.filterwarnings("ignore")


def dir_size(p):
    if os.path.isfile(p):
        return os.path.getsize(p)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(p) for f in fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=os.path.join(REPO, "model"))
    ap.add_argument("--fp16", action="store_true", default=True, help="Core ML weights in fp16 (default)")
    ap.add_argument("--tflite", action="store_true")
    ap.add_argument("--int8", action="store_true", help="also write gujarati_hw.int8.onnx (static QDQ)")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    labels = ck["labels"]
    N = len(labels)
    model = build_model(N, ck.get("arch", "base"))
    model.load_state_dict(ck["model"])
    model.eval()
    os.makedirs(args.out, exist_ok=True)

    example = torch.zeros(1, 1, SIZE, SIZE)
    # --- ONNX
    onnx_path = os.path.join(args.out, "gujarati_hw.onnx")
    torch.onnx.export(model, example, onnx_path, input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamo=False, do_constant_folding=True)
    import onnx
    m = onnx.load(onnx_path)
    onnx.checker.check_model(m)
    # embed metadata
    for k, v in {"labels": json.dumps(labels, ensure_ascii=False), "contract_version": "1"}.items():
        e = m.metadata_props.add()
        e.key, e.value = k, v
    onnx.save(m, onnx_path)

    # --- Core ML
    import coremltools as ct
    traced = torch.jit.trace(model, example)
    mlm = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=(1, 1, SIZE, SIZE), dtype=np.float32)],
                     outputs=[ct.TensorType(name="logits", dtype=np.float32)], convert_to="mlprogram",
                     minimum_deployment_target=ct.target.iOS15,
                     compute_precision=ct.precision.FLOAT16 if args.fp16 else ct.precision.FLOAT32)
    mlm.short_description = "Gujarati handwritten character recognizer (contract v1). Softmax over logits; labels in labels.json."
    mlm.input_description["image"] = "64x64 rasterized strokes, 0=background 1=ink (see MODEL_CONTRACT.md)"
    mlm.output_description["logits"] = f"raw logits over {N} classes"
    mlm.user_defined_metadata["labels"] = json.dumps(labels, ensure_ascii=False)
    mlm.user_defined_metadata["contract_version"] = "1"
    ml_path = os.path.join(args.out, "GujaratiHW.mlpackage")
    if os.path.exists(ml_path):
        shutil.rmtree(ml_path)
    mlm.save(ml_path)

    # --- parity
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    inputs = [rng.random((1, 1, SIZE, SIZE), dtype=np.float32) for _ in range(3)]
    # realistic inputs: synthetic val samples if present
    try:
        import glob
        vs = sorted(glob.glob(os.path.join(REPO, "ml", "runs", "synthval_t*.npz")))
        if vs:
            z = np.load(vs[0])
            for i in rng.choice(len(z["yc"]), 5, replace=False):
                inputs.append((z["Xc"][i].astype(np.float32) / 255)[None, None])
    except Exception:
        pass
    mlm2 = ct.models.MLModel(ml_path)
    worst = {"onnx": 0.0, "coreml": 0.0}
    agree = {"onnx": 0, "coreml": 0}
    for x in inputs:
        with torch.no_grad():
            pt = model(torch.from_numpy(x)).numpy()
        on = sess.run(["logits"], {"image": x})[0]
        cm = mlm2.predict({"image": x})["logits"]
        scale = np.abs(pt).max() + 1e-6
        worst["onnx"] = max(worst["onnx"], float(np.abs(pt - on).max() / scale))
        worst["coreml"] = max(worst["coreml"], float(np.abs(pt - cm).max() / scale))
        agree["onnx"] += int(pt.argmax() == on.argmax())
        agree["coreml"] += int(pt.argmax() == cm.argmax())
    print(f"parity (max |diff| / max|logit|): onnx={worst['onnx']:.2e} coreml(fp16)={worst['coreml']:.2e}; "
          f"top1 agreement onnx={agree['onnx']}/{len(inputs)} coreml={agree['coreml']}/{len(inputs)}")
    assert worst["onnx"] < 1e-4, "ONNX parity failed"
    assert worst["coreml"] < 2e-2, "Core ML parity failed"

    # --- optional int8 ONNX (static QDQ, calibrated on synthetic + real val images)
    if args.int8:
        import glob
        from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                              quantize_static)
        from onnxruntime.quantization.shape_inference import quant_pre_process
        vs = sorted(glob.glob(os.path.join(REPO, "ml", "runs", "synthval_t*.npz")))
        z = np.load(vs[0])
        Xa, ya = z["Xa"], z["ya"]
        sel = np.random.default_rng(1).choice(len(ya), min(len(ya), 3000), replace=False)
        cal, ev = sel[:512], sel[512:]

        class Reader(CalibrationDataReader):
            def __init__(self):
                self.it = iter(cal)

            def get_next(self):
                i = next(self.it, None)
                return None if i is None else {"image": (Xa[i].astype(np.float32) / 255)[None, None]}

        pre = onnx_path + ".pre.onnx"
        quant_pre_process(onnx_path, pre)
        q_path = os.path.join(args.out, "gujarati_hw.int8.onnx")
        quantize_static(pre, q_path, Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
        os.remove(pre)
        qs = ort.InferenceSession(q_path, providers=["CPUExecutionProvider"])
        a32 = a8 = 0
        for i in ev:
            x = (Xa[i].astype(np.float32) / 255)[None, None]
            a32 += int(sess.run(["logits"], {"image": x})[0].argmax() == ya[i])
            a8 += int(qs.run(["logits"], {"image": x})[0].argmax() == ya[i])
        print(f"int8 ONNX top1 on {len(ev)} synth-val samples: fp32={a32 / len(ev):.4f} int8={a8 / len(ev):.4f}")
        worst["int8_top1_drop"] = (a32 - a8) / len(ev)

    # --- optional TFLite
    if args.tflite:
        try:
            import ai_edge_torch  # type: ignore
            em = ai_edge_torch.convert(model, (example,))
            em.export(os.path.join(args.out, "gujarati_hw.tflite"))
        except Exception as e:
            print("TFLite export skipped:", e)

    # --- labels + meta
    json.dump(labels, open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    met = ck.get("final", {}).get("metrics") or ck.get("metrics", {})
    final = ck.get("final", {})
    trained_on = ["synthetic: font glyphs -> skeleton strokes -> stroke/image augmentation; families: "
                  + ", ".join(final.get("train_families", []))]
    trained_on += [f"real: {r}" for r in final.get("real_datasets", [])]
    primary = met.get("real_mkp_gujarati_hcr") or met.get("synth_heldout_aug") or {}
    meta = {
        "contract_version": 1, "input_size": SIZE, "box": BOX, "line_width": LINE_WIDTH,
        "num_classes": N, "trained_on": trained_on,
        "val_top1": round(primary.get("top1", float("nan")), 4),
        "val_top5": round(primary.get("top5", float("nan")), 4),
        "val_set": "real_mkp_gujarati_hcr (writers 7-8, held out)" if "real_mkp_gujarati_hcr" in met else "synth_heldout_aug",
        "val_metrics": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in met.items()},
        "synthetic_val_contaminated": final.get("contaminated_synth_val"),
        "heldout_font_families": final.get("heldout_families"),
        "arch": ck.get("arch"), "params": final.get("params"), "train_steps": ck.get("step"),
        "checkpoint": os.path.relpath(os.path.abspath(args.ckpt), REPO),
        "parity": worst,
    }
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for f in ["GujaratiHW.mlpackage", "gujarati_hw.onnx", "gujarati_hw.int8.onnx", "gujarati_hw.tflite",
              "labels.json", "meta.json"]:
        p = os.path.join(args.out, f)
        if os.path.exists(p):
            print(f"{p}: {dir_size(p) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
