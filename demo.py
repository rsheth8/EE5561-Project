"""Standalone inference demo: one checkpoint file + one raw Kalantari scene folder.

    python demo.py --checkpoint weights/M3_s5561.pt --scene /path/to/Test/PAPER/PeopleTalking --out demo_out

Needs no training-run directory, cache or flow cache: it reads the three 16-bit TIFFs and
exposure.txt, computes DIS alignment and reliability cues exactly like training
(hdr.alignment.align_scene), runs the network on the full image, and writes
  <out>/<scene>_<variant>.hdr   float32 radiance prediction (Radiance HDR)
  <out>/<scene>_<variant>.npy   same, as a NumPy array (use this for metrics)
  <out>/<scene>_<variant>.png   display image, round(255 * mu_law(clip(H, 0, 1))), mu = 5000
  <out>/<scene>_<variant>.json  timing, variant, checkpoint sha256 and, if HDRImg.hdr exists, metrics
The variant (M0, M1, M1C, M2, M3, M3E, M3F) is read from the checkpoint's saved config.
Runs on a CUDA GPU if available, otherwise on CPU (slow: about a minute per scene).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from hdr.alignment import align_scene
from hdr.display import to_uint8
from hdr.io import load_scene_raw, pairing_means, read_exposures, read_ldr_raw, tif_files, write_hdr
from hdr.metrics import all_metrics
from hdr.model import build_model
from hdr.train import predict_full


class RawScene:
    """Same arrays as hdr.data.SceneArrays.full(), built directly from a raw scene folder."""

    def __init__(self, folder: Path):
        if (folder / "HDRImg.hdr").exists():
            s = load_scene_raw(folder)
        else:  # inputs only: same reading and pairing check, no target
            ldr_raw = np.stack([read_ldr_raw(p) for p in tif_files(folder)])
            e = read_exposures(folder / "exposure.txt")
            means, _ = pairing_means(ldr_raw.astype(np.float32) / np.iinfo(ldr_raw.dtype).max)
            s = {"ldr_raw": ldr_raw, "t": 2.0 ** e, "hdr": None,
                 "pairing_ok": bool(len(e) == 3 and np.all(np.diff(e) > 0) and np.all(np.diff(means) > 0))}
        if not s["pairing_ok"]:
            raise RuntimeError(f"TIFF/exposure pairing check failed for {folder}")
        self.ldr_hwc = s["ldr_raw"].astype(np.float32) / np.float32(np.iinfo(s["ldr_raw"].dtype).max)
        self.t = s["t"].astype(np.float32)
        self.target = s.get("hdr")
        cv2.setNumThreads(1)  # same setting as the training flow cache
        a = align_scene(self.ldr_hwc, self.t)
        self.lw = np.ascontiguousarray(a["Lw"].transpose(0, 3, 1, 2)).astype(np.float32)
        q_ref = a["q_ref"].astype(np.float32)
        self.cues = np.ascontiguousarray(np.stack([np.stack([q_ref, a["q_w"][k], a["v"][k].astype(np.float32), a["r"][k]])
                                                   for k in range(2)])).astype(np.float32)

    def full(self) -> dict:
        tgt = np.zeros((3,) + self.ldr_hwc.shape[1:3], np.float32) if self.target is None else \
            np.ascontiguousarray(self.target.transpose(2, 0, 1)).astype(np.float32)
        return {"ldr": np.ascontiguousarray(self.ldr_hwc.transpose(0, 3, 1, 2)), "target": tgt, "lw": self.lw, "cues": self.cues}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="a .pt file saved by hdr/train.py")
    ap.add_argument("--scene", required=True, help="folder with 3 TIFFs + exposure.txt (+ optional HDRImg.hdr)")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    args = ap.parse_args()
    dev = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    ck_path = Path(args.checkpoint)
    ck_sha = hashlib.sha256(ck_path.read_bytes()).hexdigest()
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    variant = ck["config"]["variant"].upper()
    model = build_model(variant)
    model.load_state_dict(ck["model"], strict=True)
    model = model.to(dev).eval()

    t0 = time.time()
    scene = RawScene(Path(args.scene))
    t_align = time.time() - t0
    t1 = time.time()
    pred, _ = predict_full(model, variant, scene, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_net = time.time() - t1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(args.scene).name}_{variant}"
    np.save(out / f"{stem}.npy", pred.astype(np.float32))
    write_hdr(out / f"{stem}.hdr", pred)
    cv2.imwrite(str(out / f"{stem}.png"), to_uint8(pred)[..., ::-1])
    info = {"scene": str(args.scene), "variant": variant, "checkpoint": str(ck_path), "checkpoint_sha256": ck_sha,
            "checkpoint_step": ck.get("step"), "seed": ck["config"].get("seed"), "device": str(dev),
            "alignment_s": round(t_align, 3), "network_s": round(t_net, 3)}
    if scene.target is not None:
        info["metrics_vs_HDRImg"] = all_metrics(pred, scene.target.astype(np.float32))
    (out / f"{stem}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
