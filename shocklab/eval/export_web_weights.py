"""Pack trained model weights for the in-browser engine (web/public/weights/).

Each operator (FNO, PINO) is written as:
  <name>.bin  - every state_dict tensor as little-endian float16, complex split
                into ``:real`` / ``:imag`` blocks, concatenated in manifest order.
  <name>.json - {dtype, meta:{modes_x,modes_t,width,n_layers,t_pad_frac}, tensors:[...]}

The TS loader (web/src/engine/fno.ts) decodes fp16 -> float32 and slices tensors by
name. fp16 roughly halves the download (~129 MB fp32 -> ~65 MB) at negligible
accuracy cost for this demo; parity is checked in the browser against the baked
classic field.

Usage: python -m shocklab.eval.export_web_weights
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from shocklab.server.registry import CKPT_DIR, Registry
from shocklab.train.common import REPO_ROOT

OUT = REPO_ROOT / "web" / "public" / "weights"


def pack_operator(reg: Registry, name: str) -> None:
    model = reg.model(name)
    sd = model.state_dict()
    cfg = yaml.safe_load((CKPT_DIR / name / "config.yaml").read_text())

    blobs: list[bytes] = []
    tensors = []
    offset = 0

    def add(tname: str, arr: np.ndarray) -> None:
        nonlocal offset
        a = np.ascontiguousarray(arr, dtype=np.float16)
        blobs.append(a.tobytes())
        tensors.append({"name": tname, "shape": list(arr.shape), "offset": offset, "count": int(a.size)})
        offset += a.size

    for key, t in sd.items():
        t = t.cpu()
        if torch.is_complex(t):
            add(key + ":real", t.real.numpy())
            add(key + ":imag", t.imag.numpy())
        else:
            add(key, t.numpy())

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.bin").write_bytes(b"".join(blobs))
    manifest = {
        "dtype": "float16",
        "meta": {
            "modes_x": cfg["modes_x"],
            "modes_t": cfg["modes_t"],
            "width": cfg["width"],
            "n_layers": cfg["n_layers"],
            "t_pad_frac": cfg["t_pad_frac"],
        },
        "tensors": tensors,
    }
    (OUT / f"{name}.json").write_text(json.dumps(manifest))
    print(f"{name}: {len(tensors)} tensors, {offset * 2 / 1e6:.1f} MB fp16")


def main() -> None:
    reg = Registry(device=torch.device("cpu"))
    for name in ("fno", "pino"):
        if name in reg.available():
            pack_operator(reg, name)


if __name__ == "__main__":
    main()
