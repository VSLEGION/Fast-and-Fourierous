"""Bake the model results for a static (backend-free) build of the web app.

Precomputes, for each preset at its default parameters on the 256 x 101 grid,
the same payload the WebSocket server sends live (truth + per-model predictions +
metrics + OOD), and writes it as JSON into web/public/data/. The static frontend
(VITE_STATIC=1) loads these instead of talking to the server, so the app runs on
GitHub Pages with no Python/GPU backend.

Usage:
    python -m shocklab.eval.bake_static
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from shocklab.data.datasets import load_test
from shocklab.eval.ood import ood_report
from shocklab.physics.solver import NU, x_grid
from shocklab.server.presets import PRESETS, build_u0
from shocklab.server.registry import Registry
from shocklab.server.schemas import field_payload
from shocklab.server.scoring import scorecard
from shocklab.server.truth_cache import TruthCache, _resample_periodic_1d
from shocklab.train.common import REPO_ROOT

NX = 256
NT = 101

# preset id -> default params (matches server/presets.py defaults). "drawn" is
# user-only (no fixed IC), so it is omitted from the static build.
DEFAULTS: dict[str, dict] = {
    "classic": {},
    "shifted": {"s": 0.3},
    "boosted": {"c": 0.4},
    "linear": {"eps": 0.05},
    "two_wave": {"A": 0.6, "B": 0.4, "phi1": 0.0, "phi2": 0.0},
    "n_wave": {"amp": 1.0},
    "gaussian": {"x0": 0.0, "width": 0.15},
    "heldout": {"index": 0},
}


def u0_for(preset: str, params: dict) -> np.ndarray:
    if preset == "heldout":
        test = load_test()
        i = int(params.get("index", 0)) % test["u"].shape[0]
        u0 = test["u"][i, 0, :]
        return _resample_periodic_1d(u0, NX) if u0.shape[0] != NX else u0.astype(float)
    return build_u0(preset, params, NX)


def measure_latency(reg: Registry, lat: dict[str, float]) -> None:
    """One representative inference latency per model (ms), input-independent.

    For the operators we reuse the canonical ``bench_latency.py`` p50 stored in
    metrics.json rather than re-timing here: re-timing single calls is dominated by
    GPU power-state ramp (idle downclock between tiny kernels), which inflates the
    number. PINO shares the FNO architecture (identical forward pass), so it reuses
    FNO's figure when it has no stored latency of its own. The PINN is a small MLP
    eval; we take its warm best-case (min) directly.
    """
    info = reg.info()
    for name in ("fno", "pino"):
        if name in reg.available():
            m = info.get(name, {}).get("metrics", {}).get("latency_256_ms", {})
            if "p50" in m:
                lat[name] = round(float(m["p50"]), 3)
    if "pino" in reg.available() and "pino" not in lat and "fno" in lat:
        lat["pino"] = lat["fno"]  # same architecture as FNO
    if "pinn_classic" in reg.available():
        x = x_grid(NX)
        t = np.linspace(0, 1, NT)
        for _ in range(20):
            reg.predict_pinn("pinn_classic", x, t)
        lat["pinn"] = round(min(reg.predict_pinn("pinn_classic", x, t)[1] for _ in range(60)), 3)


def bake_one(
    reg: Registry, truth_cache: TruthCache, preset: str, params: dict, lat: dict[str, float]
) -> dict:
    x = x_grid(NX)
    t = np.linspace(0, 1, NT)
    u0 = u0_for(preset, params)

    predictions: dict[str, dict] = {}
    fields: dict[str, np.ndarray] = {}
    pinn_status = None

    # data-driven operators (field from one call; ms from the global latency measure)
    for name in ("fno", "pino"):
        if name in reg.available():
            arr, _ = reg.predict_operator(name, u0, NT)
            fields[name] = arr
            predictions[name] = {"field": field_payload(arr), "ms": lat.get(name, 0.0)}

    # PINN: only the classic case has a trained solution
    if preset == "classic" and "pinn_classic" in reg.available():
        arr, _ = reg.predict_pinn("pinn_classic", x, t)
        fields["pinn"] = arr
        predictions["pinn"] = {"field": field_payload(arr), "ms": lat.get("pinn", 0.0)}
    else:
        pinn_status = "RETRAIN_REQUIRED"

    # truth (cached compute)
    tfield, source, _ = truth_cache.get(preset, params, u0, NU, NX, NT)
    truth = {"source": source, "field": field_payload(tfield)}

    # metrics per predicted model, from the same arrays used for the payload
    metrics = {name: scorecard(arr, tfield, x, t, NU) for name, arr in fields.items()}

    level, reasons = ood_report(u0)
    return {
        "ood": {"level": level, "reasons": reasons},
        "truth": truth,
        "predictions": predictions,
        "metrics": metrics,
        "pinnStatus": pinn_status,
    }


def main() -> None:
    out = REPO_ROOT / "web" / "public" / "data"
    out.mkdir(parents=True, exist_ok=True)
    reg = Registry()
    cache = TruthCache()

    # one representative inference latency per model, reused for every preset
    lat: dict[str, float] = {}
    measure_latency(reg, lat)
    print(f"inference latency (ms): {lat}")

    # preset definitions and model metadata for the static frontend
    (out / "presets.json").write_text(json.dumps({"presets": PRESETS}, indent=2))
    (out / "models.json").write_text(json.dumps(reg.info(), indent=2))

    index = []
    for preset, params in DEFAULTS.items():
        print(f"baking {preset} {params} ...")
        payload = bake_one(reg, cache, preset, params, lat)
        (out / f"{preset}.json").write_text(json.dumps(payload))
        index.append(preset)
    (out / "index.json").write_text(json.dumps({"presets": index, "nx": NX, "nt": NT}))
    print(f"\nwrote {len(index)} presets + presets.json + models.json -> {out}")


if __name__ == "__main__":
    main()
