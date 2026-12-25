# Shock Lab

### Burgers' shocks, from a PINN to an FNO to a PINO

**[▶ Live demo](https://vslegion.github.io/Fast-and-Fourierous/)** &nbsp;·&nbsp; runs fully in the browser (WebGPU-accelerated), no install required.

An interactive, presentation-grade study of three neural approaches to the **same**
PDE, viscous Burgers' equation on a periodic domain. You pick or draw an initial
condition whose true answer is known; a Physics-Informed Neural Network (PINN), a
Fourier Neural Operator (FNO) and a Physics-Informed Neural Operator (PINO) each
predict in real time, and the interface makes their differences explicit: accuracy
at the shock, physics consistency, speed, resolution invariance, and
out-of-distribution behaviour.

![Shock Lab](assets/teaser.png)

$$u_t + u\,u_x = \nu\,u_{xx}, \qquad x \in [-1, 1)\ \text{periodic}, \quad t \in [0, 1], \quad \nu = \tfrac{0.01}{\pi}$$

| Model | What it does | The point |
|---|---|---|
| **PINN** | learns *one* solution from the physics alone (no data) | sharp at the shock, but slow and single-use |
| **FNO**  | learns the *solution operator*: any IC → full evolution in ~ms | fast, resolution-invariant, needs data |
| **PINO** | an FNO also trained on the PINN's physics loss | lower physics residual; refine-able on new inputs |

---

## Getting started

### Requirements

- **Python** 3.11+ (tested on 3.13)
- **PyTorch** with CUDA, installed for your driver (the `cu128` wheel; see `scripts/setup.ps1` and [pytorch.org/get-started](https://pytorch.org/get-started/locally/))
- **Node** 20+ (for the frontend)
- Tested on Windows 11 + NVIDIA **RTX 5070 Ti** (`torch 2.11.0+cu128`). A GPU is recommended for training; the live demo needs only a WebGPU browser.

### Installation

```powershell
# 1. clone
git clone https://github.com/VSLEGION/Fast-and-Fourierous.git
cd Fast-and-Fourierous

# 2. one-shot setup: venv + Python deps + PyTorch (cu128) + npm install
.\scripts\setup.ps1
```

Or manually:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt       # then install torch for your CUDA version
cd web; npm install; cd ..
```

## Data

The dataset is generated locally (no external download) and matches the data
contract in `shocklab/data/`:

```powershell
python -m shocklab.data.generate --out data
```

This writes three files: `burgers_train.npz` (1000×51×256), `burgers_test.npz`
(200×51×1024, held out), and `burgers_classic.npz` (the `−sin(πx)` reference).
Initial conditions are a zero-mean Gaussian random field; the classic case is
in-distribution. Ground truth is a pseudo-spectral ETDRK4 solver, verified against
the Cole–Hopf exact solution.

## Training and evaluation

```powershell
python -m shocklab.train.pinn --config configs/pinn_classic.yaml
python -m shocklab.train.fno  --config configs/fno.yaml
python -m shocklab.train.pino --config configs/pino.yaml
```

Each run writes to `checkpoints/<model>/` with its weights, resolved config,
`train_log.csv`, and a `metrics.json` carrying the measured results, git hash, GPU
name and timings. Configs for every experiment live in `configs/`.

## Results

Every number is produced by code and stored in `checkpoints/<model>/metrics.json`;
none is hand-typed. Measured on an RTX 5070 Ti (`torch 2.11.0+cu128`):

| | PINN (classic) | FNO | PINO |
|---|---|---|---|
| test rel L2 | **4.8e-4** (classic) | **0.54 %** @256 | 1.0 % @256 |
| zero-shot @1024 | – | **0.54 %** (ratio 0.998) | 1.0 % |
| PDE residual vs FNO | – | 1× (6.7× floor) | **5× lower** (1.3× floor) |
| inference | ~ms | **p50 3 ms** / p95 3.5 ms | 3–4 ms |
| train time | 22 min (fast 64 s) | 31 min | 110 min |

- **Solver vs exact (Cole–Hopf), N = 2048:** rel L2 ≤ 1.4e-10.
- **FNO translation-equivariance:** a shifted input gives a shifted output to float tolerance (no `x` input channel).
- **PINO "Refine with physics"** on out-of-distribution presets: boosted 84 % → 16 %, linear limit 0.45 % → 0.07 %.

## Running the demo

```powershell
.\scripts\run_demo.ps1      # build frontend + serve the full app at http://localhost:8000
```

`run_demo.ps1` builds the frontend into `web/dist` and starts the FastAPI server,
which serves the UI, REST API and WebSocket **from one origin, fully offline** (no
CDN fonts or scripts at runtime). For development with hot reload: run
`python -m shocklab.server`, and in another shell `cd web; npm run dev` (proxies to
`:8000`).

Open the app, press **Present ▸**, and step the story with **← / →**:

1. **Classic shock** `u₀ = −sin(πx)`: all three models vs the exact answer.
2. **PINN**: learned one solution from physics; razor-sharp at the shock.
3. **FNO**: maps any IC to the full field in ~3 ms.
4. **Draw / Gaussian pulse**: a new IC, solved instantly.
5. **Shift**: the FNO is *exactly* translation-equivariant.
6. **Boost** (nonzero mean): out of distribution; the operator struggles.
7. **Refine with physics**: no data, just the PDE residual; the shock snaps into place.
8. **Cost**: train once, query forever vs retrain-every-time.

**Shortcuts:** `1–9` presets · `Space` play/pause · `R` refine · `T` train PINN ·
`D` theme · `E` export PNG · `←/→` story · `Esc` exit.

## Repository layout

```
shocklab/
  physics/   solver (ETDRK4), exact (Cole–Hopf), ic (GRF + presets), invariants
  data/      generate (CLI), datasets (splits)
  models/    pinn, fno (SpectralConv2d / FNO2d), physics_loss, layers
  train/     pinn, fno, pino (+ refine), common (seeds / ckpt / timers)
  eval/      metrics, benchmark (latency), ood
  server/    app (FastAPI), ws (protocol), registry, truth_cache, presets, scoring, schemas
web/         Vite + React + TypeScript + WebGL2 / WebGPU frontend
configs/     pinn_classic, pinn_fast, fno, pino
tests/       test_physics, test_models, test_metrics, test_api, test_smoke
01..04_*.ipynb   step-by-step notebooks (import shocklab)
assets/      figures
```

## Development

```powershell
pytest -q                               # Python tests
ruff check .; ruff format .             # lint + format
cd web; npm run lint; npm run typecheck # frontend checks
python scripts/bench_latency.py         # p50/p95 inference per model
```

## Citation

If you find this useful, you can cite it as:

```bibtex
@software{shocklab2026,
  author = {VSLEGION},
  title  = {Shock Lab: Burgers' shocks from a PINN to an FNO to a PINO},
  year   = {2026},
  url    = {https://github.com/VSLEGION/Fast-and-Fourierous},
  note   = {Live demo: https://vslegion.github.io/Fast-and-Fourierous/}
}
```

## References

- M. Raissi, P. Perdikaris & G. E. Karniadakis, *Physics-informed neural networks*, J. Comput. Phys. **378** (2019).
- Z. Li et al., *Fourier Neural Operator for Parametric PDEs*, ICLR 2021.
- Z. Li et al., *Physics-Informed Neural Operator for Learning PDEs*, 2021.
- S. M. Cox & P. C. Matthews (2002); A.-K. Kassam & L. N. Trefethen (2005): the ETDRK4 reference solver.

## License

Released under the [Apache License 2.0](LICENSE).

---

*The visual style is inspired by PhysicsX's published design language; it uses none
of their name, logo, fonts, or images.*
