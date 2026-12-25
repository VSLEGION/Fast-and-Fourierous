/// <reference lib="webworker" />
// In-browser compute worker: runs the FNO + PINO forwards, the ground-truth
// (ETDRK4 / symmetry / analytic), OOD and per-model metrics entirely client-side,
// and streams results to the store as the same message shapes the WebSocket server
// sent (ood / prediction / pinn_status / truth / metrics), tagged with the request
// id so stale results are dropped. This replaces the Python backend for the
// deployed, backend-free build. Live PINN training / refine remain backend-only;
// the PINN's one solution (classic case) is served from the baked field.

import { decodeFloat32, encodeFloat32 } from "../api/codec";
import { loadModel, operatorForward, type ModelWeights } from "./fno";
import { scorecard } from "./metrics";
import { oodReport } from "./ood";
import { computeTruth, type TruthBases } from "./truth";
import { createGpuEngine, type GpuEngine } from "./webgpu";

let fno: ModelWeights | null = null;
let pino: ModelWeights | null = null;
let bases: TruthBases | null = null;
let classicPinn: Float64Array | null = null;

// WebGPU acceleration (verified identical to the JS forward to ~2e-7). Built lazily
// on the first simulate for that grid; if WebGPU/an adapter is missing, or an upload
// or a forward misbehaves, we null it out and fall back to the pure-JS operatorForward.
let gpu: GpuEngine | null = null;
let gpuTried = false;
let engNx = 0, engNt = 0;
let accel = false; // whether the last forward actually used the GPU

async function ensureGpu(nx: number, nt: number) {
  if (gpuTried) return;
  gpuTried = true;
  try {
    const e = await createGpuEngine(nx, nt, fno!.modesX, fno!.modesT, fno!.width, fno!.nLayers, fno!.tPadFrac);
    if (!e) return;
    e.uploadModel("fno", fno!);
    e.uploadModel("pino", pino!);
    gpu = e; engNx = nx; engNt = nt;
  } catch {
    gpu = null;
  }
}

function sane(field: Float64Array): boolean {
  let mx = 0;
  for (let i = 0; i < field.length; i++) {
    const a = Math.abs(field[i]);
    if (!Number.isFinite(a)) return false;
    if (a > mx) mx = a;
  }
  return mx < 100; // the solution is O(1); a wildly off field means a bad GPU path
}

async function forward(name: "fno" | "pino", w: ModelWeights, u0: Float64Array, nx: number, nt: number): Promise<Float64Array> {
  if (gpu && nx === engNx && nt === engNt) {
    try {
      const out = await gpu.forward(name, u0, nt);
      if (sane(out)) { accel = true; return out; }
    } catch { /* fall through to JS */ }
    gpu = null; // disable for the rest of the session on failure
  }
  accel = false;
  return operatorForward(w, u0, nt);
}

const ctx = self as unknown as Worker;

function payload(field: Float64Array, nx: number, nt: number) {
  return { b64: encodeFloat32(Float32Array.from(field)), nx, nt };
}
function decodeBaked(fp: { b64: string }): Float64Array {
  return Float64Array.from(decodeFloat32(fp.b64));
}

ctx.onmessage = async (e: MessageEvent) => {
  const msg = e.data;

  if (msg.type === "init") {
    const base = msg.base || "/";
    const [f, p, classic, heldout] = await Promise.all([
      loadModel(`${base}weights/fno.bin`, `${base}weights/fno.json`),
      loadModel(`${base}weights/pino.bin`, `${base}weights/pino.json`),
      fetch(`${base}data/classic.json`).then((r) => r.json()),
      fetch(`${base}data/heldout.json`).then((r) => r.json()),
    ]);
    fno = f;
    pino = p;
    bases = { classic: decodeBaked(classic.truth.field), heldout: decodeBaked(heldout.truth.field) };
    classicPinn = classic.predictions?.pinn ? decodeBaked(classic.predictions.pinn.field) : null;
    ctx.postMessage({ type: "ready" });
    return;
  }

  if (msg.type === "simulate") {
    const { id, nu, nx, nt, preset, params } = msg;
    let u0 = Float64Array.from(msg.u0 as ArrayLike<number>);
    if (preset === "heldout" && bases) u0 = Float64Array.from(bases.heldout.subarray(0, nx));

    ctx.postMessage({ type: "ood", id, ...oodReport(u0) });

    const t = new Float64Array(nt);
    for (let i = 0; i < nt; i++) t[i] = i / (nt - 1);

    await ensureGpu(nx, nt);

    let t0 = performance.now();
    const fnoField = await forward("fno", fno!, u0, nx, nt);
    ctx.postMessage({ type: "prediction", id, model: "fno", field: payload(fnoField, nx, nt), ms: performance.now() - t0, accel });

    t0 = performance.now();
    const pinoField = await forward("pino", pino!, u0, nx, nt);
    ctx.postMessage({ type: "prediction", id, model: "pino", field: payload(pinoField, nx, nt), ms: performance.now() - t0, accel });

    let pinnField: Float64Array | null = null;
    if (preset === "classic" && classicPinn) {
      pinnField = classicPinn;
      ctx.postMessage({ type: "prediction", id, model: "pinn", field: payload(pinnField, nx, nt), ms: 0 });
      ctx.postMessage({ type: "pinn_status", id, status: null });
    } else {
      ctx.postMessage({ type: "pinn_status", id, status: "RETRAIN_REQUIRED" });
    }

    t0 = performance.now();
    const truth = computeTruth(preset, params || {}, u0, nu, nx, nt, bases!);
    ctx.postMessage({ type: "truth", id, source: truth.source, field: payload(truth.field, nx, nt), ms: performance.now() - t0 });

    const per_model: Record<string, ReturnType<typeof scorecard>> = {
      fno: scorecard(fnoField, truth.field, nt, nx, t, nu),
      pino: scorecard(pinoField, truth.field, nt, nx, t, nu),
    };
    if (pinnField) per_model.pinn = scorecard(pinnField, truth.field, nt, nx, t, nu);
    ctx.postMessage({ type: "metrics", id, per_model });
  }
};
