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

let fno: ModelWeights | null = null;
let pino: ModelWeights | null = null;
let bases: TruthBases | null = null;
let classicPinn: Float64Array | null = null;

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

    let t0 = performance.now();
    const fnoField = operatorForward(fno!, u0, nt);
    ctx.postMessage({ type: "prediction", id, model: "fno", field: payload(fnoField, nx, nt), ms: performance.now() - t0 });

    t0 = performance.now();
    const pinoField = operatorForward(pino!, u0, nt);
    ctx.postMessage({ type: "prediction", id, model: "pino", field: payload(pinoField, nx, nt), ms: performance.now() - t0 });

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
