// Per-model metrics vs truth, ported from shocklab/{eval/metrics,physics/invariants,
// server/scoring}.py. Fields are (nt, nx) row-major on the periodic grid
// x_j = -1 + 2j/nx. Spatial derivatives are spectral; u_t is a 2nd-order finite
// difference in t (one-sided at the ends), matching numpy.gradient(edge_order=2).

import { rfft1d, irfft1d } from "./fft";

export const T_B = 1.0 / Math.PI; // breaking time for the classic case

export interface Scorecard {
  rel_l2: number;
  linf: number;
  shock_dx: number;
  residual: number;
  residual_rms: number;
  mass_drift: number;
  energy_increase: number;
  energy_ok: boolean;
}

function xGrid(nx: number): Float64Array {
  const x = new Float64Array(nx);
  for (let j = 0; j < nx; j++) x[j] = -1 + (2 * j) / nx;
  return x;
}

/** d^order/dx^order of each time row of a (nt,nx) field, computed spectrally. */
function spectralDerivX(U: Float64Array, nt: number, nx: number, order: 1 | 2): Float64Array {
  const nf = (nx >> 1) + 1;
  const out = new Float64Array(nt * nx);
  const row = new Float64Array(nx);
  for (let i = 0; i < nt; i++) {
    for (let j = 0; j < nx; j++) row[j] = U[i * nx + j];
    const { re, im } = rfft1d(row);
    for (let kk = 0; kk < nf; kk++) {
      const k = Math.PI * kk;
      if (order === 1) {
        const r = -im[kk] * k;
        const m = re[kk] * k;
        re[kk] = r;
        im[kk] = m;
      } else {
        const k2 = k * k;
        re[kk] = -k2 * re[kk];
        im[kk] = -k2 * im[kk];
      }
    }
    const back = irfft1d(re, im, nx);
    for (let j = 0; j < nx; j++) out[i * nx + j] = back[j];
  }
  return out;
}

/** d/dt of a (nt,nx) field along t (uniform spacing), numpy.gradient edge_order=2. */
function gradientT(U: Float64Array, nt: number, nx: number, t: Float64Array): Float64Array {
  const out = new Float64Array(nt * nx);
  const h = t[1] - t[0];
  for (let j = 0; j < nx; j++) {
    for (let i = 0; i < nt; i++) {
      let d: number;
      if (i === 0) d = (-3 * U[0 * nx + j] + 4 * U[1 * nx + j] - U[2 * nx + j]) / (2 * h);
      else if (i === nt - 1)
        d = (3 * U[(nt - 1) * nx + j] - 4 * U[(nt - 2) * nx + j] + U[(nt - 3) * nx + j]) / (2 * h);
      else d = (U[(i + 1) * nx + j] - U[(i - 1) * nx + j]) / (2 * h);
      out[i * nx + j] = d;
    }
  }
  return out;
}

function pdeResidualRms(U: Float64Array, nt: number, nx: number, t: Float64Array, nu: number): number {
  const ux = spectralDerivX(U, nt, nx, 1);
  const uxx = spectralDerivX(U, nt, nx, 2);
  const ut = gradientT(U, nt, nx, t);
  let s = 0;
  const n = nt * nx;
  for (let i = 0; i < n; i++) {
    const r = ut[i] + U[i] * ux[i] - nu * uxx[i];
    s += r * r;
  }
  return Math.sqrt(s / n);
}

function relL2(pred: Float64Array, truth: Float64Array): number {
  let e = 0, n = 0;
  for (let i = 0; i < pred.length; i++) {
    const d = pred[i] - truth[i];
    e += d * d;
    n += truth[i] * truth[i];
  }
  return Math.sqrt(e) / Math.sqrt(n);
}

function linf(pred: Float64Array, truth: Float64Array): number {
  let m = 0;
  for (let i = 0; i < pred.length; i++) m = Math.max(m, Math.abs(pred[i] - truth[i]));
  return m;
}

/** x-location of steepest |gradient| in a row (finite-diff), with parabolic sub-grid refine. */
function shockXRow(field: Float64Array, off: number, nx: number, x: Float64Array): number {
  const dx = x[1] - x[0];
  const g = new Float64Array(nx);
  for (let j = 0; j < nx; j++) {
    let d: number;
    if (j === 0) d = (field[off + 1] - field[off]) / dx;
    else if (j === nx - 1) d = (field[off + nx - 1] - field[off + nx - 2]) / dx;
    else d = (field[off + j + 1] - field[off + j - 1]) / (2 * dx);
    g[j] = Math.abs(d);
  }
  let i = 0;
  for (let j = 1; j < nx; j++) if (g[j] > g[i]) i = j;
  if (i > 0 && i < nx - 1) {
    const ym1 = g[i - 1], y0 = g[i], yp1 = g[i + 1];
    const denom = ym1 - 2 * y0 + yp1;
    let delta = denom !== 0 ? (0.5 * (ym1 - yp1)) / denom : 0;
    delta = Math.max(-1, Math.min(1, delta));
    return x[i] + delta * dx;
  }
  return x[i];
}

function shockPositionError(
  pred: Float64Array,
  truth: Float64Array,
  x: Float64Array,
  nt: number,
  nx: number,
  t: Float64Array,
): number {
  let sum = 0;
  let count = 0;
  for (let i = 0; i < nt; i++) {
    if (t[i] <= T_B) continue;
    const sp = shockXRow(pred, i * nx, nx, x);
    const st = shockXRow(truth, i * nx, nx, x);
    sum += Math.abs(sp - st);
    count++;
  }
  return count > 0 ? sum / count : NaN;
}

export function scorecard(
  pred: Float64Array,
  truth: Float64Array,
  nt: number,
  nx: number,
  t: Float64Array,
  nu: number,
): Scorecard {
  const x = xGrid(nx);
  const rp = pdeResidualRms(pred, nt, nx, t, nu);
  const rt = pdeResidualRms(truth, nt, nx, t, nu);
  // mass + energy drift of the prediction
  let energyInc = 0;
  let prevE = 0;
  let massRef = 0;
  let massDrift = 0;
  for (let i = 0; i < nt; i++) {
    let m = 0, e = 0;
    for (let j = 0; j < nx; j++) {
      const v = pred[i * nx + j];
      m += v;
      e += v * v;
    }
    m *= 2 / nx;
    e *= 0.5 * (2 / nx);
    if (i === 0) massRef = m;
    massDrift = Math.max(massDrift, Math.abs(m - massRef));
    if (i > 0) energyInc = Math.max(energyInc, e - prevE);
    prevE = e;
  }
  return {
    rel_l2: relL2(pred, truth),
    linf: linf(pred, truth),
    shock_dx: shockPositionError(pred, truth, x, nt, nx, t),
    residual: rt > 0 ? rp / rt : rp,
    residual_rms: rp,
    mass_drift: massDrift,
    energy_increase: energyInc,
    energy_ok: energyInc < 1e-3,
  };
}
