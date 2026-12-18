// Ground-truth for an initial condition, ported from the verified Python
// (shocklab/physics/{solver,invariants}.py, server/truth_cache.py). Sources:
//   EXACT     classic -sin(πx): the baked Cole-Hopf field (too slow to quadrature live)
//   SYMMETRY  shifted/boosted: exact spectral transforms of the baked classic field
//   ANALYTIC  linear limit  eps·e^{-νπ²t}·sin(πx)
//   HELD-OUT  a baked test-set sample
//   SOLVER    ETDRK4 pseudo-spectral, for two-wave / n-wave / gaussian / drawn / ν≠ν0
//
// The models were trained at ν0 = 0.01/π; a changed ν is honored for the truth
// (ANALYTIC/SOLVER generalize), but the baked EXACT/SYMMETRY/HELD-OUT bases are
// only valid at ν0, so ν≠ν0 routes those through the solver.

import { irfft1d, rfft1d } from "./fft";

export const NU = 0.01 / Math.PI;
const SOLVER_CAP = 1024; // browser cap on solver resolution (server caps 8192)

export interface TruthResult {
  field: Float64Array; // (nt, nx) row-major
  source: "EXACT" | "SYMMETRY" | "ANALYTIC" | "HELD-OUT" | "SOLVER";
}

export interface TruthBases {
  classic: Float64Array; // baked exact classic field (nt, nx) at ν0
  heldout: Float64Array; // baked held-out sample (nt, nx)
}

function xGrid(nx: number): Float64Array {
  const x = new Float64Array(nx);
  for (let j = 0; j < nx; j++) x[j] = -1 + (2 * j) / nx;
  return x;
}

/** v(x) = u(x - s) per time row, via a spectral phase (exact for band-limited fields). */
export function translateField(field: Float64Array, nt: number, nx: number, s: number): Float64Array {
  const nf = (nx >> 1) + 1;
  const out = new Float64Array(nt * nx);
  const row = new Float64Array(nx);
  for (let i = 0; i < nt; i++) {
    for (let j = 0; j < nx; j++) row[j] = field[i * nx + j];
    const { re, im } = rfft1d(row);
    for (let kk = 0; kk < nf; kk++) {
      const k = Math.PI * kk;
      const c = Math.cos(k * s);
      const sn = Math.sin(k * s);
      // multiply by exp(-i k s)
      const r = re[kk] * c + im[kk] * sn;
      const im2 = -re[kk] * sn + im[kk] * c;
      re[kk] = r;
      im[kk] = im2;
    }
    const back = irfft1d(re, im, nx);
    for (let j = 0; j < nx; j++) out[i * nx + j] = back[j];
  }
  return out;
}

/** Galilean boost: V(x,t) = U(x - c·t, t) + c (maps IC u0 to u0 + c). */
export function galileanBoost(
  field: Float64Array,
  nt: number,
  nx: number,
  t: Float64Array,
  c: number,
): Float64Array {
  const out = new Float64Array(nt * nx);
  const row = new Float64Array(nx);
  const nf = (nx >> 1) + 1;
  for (let i = 0; i < nt; i++) {
    for (let j = 0; j < nx; j++) row[j] = field[i * nx + j];
    const { re, im } = rfft1d(row);
    const s = c * t[i];
    for (let kk = 0; kk < nf; kk++) {
      const k = Math.PI * kk;
      const cs = Math.cos(k * s);
      const sn = Math.sin(k * s);
      const r = re[kk] * cs + im[kk] * sn;
      const im2 = -re[kk] * sn + im[kk] * cs;
      re[kk] = r;
      im[kk] = im2;
    }
    const back = irfft1d(re, im, nx);
    for (let j = 0; j < nx; j++) out[i * nx + j] = back[j] + c;
  }
  return out;
}

/** Linear (small-amplitude) limit: u ≈ eps·e^{-νπ²t}·sin(πx). */
export function linearAnalytic(nx: number, nt: number, nu: number, eps: number): Float64Array {
  const x = xGrid(nx);
  const out = new Float64Array(nt * nx);
  for (let i = 0; i < nt; i++) {
    const ti = i / (nt - 1);
    const decay = eps * Math.exp(-nu * Math.PI * Math.PI * ti);
    for (let j = 0; j < nx; j++) out[i * nx + j] = decay * Math.sin(Math.PI * x[j]);
  }
  return out;
}

/** Spectral resample of a periodic band-limited signal from len(u0) to N points. */
function resamplePeriodic1d(u0: Float64Array, N: number): Float64Array {
  const n = u0.length;
  if (N === n) return Float64Array.from(u0);
  const { re, im } = rfft1d(u0);
  const nfN = (N >> 1) + 1;
  const outRe = new Float64Array(nfN);
  const outIm = new Float64Array(nfN);
  const m = Math.min(re.length, nfN);
  const scale = N / n;
  for (let i = 0; i < m; i++) {
    outRe[i] = re[i] * scale;
    outIm[i] = im[i] * scale;
  }
  return irfft1d(outRe, outIm, N);
}

function solveResolution(nx: number, nu: number): number {
  const target = Math.max(4 / nu, nx, 256);
  const N = 1 << Math.ceil(Math.log2(target));
  return Math.min(N, SOLVER_CAP);
}

function pickDt(N: number, nt: number): number {
  const kmax = Math.PI * Math.floor((2 * Math.floor(N / 2)) / 3);
  const dtCfl = 0.9 / (1.2 * kmax);
  const m = nt - 1;
  const steps = Math.ceil(1 / dtCfl / m) * m;
  return 1 / steps;
}

// ---- ETDRK4 (Cox-Matthews; Kassam-Trefethen contour coefficients, M=32) ----
type C = [number, number];
const cmul = (a: C, b: C): C => [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
const cadd = (a: C, b: C): C => [a[0] + b[0], a[1] + b[1]];
const csub = (a: C, b: C): C => [a[0] - b[0], a[1] - b[1]];
const cdiv = (a: C, b: C): C => {
  const d = b[0] * b[0] + b[1] * b[1];
  return [(a[0] * b[0] + a[1] * b[1]) / d, (a[1] * b[0] - a[0] * b[1]) / d];
};
const cexp = (a: C): C => {
  const e = Math.exp(a[0]);
  return [e * Math.cos(a[1]), e * Math.sin(a[1])];
};

interface Coeffs {
  nf: number;
  E: Float64Array;
  E2: Float64Array;
  Q: Float64Array;
  f1: Float64Array;
  f2: Float64Array;
  f3: Float64Array;
  gk: Float64Array; // imaginary part of -0.5i·k·dealias
}
const coeffCache = new Map<string, Coeffs>();

function getCoeffs(N: number, nu: number, dt: number): Coeffs {
  const key = `${N}|${nu}|${dt}`;
  const hit = coeffCache.get(key);
  if (hit) return hit;
  const nf = (N >> 1) + 1;
  const E = new Float64Array(nf);
  const E2 = new Float64Array(nf);
  const Q = new Float64Array(nf);
  const f1 = new Float64Array(nf);
  const f2 = new Float64Array(nf);
  const f3 = new Float64Array(nf);
  const gk = new Float64Array(nf);
  const M = 32;
  const dealiasCut = Math.floor((2 * Math.floor(N / 2)) / 3);
  for (let i = 0; i < nf; i++) {
    const k = Math.PI * i;
    const Lk = -nu * k * k;
    E[i] = Math.exp(dt * Lk);
    E2[i] = Math.exp((dt * Lk) / 2);
    gk[i] = i < dealiasCut ? -0.5 * k : 0;
    let qs = 0, f1s = 0, f2s = 0, f3s = 0;
    for (let j = 0; j < M; j++) {
      const ang = (Math.PI * (j + 0.5)) / M;
      const LR: C = [dt * Lk + Math.cos(ang), Math.sin(ang)];
      const eLR = cexp(LR);
      const eLR2 = cexp([LR[0] / 2, LR[1] / 2]);
      const LR2 = cmul(LR, LR);
      const LR3 = cmul(LR2, LR);
      qs += cdiv(csub(eLR2, [1, 0]), LR)[0];
      // (-4 - LR + eLR(4 - 3LR + LR^2)) / LR^3
      const t1 = cadd(csub([4, 0], cmul([3, 0], LR)), LR2);
      f1s += cdiv(cadd(csub([-4, 0], LR), cmul(eLR, t1)), LR3)[0];
      // (2 + LR + eLR(-2 + LR)) / LR^3
      f2s += cdiv(cadd(cadd([2, 0], LR), cmul(eLR, csub(LR, [2, 0]))), LR3)[0];
      // (-4 - 3LR - LR^2 + eLR(4 - LR)) / LR^3
      const t3 = csub(csub(csub([-4, 0], cmul([3, 0], LR)), LR2), [0, 0]);
      f3s += cdiv(cadd(t3, cmul(eLR, csub([4, 0], LR))), LR3)[0];
    }
    Q[i] = (dt * qs) / M;
    f1[i] = (dt * f1s) / M;
    f2[i] = (dt * f2s) / M;
    f3[i] = (dt * f3s) / M;
  }
  const c = { nf, E, E2, Q, f1, f2, f3, gk };
  coeffCache.set(key, c);
  return c;
}

/** ETDRK4 solve of u_t + u u_x = ν u_xx on periodic [-1,1). Returns (nOut, N) row-major. */
export function etdrk4(u0N: Float64Array, nu: number, nOut: number, dt: number): Float64Array {
  const N = u0N.length;
  const co = getCoeffs(N, nu, dt);
  const nf = co.nf;
  const steps = Math.round(1 / dt);
  const every = Math.round(steps / (nOut - 1));

  const nonlinear = (re: Float64Array, im: Float64Array): [Float64Array, Float64Array] => {
    const u = irfft1d(re, im, N);
    for (let j = 0; j < N; j++) u[j] = u[j] * u[j];
    const sp = rfft1d(u);
    const outRe = new Float64Array(nf);
    const outIm = new Float64Array(nf);
    for (let i = 0; i < nf; i++) {
      outRe[i] = -co.gk[i] * sp.im[i];
      outIm[i] = co.gk[i] * sp.re[i];
    }
    return [outRe, outIm];
  };

  let vhr = new Float64Array(nf);
  let vhi = new Float64Array(nf);
  {
    const sp = rfft1d(u0N);
    vhr.set(sp.re);
    vhi.set(sp.im);
  }
  const out = new Float64Array(nOut * N);
  out.set(u0N, 0);
  let stored = 1;
  const { E, E2, Q, f1, f2, f3 } = co;
  for (let s = 1; s <= steps; s++) {
    const [Nvr, Nvi] = nonlinear(vhr, vhi);
    const ar = new Float64Array(nf), ai = new Float64Array(nf);
    for (let i = 0; i < nf; i++) { ar[i] = E2[i] * vhr[i] + Q[i] * Nvr[i]; ai[i] = E2[i] * vhi[i] + Q[i] * Nvi[i]; }
    const [Nar, Nai] = nonlinear(ar, ai);
    const br = new Float64Array(nf), bi = new Float64Array(nf);
    for (let i = 0; i < nf; i++) { br[i] = E2[i] * vhr[i] + Q[i] * Nar[i]; bi[i] = E2[i] * vhi[i] + Q[i] * Nai[i]; }
    const [Nbr, Nbi] = nonlinear(br, bi);
    const cr = new Float64Array(nf), ci = new Float64Array(nf);
    for (let i = 0; i < nf; i++) { cr[i] = E2[i] * ar[i] + Q[i] * (2 * Nbr[i] - Nvr[i]); ci[i] = E2[i] * ai[i] + Q[i] * (2 * Nbi[i] - Nvi[i]); }
    const [Ncr, Nci] = nonlinear(cr, ci);
    for (let i = 0; i < nf; i++) {
      vhr[i] = E[i] * vhr[i] + Nvr[i] * f1[i] + 2 * (Nar[i] + Nbr[i]) * f2[i] + Ncr[i] * f3[i];
      vhi[i] = E[i] * vhi[i] + Nvi[i] * f1[i] + 2 * (Nai[i] + Nbi[i]) * f2[i] + Nci[i] * f3[i];
    }
    if (s % every === 0 && stored < nOut) {
      const u = irfft1d(vhr, vhi, N);
      out.set(u, stored * N);
      stored++;
    }
  }
  return out;
}

function solverTruth(u0: Float64Array, nu: number, nx: number, nt: number): Float64Array {
  const Nres = solveResolution(nx, nu);
  const u0N = resamplePeriodic1d(u0, Nres);
  const dt = pickDt(Nres, nt);
  const U = etdrk4(u0N, nu, nt, dt); // (nt, Nres)
  const stride = Nres / nx;
  const field = new Float64Array(nt * nx);
  for (let i = 0; i < nt; i++)
    for (let j = 0; j < nx; j++) field[i * nx + j] = U[i * Nres + j * stride];
  return field;
}

export function computeTruth(
  preset: string,
  params: Record<string, number>,
  u0: Float64Array,
  nu: number,
  nx: number,
  nt: number,
  bases: TruthBases,
): TruthResult {
  const p = params || {};
  const t = new Float64Array(nt);
  for (let i = 0; i < nt; i++) t[i] = i / (nt - 1);
  if (preset === "linear") {
    return { field: linearAnalytic(nx, nt, nu, p.eps ?? 0.05), source: "ANALYTIC" };
  }
  if (Math.abs(nu - NU) < 1e-12) {
    if (preset === "classic") return { field: bases.classic, source: "EXACT" };
    if (preset === "shifted")
      return { field: translateField(bases.classic, nt, nx, p.s ?? 0.3), source: "SYMMETRY" };
    if (preset === "boosted")
      return { field: galileanBoost(bases.classic, nt, nx, t, p.c ?? 0.4), source: "SYMMETRY" };
    if (preset === "heldout") return { field: bases.heldout, source: "HELD-OUT" };
  }
  return { field: solverTruth(u0, nu, nx, nt), source: "SOLVER" };
}
