// Space-time FNO forward pass, in the browser with no backend. Numerically matches
// the trained PyTorch model (rel L2 ~3e-7 fp32; ~7e-5 with fp16 weights). Same code
// runs the FNO and PINO checkpoints (identical architecture, CLAUDE.md §5.2).
//
// The spectral layers keep only (modes_x=32, modes_t=16) Fourier modes, so instead
// of full FFTs we apply small DFT matmuls directly to those modes (verified
// equivalent). Everything is Float32 with flat, cache-friendly buffers.

export interface ModelWeights {
  tensors: Map<string, Float32Array>;
  modesX: number;
  modesT: number;
  width: number;
  nLayers: number;
  tPadFrac: number;
}

interface Manifest {
  meta: { modes_x: number; modes_t: number; width: number; n_layers: number; t_pad_frac: number };
  tensors: { name: string; shape: number[]; offset: number; count: number }[];
  dtype?: string;
}

function f16to32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 0x1f) return f ? NaN : s ? -Infinity : Infinity;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

/** Load a packed model (fp16 or fp32 bin + manifest json). */
export async function loadModel(binUrl: string, jsonUrl: string): Promise<ModelWeights> {
  const [man, buf] = await Promise.all([
    fetch(jsonUrl).then((r) => r.json() as Promise<Manifest>),
    fetch(binUrl).then((r) => r.arrayBuffer()),
  ]);
  let flat: Float32Array;
  if (man.dtype === "float16") {
    const u16 = new Uint16Array(buf);
    flat = new Float32Array(u16.length);
    for (let i = 0; i < u16.length; i++) flat[i] = f16to32(u16[i]);
  } else {
    flat = new Float32Array(buf);
  }
  const tensors = new Map<string, Float32Array>();
  for (const t of man.tensors) tensors.set(t.name, flat.subarray(t.offset, t.offset + t.count));
  return {
    tensors,
    modesX: man.meta.modes_x,
    modesT: man.meta.modes_t,
    width: man.meta.width,
    nLayers: man.meta.n_layers,
    tPadFrac: man.meta.t_pad_frac,
  };
}

// exact GELU via an erf approximation (Abramowitz & Stegun 7.1.26, ~1e-7).
function gelu(x: number): number {
  const s = x / Math.SQRT2;
  const a = Math.abs(s);
  const t = 1 / (1 + 0.3275911 * a);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t *
      Math.exp(-a * a));
  const erf = s >= 0 ? y : -y;
  return 0.5 * x * (1 + erf);
}

// Precomputed DFT matrices for the modes-only spectral layers, cached by grid.
interface Dft {
  nx: number;
  ntp: number;
  mx: number;
  mt: number;
  KX: number;
  BtR: Float32Array; // t-forward (mt x ntp)
  BtI: Float32Array;
  BxR: Float32Array; // x-forward (KX x nx)
  BxI: Float32Array;
  IBxR: Float32Array; // x-inverse (nx x KX)
  IBxI: Float32Array;
  At: Float32Array; // t-inverse real recon (ntp x mt)
  Bt2: Float32Array;
}
const dftCache = new Map<string, Dft>();

function getDft(nx: number, ntp: number, MX: number, MT: number): Dft {
  const key = `${nx}|${ntp}|${MX}|${MT}`;
  const hit = dftCache.get(key);
  if (hit) return hit;
  const mx = Math.min(MX, nx >> 1);
  const mt = Math.min(MT, (ntp >> 1) + 1);
  const KX = 2 * mx;
  const BtR = new Float32Array(mt * ntp);
  const BtI = new Float32Array(mt * ntp);
  for (let tm = 0; tm < mt; tm++)
    for (let j = 0; j < ntp; j++) {
      const a = (-2 * Math.PI * tm * j) / ntp;
      BtR[tm * ntp + j] = Math.cos(a);
      BtI[tm * ntp + j] = Math.sin(a);
    }
  const xlist = new Int32Array(KX);
  for (let p = 0; p < mx; p++) {
    xlist[p] = p;
    xlist[mx + p] = nx - mx + p;
  }
  const BxR = new Float32Array(KX * nx);
  const BxI = new Float32Array(KX * nx);
  const IBxR = new Float32Array(nx * KX);
  const IBxI = new Float32Array(nx * KX);
  for (let p = 0; p < KX; p++)
    for (let i = 0; i < nx; i++) {
      const a = (-2 * Math.PI * xlist[p] * i) / nx;
      BxR[p * nx + i] = Math.cos(a);
      BxI[p * nx + i] = Math.sin(a);
      const b = (2 * Math.PI * xlist[p] * i) / nx;
      IBxR[i * KX + p] = Math.cos(b) / nx;
      IBxI[i * KX + p] = Math.sin(b) / nx;
    }
  const At = new Float32Array(ntp * mt);
  const Bt2 = new Float32Array(ntp * mt);
  for (let j = 0; j < ntp; j++) {
    At[j * mt] = 1 / ntp;
    for (let tm = 1; tm < mt; tm++) {
      const a = (2 * Math.PI * tm * j) / ntp;
      At[j * mt + tm] = (2 * Math.cos(a)) / ntp;
      Bt2[j * mt + tm] = (-2 * Math.sin(a)) / ntp;
    }
  }
  const dft = { nx, ntp, mx, mt, KX, BtR, BtI, BxR, BxI, IBxR, IBxI, At, Bt2 };
  dftCache.set(key, dft);
  return dft;
}

/** FNO/PINO forward. u0: (nx,) IC; nt: time snapshots. Returns field (nt, nx) row-major. */
export function operatorForward(m: ModelWeights, u0: Float64Array, nt: number): Float64Array {
  const nx = u0.length;
  const W = m.width;
  const L = m.nLayers;
  const MX = m.modesX;
  const MT = m.modesT;
  const T = m.tensors;
  const pad = Math.max(1, Math.round(m.tPadFrac * nt));
  const ntp = nt + pad;
  const S = nx * ntp;
  const d = getDft(nx, ntp, MX, MT);
  const { mx, mt, KX, BtR, BtI, BxR, BxI, IBxR, IBxI, At, Bt2 } = d;

  // lift: (u0, t) -> width, per pixel (t beyond nt stays zero-padded)
  const Lw = T.get("lift.weight")!;
  const Lb = T.get("lift.bias")!;
  let v = new Float32Array(W * S);
  for (let i = 0; i < nx; i++) {
    const a = u0[i];
    for (let j = 0; j < nt; j++) {
      const b = j / (nt - 1);
      const p = i * ntp + j;
      for (let c = 0; c < W; c++) v[c * S + p] = Lw[c * 2] * a + Lw[c * 2 + 1] * b + Lb[c];
    }
  }

  const Mtr = new Float32Array(nx * mt);
  const Mti = new Float32Array(nx * mt);
  const Xr = new Float32Array(W * KX * mt);
  const Xi = new Float32Array(W * KX * mt);
  const Or = new Float32Array(W * KX * mt);
  const Oi = new Float32Array(W * KX * mt);
  const Gxr = new Float32Array(nx * mt);
  const Gxi = new Float32Array(nx * mt);
  const spec = new Float32Array(W * S);
  const widx = (i: number, o: number, xm: number, tm: number) => ((i * W + o) * MX + xm) * MT + tm;

  for (let l = 0; l < L; l++) {
    const W1r = T.get(`spectral.${l}.weights1:real`)!;
    const W1i = T.get(`spectral.${l}.weights1:imag`)!;
    const W2r = T.get(`spectral.${l}.weights2:real`)!;
    const W2i = T.get(`spectral.${l}.weights2:imag`)!;
    const Ww = T.get(`w.${l}.weight`)!;
    const Wb = T.get(`w.${l}.bias`)!;

    // forward to modes per channel: Xft[c][p,tm] = sum_i (sum_j v[i,j] Bt[tm,j]) Bx[p,i]
    for (let c = 0; c < W; c++) {
      const vc = c * S;
      for (let i = 0; i < nx; i++) {
        const base = vc + i * ntp;
        for (let tm = 0; tm < mt; tm++) {
          let re = 0, im = 0;
          const bb = tm * ntp;
          for (let j = 0; j < ntp; j++) {
            const x = v[base + j];
            re += x * BtR[bb + j];
            im += x * BtI[bb + j];
          }
          Mtr[i * mt + tm] = re;
          Mti[i * mt + tm] = im;
        }
      }
      const xc = c * KX * mt;
      for (let p = 0; p < KX; p++) {
        const bb = p * nx;
        for (let tm = 0; tm < mt; tm++) {
          let re = 0, im = 0;
          for (let i = 0; i < nx; i++) {
            const mr = Mtr[i * mt + tm], mi = Mti[i * mt + tm];
            const br = BxR[bb + i], bi = BxI[bb + i];
            re += mr * br - mi * bi;
            im += mr * bi + mi * br;
          }
          Xr[xc + p * mt + tm] = re;
          Xi[xc + p * mt + tm] = im;
        }
      }
    }

    // mode-mix: out[o][p,tm] = sum_i X[i][p,tm] * Wsel
    Or.fill(0);
    Oi.fill(0);
    for (let p = 0; p < KX; p++) {
      const xm = p < mx ? p : p - mx;
      const Wr = p < mx ? W1r : W2r;
      const Wi = p < mx ? W1i : W2i;
      for (let tm = 0; tm < mt; tm++) {
        const pt = p * mt + tm;
        for (let o = 0; o < W; o++) {
          let re = 0, im = 0;
          for (let i = 0; i < W; i++) {
            const w = widx(i, o, xm, tm);
            const xr = Xr[i * KX * mt + pt], xi = Xi[i * KX * mt + pt];
            const wr = Wr[w], wi = Wi[w];
            re += xr * wr - xi * wi;
            im += xr * wi + xi * wr;
          }
          Or[o * KX * mt + pt] = re;
          Oi[o * KX * mt + pt] = im;
        }
      }
    }

    // inverse to space: spec[o][i,j] = sum_tm At[j,tm] Gx.re + Bt2[j,tm] Gx.im
    for (let o = 0; o < W; o++) {
      const oc = o * KX * mt;
      for (let i = 0; i < nx; i++) {
        const ib = i * KX;
        for (let tm = 0; tm < mt; tm++) {
          let re = 0, im = 0;
          for (let p = 0; p < KX; p++) {
            const or = Or[oc + p * mt + tm], oi = Oi[oc + p * mt + tm];
            const br = IBxR[ib + p], bi = IBxI[ib + p];
            re += or * br - oi * bi;
            im += or * bi + oi * br;
          }
          Gxr[i * mt + tm] = re;
          Gxi[i * mt + tm] = im;
        }
      }
      const sc = o * S;
      for (let i = 0; i < nx; i++) {
        const gb = i * mt;
        const sb = sc + i * ntp;
        for (let j = 0; j < ntp; j++) {
          let s = 0;
          const ab = j * mt;
          for (let tm = 0; tm < mt; tm++) s += At[ab + tm] * Gxr[gb + tm] + Bt2[ab + tm] * Gxi[gb + tm];
          spec[sb + j] = s;
        }
      }
    }

    // w conv (1x1) reordered for cache locality, then gelu(spec + wconv)
    const nv = new Float32Array(W * S);
    for (let o = 0; o < W; o++) {
      const ob = o * S;
      const bias = Wb[o];
      for (let p = 0; p < S; p++) nv[ob + p] = bias;
    }
    for (let i = 0; i < W; i++) {
      const ib = i * S;
      for (let o = 0; o < W; o++) {
        const ws = Ww[o * W + i];
        if (ws === 0) continue;
        const ob = o * S;
        for (let p = 0; p < S; p++) nv[ob + p] += ws * v[ib + p];
      }
    }
    for (let o = 0; o < W; o++) {
      const ob = o * S;
      for (let p = 0; p < S; p++) nv[ob + p] = gelu(spec[ob + p] + nv[ob + p]);
    }
    v = nv;
  }

  // crop t, proj1 (W->128) gelu, proj2 (128->1)
  const P1w = T.get("proj1.weight")!;
  const P1b = T.get("proj1.bias")!;
  const P2w = T.get("proj2.weight")!;
  const P2b = T.get("proj2.bias")!;
  const field = new Float64Array(nt * nx);
  const h = new Float32Array(128);
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < nt; j++) {
      const p = i * ntp + j;
      for (let o = 0; o < 128; o++) {
        let s = P1b[o];
        const row = o * W;
        for (let c = 0; c < W; c++) s += P1w[row + c] * v[c * S + p];
        h[o] = gelu(s);
      }
      let out = P2b[0];
      for (let o = 0; o < 128; o++) out += P2w[o] * h[o];
      field[j * nx + i] = out;
    }
  }
  return field;
}
