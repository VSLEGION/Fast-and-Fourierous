// Shared FFT for the in-browser engine: radix-2 for power-of-two sizes, Bluestein
// for any other size (the FNO's zero-padded time axis is 126 = 101 + round(0.25*101),
// which is not a power of two). Plans (bit-reversal + twiddle tables, chirps) are
// cached per size. Verified against PyTorch/NumPy to ~1e-14 (round-trip) and the
// full FNO forward to rel L2 3e-7.

interface Pow2Plan {
  n: number;
  rev: Uint32Array;
  cos: Float64Array; // exp(-2πi k/n), k = 0..n/2-1
  sin: Float64Array;
}

const pow2Plans = new Map<number, Pow2Plan>();

function getPow2Plan(n: number): Pow2Plan {
  let p = pow2Plans.get(n);
  if (p) return p;
  const rev = new Uint32Array(n);
  for (let i = 0, j = 0; i < n; i++) {
    rev[i] = j;
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
  }
  const half = n >> 1;
  const cos = new Float64Array(half);
  const sin = new Float64Array(half);
  for (let k = 0; k < half; k++) {
    const a = (-2 * Math.PI * k) / n;
    cos[k] = Math.cos(a);
    sin[k] = Math.sin(a);
  }
  p = { n, rev, cos, sin };
  pow2Plans.set(n, p);
  return p;
}

export const isPow2 = (n: number): boolean => n > 0 && (n & (n - 1)) === 0;

function fftPow2(re: Float64Array, im: Float64Array, inverse: boolean, p: Pow2Plan): void {
  const n = p.n;
  const rev = p.rev;
  for (let i = 0; i < n; i++) {
    const j = rev[i];
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const step = n / len;
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const tw = k * step;
        const wr = p.cos[tw];
        const wi = inverse ? -p.sin[tw] : p.sin[tw];
        const a = i + k;
        const b = a + half;
        const tr = re[b] * wr - im[b] * wi;
        const ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
      }
    }
  }
  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

interface BluesteinPlan {
  n: number;
  m: number;
  cr: Float64Array; // exp(-iπk²/n)
  ci: Float64Array;
  Br: Float64Array; // FFT of the chirp kernel, size m
  Bi: Float64Array;
  mp: Pow2Plan;
}

const bluesteinPlans = new Map<number, BluesteinPlan>();

function getBluesteinPlan(n: number): BluesteinPlan {
  let c = bluesteinPlans.get(n);
  if (c) return c;
  let m = 1;
  while (m < 2 * n - 1) m <<= 1;
  const mp = getPow2Plan(m);
  const cr = new Float64Array(n);
  const ci = new Float64Array(n);
  const Br = new Float64Array(m);
  const Bi = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    const ang = (Math.PI * ((k * k) % (2 * n))) / n;
    cr[k] = Math.cos(ang);
    ci[k] = -Math.sin(ang);
    Br[k] = Math.cos(ang);
    Bi[k] = Math.sin(ang);
    if (k > 0) {
      Br[m - k] = Br[k];
      Bi[m - k] = Bi[k];
    }
  }
  fftPow2(Br, Bi, false, mp);
  c = { n, m, cr, ci, Br, Bi, mp };
  bluesteinPlans.set(n, c);
  return c;
}

function fftBluestein(re: Float64Array, im: Float64Array): void {
  const { n, m, cr, ci, Br, Bi, mp } = getBluesteinPlan(re.length);
  const ar = new Float64Array(m);
  const ai = new Float64Array(m);
  for (let k = 0; k < n; k++) {
    ar[k] = re[k] * cr[k] - im[k] * ci[k];
    ai[k] = re[k] * ci[k] + im[k] * cr[k];
  }
  fftPow2(ar, ai, false, mp);
  for (let k = 0; k < m; k++) {
    const r = ar[k] * Br[k] - ai[k] * Bi[k];
    const i = ar[k] * Bi[k] + ai[k] * Br[k];
    ar[k] = r;
    ai[k] = i;
  }
  fftPow2(ar, ai, true, mp);
  for (let k = 0; k < n; k++) {
    re[k] = cr[k] * ar[k] - ci[k] * ai[k];
    im[k] = cr[k] * ai[k] + ci[k] * ar[k];
  }
}

/** In-place 1-D FFT of arbitrary length. inverse=true applies the 1/n scaling. */
export function fft1d(re: Float64Array, im: Float64Array, inverse: boolean): void {
  const n = re.length;
  if (n <= 1) return;
  if (isPow2(n)) {
    fftPow2(re, im, inverse, getPow2Plan(n));
    return;
  }
  if (!inverse) {
    fftBluestein(re, im);
    return;
  }
  for (let i = 0; i < n; i++) im[i] = -im[i];
  fftBluestein(re, im);
  for (let i = 0; i < n; i++) {
    re[i] /= n;
    im[i] = -im[i] / n;
  }
}

/** 1-D real FFT: real (n,) -> half spectrum (n/2+1) complex. Matches numpy.fft.rfft. */
export function rfft1d(real: Float64Array): { re: Float64Array; im: Float64Array } {
  const n = real.length;
  const re = Float64Array.from(real);
  const im = new Float64Array(n);
  fft1d(re, im, false);
  const nf = (n >> 1) + 1;
  return { re: re.slice(0, nf), im: im.slice(0, nf) };
}

/** 1-D inverse real FFT: half spectrum (n/2+1) -> real (n,). Matches numpy.fft.irfft. */
export function irfft1d(re: Float64Array, im: Float64Array, n: number): Float64Array {
  const fr = new Float64Array(n);
  const fi = new Float64Array(n);
  const half = n >> 1;
  for (let k = 0; k <= half; k++) {
    fr[k] = re[k];
    fi[k] = im[k];
  }
  for (let k = half + 1; k < n; k++) {
    fr[k] = re[n - k];
    fi[k] = -im[n - k];
  }
  fft1d(fr, fi, true);
  return fr;
}

export interface Spectrum2d {
  Re: Float64Array; // (nx, ntf) row-major
  Im: Float64Array;
  ntf: number;
}

/** 2-D real FFT matching torch.fft.rfft2 over (x, t): rfft along t, full fft along x.
 *  Input `field` is (nx, ntp) row-major real. Output (nx, ntf=ntp/2+1) complex. */
export function rfft2(field: Float64Array, nx: number, ntp: number): Spectrum2d {
  const ntf = (ntp >> 1) + 1;
  const Re = new Float64Array(nx * ntf);
  const Im = new Float64Array(nx * ntf);
  const tr = new Float64Array(ntp);
  const ti = new Float64Array(ntp);
  for (let i = 0; i < nx; i++) {
    for (let j = 0; j < ntp; j++) {
      tr[j] = field[i * ntp + j];
      ti[j] = 0;
    }
    fft1d(tr, ti, false);
    for (let j = 0; j < ntf; j++) {
      Re[i * ntf + j] = tr[j];
      Im[i * ntf + j] = ti[j];
    }
  }
  const xr = new Float64Array(nx);
  const xi = new Float64Array(nx);
  for (let j = 0; j < ntf; j++) {
    for (let i = 0; i < nx; i++) {
      xr[i] = Re[i * ntf + j];
      xi[i] = Im[i * ntf + j];
    }
    fft1d(xr, xi, false);
    for (let i = 0; i < nx; i++) {
      Re[i * ntf + j] = xr[i];
      Im[i * ntf + j] = xi[i];
    }
  }
  return { Re, Im, ntf };
}

/** Inverse of rfft2 matching torch.fft.irfft2 with s=(nx, ntp): ifft along x, irfft along t. */
export function irfft2(Re: Float64Array, Im: Float64Array, nx: number, ntp: number): Float64Array {
  const ntf = (ntp >> 1) + 1;
  const xr = new Float64Array(nx);
  const xi = new Float64Array(nx);
  for (let j = 0; j < ntf; j++) {
    for (let i = 0; i < nx; i++) {
      xr[i] = Re[i * ntf + j];
      xi[i] = Im[i * ntf + j];
    }
    fft1d(xr, xi, true);
    for (let i = 0; i < nx; i++) {
      Re[i * ntf + j] = xr[i];
      Im[i * ntf + j] = xi[i];
    }
  }
  const out = new Float64Array(nx * ntp);
  const fr = new Float64Array(ntp);
  const fi = new Float64Array(ntp);
  const half = ntp >> 1;
  for (let i = 0; i < nx; i++) {
    for (let k = 0; k <= half; k++) {
      fr[k] = Re[i * ntf + k];
      fi[k] = Im[i * ntf + k];
    }
    for (let k = half + 1; k < ntp; k++) {
      fr[k] = Re[i * ntf + (ntp - k)];
      fi[k] = -Im[i * ntf + (ntp - k)];
    }
    fft1d(fr, fi, true);
    for (let k = 0; k < ntp; k++) out[i * ntp + k] = fr[k];
  }
  return out;
}
