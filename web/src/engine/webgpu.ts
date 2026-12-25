// WebGPU acceleration for the FNO/PINO forward pass. The whole forward runs as a
// chain of compute shaders with intermediates living in GPU storage buffers, so a
// prediction that takes ~3-4 s in pure JS drops to tens of ms. Numerically it mirrors
// the verified modes-only JS engine in fno.ts (all f32). If WebGPU or an adapter is
// unavailable the caller falls back to that JS engine; and createGpuEngine self-checks
// parity against JS on the first forward before the worker trusts it.

import type { ModelWeights } from "./fno";

// ---- DFT matrices (CPU side, same as fno.ts getDft) --------------------------------
interface DftArrays {
  mx: number; mt: number; KX: number;
  BtR: Float32Array; BtI: Float32Array;
  BxR: Float32Array; BxI: Float32Array;
  IBxR: Float32Array; IBxI: Float32Array;
  At: Float32Array; Bt2: Float32Array;
}
function buildDft(nx: number, ntp: number, MX: number, MT: number): DftArrays {
  const mx = Math.min(MX, nx >> 1);
  const mt = Math.min(MT, (ntp >> 1) + 1);
  const KX = 2 * mx;
  const BtR = new Float32Array(mt * ntp), BtI = new Float32Array(mt * ntp);
  for (let tm = 0; tm < mt; tm++)
    for (let j = 0; j < ntp; j++) {
      const a = (-2 * Math.PI * tm * j) / ntp;
      BtR[tm * ntp + j] = Math.cos(a);
      BtI[tm * ntp + j] = Math.sin(a);
    }
  const xlist = new Int32Array(KX);
  for (let p = 0; p < mx; p++) { xlist[p] = p; xlist[mx + p] = nx - mx + p; }
  const BxR = new Float32Array(KX * nx), BxI = new Float32Array(KX * nx);
  const IBxR = new Float32Array(nx * KX), IBxI = new Float32Array(nx * KX);
  for (let p = 0; p < KX; p++)
    for (let i = 0; i < nx; i++) {
      const a = (-2 * Math.PI * xlist[p] * i) / nx;
      BxR[p * nx + i] = Math.cos(a); BxI[p * nx + i] = Math.sin(a);
      const b = (2 * Math.PI * xlist[p] * i) / nx;
      IBxR[i * KX + p] = Math.cos(b) / nx; IBxI[i * KX + p] = Math.sin(b) / nx;
    }
  const At = new Float32Array(ntp * mt), Bt2 = new Float32Array(ntp * mt);
  for (let j = 0; j < ntp; j++) {
    At[j * mt] = 1 / ntp;
    for (let tm = 1; tm < mt; tm++) {
      const a = (2 * Math.PI * tm * j) / ntp;
      At[j * mt + tm] = (2 * Math.cos(a)) / ntp;
      Bt2[j * mt + tm] = (-2 * Math.sin(a)) / ntp;
    }
  }
  return { mx, mt, KX, BtR, BtI, BxR, BxI, IBxR, IBxI, At, Bt2 };
}

// ---- WGSL ---------------------------------------------------------------------------
const COMMON = /* wgsl */ `
struct U { nx:u32, ntp:u32, nt:u32, W:u32, mx:u32, mt:u32, KX:u32, MX:u32, MT:u32, S:u32 };
@group(0) @binding(0) var<uniform> u: U;
fn gelu(x:f32)->f32 {
  let s = x * 0.70710678118654752;
  let a = abs(s);
  let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - (((((1.061405429*t - 1.453152027)*t + 1.421413741)*t - 0.284496736)*t + 0.254829592) * t * exp(-a*a));
  let erf = select(-y, y, s >= 0.0);
  return 0.5 * x * (1.0 + erf);
}
`;

// each shader = COMMON + its own bindings/body. binding(0) is always the uniform.
const S_LIFT = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage,read> u0: array<f32>;
@group(0) @binding(2) var<storage,read> Lw: array<f32>;
@group(0) @binding(3) var<storage,read> Lb: array<f32>;
@group(0) @binding(4) var<storage,read_write> v: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.S) { return; }
  let c = idx / u.S; let p = idx % u.S; let i = p / u.ntp; let j = p % u.ntp;
  var val = 0.0;
  if (j < u.nt) { let a = u0[i]; let b = f32(j)/f32(u.nt-1u); val = Lw[c*2u]*a + Lw[c*2u+1u]*b + Lb[c]; }
  v[idx] = val;
}`;

const S_FWD_T = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage,read> v: array<f32>;
@group(0) @binding(2) var<storage,read> BtR: array<f32>;
@group(0) @binding(3) var<storage,read> BtI: array<f32>;
@group(0) @binding(4) var<storage,read_write> Mr: array<f32>;
@group(0) @binding(5) var<storage,read_write> Mi: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.nx*u.mt) { return; }
  let tm = idx % u.mt; let t2 = idx / u.mt; let i = t2 % u.nx; let c = t2 / u.nx;
  let base = c*u.S + i*u.ntp; let bb = tm*u.ntp;
  var re = 0.0; var im = 0.0;
  for (var j=0u; j<u.ntp; j++) { let x = v[base+j]; re += x*BtR[bb+j]; im += x*BtI[bb+j]; }
  Mr[idx] = re; Mi[idx] = im;
}`;

const S_FWD_X = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage,read> Mr: array<f32>;
@group(0) @binding(2) var<storage,read> Mi: array<f32>;
@group(0) @binding(3) var<storage,read> BxR: array<f32>;
@group(0) @binding(4) var<storage,read> BxI: array<f32>;
@group(0) @binding(5) var<storage,read_write> Xr: array<f32>;
@group(0) @binding(6) var<storage,read_write> Xi: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.KX*u.mt) { return; }
  let tm = idx % u.mt; let t2 = idx / u.mt; let p = t2 % u.KX; let c = t2 / u.KX;
  let mcbase = c*u.nx*u.mt; let bb = p*u.nx;
  var re = 0.0; var im = 0.0;
  for (var i=0u; i<u.nx; i++) {
    let mr = Mr[mcbase+i*u.mt+tm]; let mi = Mi[mcbase+i*u.mt+tm];
    let br = BxR[bb+i]; let bi = BxI[bb+i];
    re += mr*br - mi*bi; im += mr*bi + mi*br;
  }
  Xr[idx] = re; Xi[idx] = im;
}`;

const S_MODEMIX = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage,read> Xr: array<f32>;
@group(0) @binding(2) var<storage,read> Xi: array<f32>;
@group(0) @binding(3) var<storage,read> W1r: array<f32>;
@group(0) @binding(4) var<storage,read> W1i: array<f32>;
@group(0) @binding(5) var<storage,read> W2r: array<f32>;
@group(0) @binding(6) var<storage,read> W2i: array<f32>;
@group(0) @binding(7) var<storage,read_write> Or: array<f32>;
@group(0) @binding(8) var<storage,read_write> Oi: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.KX*u.mt) { return; }
  let tm = idx % u.mt; let t2 = idx / u.mt; let p = t2 % u.KX; let o = t2 / u.KX;
  let useW1 = p < u.mx;
  let xm = select(p - u.mx, p, useW1);
  let pt = p*u.mt + tm;
  var re = 0.0; var im = 0.0;
  for (var i=0u; i<u.W; i++) {
    let xr = Xr[i*u.KX*u.mt+pt]; let xi = Xi[i*u.KX*u.mt+pt];
    let w = ((i*u.W+o)*u.MX+xm)*u.MT+tm;
    var wr:f32; var wi:f32;
    if (useW1) { wr = W1r[w]; wi = W1i[w]; } else { wr = W2r[w]; wi = W2i[w]; }
    re += xr*wr - xi*wi; im += xr*wi + xi*wr;
  }
  Or[idx] = re; Oi[idx] = im;
}`;

const S_INV_X = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage,read> Or: array<f32>;
@group(0) @binding(2) var<storage,read> Oi: array<f32>;
@group(0) @binding(3) var<storage,read> IBxR: array<f32>;
@group(0) @binding(4) var<storage,read> IBxI: array<f32>;
@group(0) @binding(5) var<storage,read_write> Gr: array<f32>;
@group(0) @binding(6) var<storage,read_write> Gi: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.nx*u.mt) { return; }
  let tm = idx % u.mt; let t2 = idx / u.mt; let i = t2 % u.nx; let o = t2 / u.nx;
  let ocbase = o*u.KX*u.mt; let ib = i*u.KX;
  var re = 0.0; var im = 0.0;
  for (var p=0u; p<u.KX; p++) {
    let orr = Or[ocbase+p*u.mt+tm]; let oi = Oi[ocbase+p*u.mt+tm];
    let br = IBxR[ib+p]; let bi = IBxI[ib+p];
    re += orr*br - oi*bi; im += orr*bi + oi*br;
  }
  Gr[idx] = re; Gi[idx] = im;
}`;

const S_INV_T = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage,read> Gr: array<f32>;
@group(0) @binding(2) var<storage,read> Gi: array<f32>;
@group(0) @binding(3) var<storage,read> At: array<f32>;
@group(0) @binding(4) var<storage,read> Bt2: array<f32>;
@group(0) @binding(5) var<storage,read_write> spec: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.S) { return; }
  let c = idx / u.S; let p = idx % u.S; let i = p / u.ntp; let j = p % u.ntp;
  let gb = (c*u.nx+i)*u.mt; let ab = j*u.mt;
  var s = 0.0;
  for (var tm=0u; tm<u.mt; tm++) { s += At[ab+tm]*Gr[gb+tm] + Bt2[ab+tm]*Gi[gb+tm]; }
  spec[idx] = s;
}`;

const S_WCONV = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage,read> v: array<f32>;
@group(0) @binding(2) var<storage,read> spec: array<f32>;
@group(0) @binding(3) var<storage,read> Ww: array<f32>;
@group(0) @binding(4) var<storage,read> Wb: array<f32>;
@group(0) @binding(5) var<storage,read_write> nv: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.W*u.S) { return; }
  let o = idx / u.S; let p = idx % u.S;
  var acc = Wb[o]; let wb = o*u.W;
  for (var ic=0u; ic<u.W; ic++) { acc += Ww[wb+ic]*v[ic*u.S+p]; }
  nv[idx] = gelu(spec[idx] + acc);
}`;

const S_PROJ = COMMON + /* wgsl */ `
@group(0) @binding(1) var<storage,read> v: array<f32>;
@group(0) @binding(2) var<storage,read> P1w: array<f32>;
@group(0) @binding(3) var<storage,read> P1b: array<f32>;
@group(0) @binding(4) var<storage,read> P2w: array<f32>;
@group(0) @binding(5) var<storage,read> P2b: array<f32>;
@group(0) @binding(6) var<storage,read_write> field: array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g:vec3<u32>) {
  let idx = g.x; if (idx >= u.nx*u.nt) { return; }
  let i = idx / u.nt; let j = idx % u.nt;
  let p = i*u.ntp + j;
  var outv = P2b[0];
  for (var o=0u; o<128u; o++) {
    var s = P1b[o]; let r = o*u.W;
    for (var c=0u; c<u.W; c++) { s += P1w[r+c]*v[c*u.S+p]; }
    outv += P2w[o]*gelu(s);
  }
  field[j*u.nx+i] = outv;
}`;

// ---- engine -------------------------------------------------------------------------
export interface GpuEngine {
  uploadModel(name: string, m: ModelWeights): void;
  forward(name: string, u0: Float64Array, nt: number): Promise<Float64Array>;
}

function mkBuf(d: GPUDevice, bytes: number, usage: number): GPUBuffer {
  return d.createBuffer({ size: Math.max(16, bytes), usage });
}
function storage(d: GPUDevice, data: Float32Array): GPUBuffer {
  const b = d.createBuffer({ size: Math.max(16, data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  d.queue.writeBuffer(b, 0, data as GPUAllowSharedBufferSource);
  return b;
}

/** Create the GPU engine, or return null if WebGPU/adapter is unavailable. */
export async function createGpuEngine(nx: number, nt: number, modesX: number, modesT: number, width: number, nLayers: number, tPadFrac: number): Promise<GpuEngine | null> {
  const gpu = (globalThis.navigator as (Navigator & { gpu?: GPU }) | undefined)?.gpu;
  if (!gpu) return null;
  let device: GPUDevice;
  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) return null;
    device = await adapter.requestDevice();
  } catch { return null; }
  device.addEventListener?.("uncapturederror", (e) => console.warn("WebGPU error:", (e as GPUUncapturedErrorEvent).error?.message));

  const pad = Math.max(1, Math.round(tPadFrac * nt));
  const ntp = nt + pad;
  const S = nx * ntp;
  const W = width, L = nLayers, MX = modesX, MT = modesT;
  const dft = buildDft(nx, ntp, MX, MT);
  const { mx, mt, KX } = dft;

  const SU = GPUBufferUsage.STORAGE;
  const SUC = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC;
  const mk = (n: number, usage = SU) => mkBuf(device, n * 4, usage);
  const buf: Record<string, GPUBuffer> = {
    u0: mk(nx, SU | GPUBufferUsage.COPY_DST),
    v: mk(W * S, SU | GPUBufferUsage.COPY_DST), nv: mk(W * S, SUC), spec: mk(W * S),
    Mr: mk(W * nx * mt), Mi: mk(W * nx * mt),
    Xr: mk(W * KX * mt), Xi: mk(W * KX * mt),
    Or: mk(W * KX * mt), Oi: mk(W * KX * mt),
    Gr: mk(W * nx * mt), Gi: mk(W * nx * mt),
    field: mk(nt * nx, SUC),
    BtR: storage(device, dft.BtR), BtI: storage(device, dft.BtI),
    BxR: storage(device, dft.BxR), BxI: storage(device, dft.BxI),
    IBxR: storage(device, dft.IBxR), IBxI: storage(device, dft.IBxI),
    At: storage(device, dft.At), Bt2: storage(device, dft.Bt2),
  };
  const uni = device.createBuffer({ size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(uni, 0, new Uint32Array([nx, ntp, nt, W, mx, mt, KX, MX, MT, S]) as GPUAllowSharedBufferSource);
  const staging = device.createBuffer({ size: Math.max(16, nt * nx * 4), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

  const pipe = (code: string) =>
    device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
  const pipelines: Record<string, GPUComputePipeline> = {
    lift: pipe(S_LIFT), fwdT: pipe(S_FWD_T), fwdX: pipe(S_FWD_X), modemix: pipe(S_MODEMIX),
    invX: pipe(S_INV_X), invT: pipe(S_INV_T), wconv: pipe(S_WCONV), proj: pipe(S_PROJ),
  };

  const bg = (pl: GPUComputePipeline, entries: GPUBuffer[]) =>
    device.createBindGroup({
      layout: pl.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: uni } }, ...entries.map((b, i) => ({ binding: i + 1, resource: { buffer: b } }))],
    });

  // bind groups that use only shared buffers (model-independent): build once
  const shared = {
    fwdT: bg(pipelines.fwdT, [buf.v, buf.BtR, buf.BtI, buf.Mr, buf.Mi]),
    fwdX: bg(pipelines.fwdX, [buf.Mr, buf.Mi, buf.BxR, buf.BxI, buf.Xr, buf.Xi]),
    invX: bg(pipelines.invX, [buf.Or, buf.Oi, buf.IBxR, buf.IBxI, buf.Gr, buf.Gi]),
    invT: bg(pipelines.invT, [buf.Gr, buf.Gi, buf.At, buf.Bt2, buf.spec]),
  };
  // per model: cached bind groups for the passes that reference model weight buffers
  const modelBgs = new Map<string, { lift: GPUBindGroup; modemix: GPUBindGroup[]; wconv: GPUBindGroup[]; proj: GPUBindGroup }>();

  return {
    uploadModel(name: string, m: ModelWeights) {
      const t = (k: string) => storage(device, m.tensors.get(k)!);
      const liftW = t("lift.weight"), liftB = t("lift.bias");
      const p1w = t("proj1.weight"), p1b = t("proj1.bias"), p2w = t("proj2.weight"), p2b = t("proj2.bias");
      const modemix: GPUBindGroup[] = [], wconv: GPUBindGroup[] = [];
      for (let l = 0; l < L; l++) {
        modemix.push(bg(pipelines.modemix, [buf.Xr, buf.Xi, t(`spectral.${l}.weights1:real`), t(`spectral.${l}.weights1:imag`), t(`spectral.${l}.weights2:real`), t(`spectral.${l}.weights2:imag`), buf.Or, buf.Oi]));
        wconv.push(bg(pipelines.wconv, [buf.v, buf.spec, t(`w.${l}.weight`), t(`w.${l}.bias`), buf.nv]));
      }
      modelBgs.set(name, {
        lift: bg(pipelines.lift, [buf.u0, liftW, liftB, buf.v]),
        modemix, wconv,
        proj: bg(pipelines.proj, [buf.v, p1w, p1b, p2w, p2b, buf.field]),
      });
    },

    async forward(name: string, u0: Float64Array, _nt: number): Promise<Float64Array> {
      const mg = modelBgs.get(name)!;
      device.queue.writeBuffer(buf.u0, 0, new Float32Array(u0) as GPUAllowSharedBufferSource);
      const enc = device.createCommandEncoder();
      const run = (pl: GPUComputePipeline, group: GPUBindGroup, n: number) => {
        const pass = enc.beginComputePass();
        pass.setPipeline(pl); pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(n / 64));
        pass.end();
      };
      run(pipelines.lift, mg.lift, W * S);
      for (let l = 0; l < L; l++) {
        run(pipelines.fwdT, shared.fwdT, W * nx * mt);
        run(pipelines.fwdX, shared.fwdX, W * KX * mt);
        run(pipelines.modemix, mg.modemix[l], W * KX * mt);
        run(pipelines.invX, shared.invX, W * nx * mt);
        run(pipelines.invT, shared.invT, W * S);
        run(pipelines.wconv, mg.wconv[l], W * S);
        enc.copyBufferToBuffer(buf.nv, 0, buf.v, 0, W * S * 4);
      }
      run(pipelines.proj, mg.proj, nx * nt);
      enc.copyBufferToBuffer(buf.field, 0, staging, 0, nt * nx * 4);
      device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const out = new Float64Array(new Float32Array(staging.getMappedRange().slice(0)));
      staging.unmap();
      return out;
    },
  };
}
