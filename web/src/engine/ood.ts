// Out-of-distribution meter for an initial condition, ported from shocklab/eval/ood.py.
// Scores u0 against the training distribution (GRF ICs: zero mean, peak |u0| in
// [0.5, 1.0], energy concentrated in low modes) and returns a level + reasons.

import { rfft1d } from "./fft";

const AMP_LO = 0.5;
const AMP_HI = 1.0;
const MEAN_TOL = 0.05;
const HIGH_MODE = 16;
const HIGH_FRAC_TOL = 0.15;

export type OodLevel = "IN-DISTRIBUTION" | "NEAR" | "OUT-OF-DISTRIBUTION";

export function oodReport(u0: Float64Array): { level: OodLevel; reasons: string[] } {
  let peak = 0;
  let mean = 0;
  for (let i = 0; i < u0.length; i++) {
    peak = Math.max(peak, Math.abs(u0[i]));
    mean += u0[i];
  }
  mean /= u0.length;

  const { re, im } = rfft1d(u0);
  const energy = new Float64Array(re.length);
  for (let i = 0; i < re.length; i++) energy[i] = re[i] * re[i] + im[i] * im[i];
  let total = 0;
  for (let i = 1; i < energy.length; i++) total += energy[i]; // exclude DC
  let high = 0;
  for (let i = HIGH_MODE + 1; i < energy.length; i++) high += energy[i];
  const highFrac = total > 0 ? high / total : 0;

  const reasons: string[] = [];
  let score = 0;
  if (peak < AMP_LO) {
    reasons.push(`peak amplitude ${peak.toFixed(2)} < ${AMP_LO} (weaker than training)`);
    score += 1;
  } else if (peak > AMP_HI) {
    reasons.push(`peak amplitude ${peak.toFixed(2)} > ${AMP_HI} (stronger than training)`);
    score += 1;
  }
  if (Math.abs(mean) > MEAN_TOL) {
    reasons.push(`nonzero mean ${mean >= 0 ? "+" : ""}${mean.toFixed(2)} (training ICs are zero-mean)`);
    score += 2;
  }
  if (highFrac > HIGH_FRAC_TOL) {
    reasons.push(`${Math.round(highFrac * 100)}% of energy above mode ${HIGH_MODE} (sharper than training)`);
    score += 1;
  }

  let level: OodLevel;
  if (score === 0) level = "IN-DISTRIBUTION";
  else if (score === 1) level = "NEAR";
  else level = "OUT-OF-DISTRIBUTION";
  if (reasons.length === 0)
    reasons.push("matches the training distribution (amplitude, zero mean, smooth spectrum)");
  return { level, reasons };
}
