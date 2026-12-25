// "Stats for nerds": a collapsible live readout of training/refine metrics
// (task, iteration, wall-clock, iters/sec, per-term losses, total, best) plus a
// small engine line. Lives in the left (IC) panel. Values come straight from the
// store's `training` progress stream; nothing is fabricated.
import { useEffect, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { useStore } from "../store";

const LOSS_COLORS: Record<string, string> = {
  pde: "var(--accent-a)",
  ic: "var(--c-pino)",
  bc: "var(--c-pinn)",
  data: "var(--c-fno)",
};

function sumLosses(l: Record<string, number>): number {
  return Object.values(l).reduce((a, b) => a + (Number.isFinite(b) ? b : 0), 0);
}

function Row({ k, v, color }: { k: string; v: string; color?: string }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", gap: 10, lineHeight: 1.75 }}>
      <span className="num" style={{ fontSize: 10.5, color: "var(--muted)" }}>{k}</span>
      <span className="num" style={{ fontSize: 10.5, color: color ?? "var(--ink)" }}>{v}</span>
    </div>
  );
}

export function StatsForNerds() {
  const { training, predictions, nx, nt, nu } = useStore(
    useShallow((s) => ({
      training: s.training,
      predictions: s.predictions,
      nx: s.nx,
      nt: s.nt,
      nu: s.nu,
    })),
  );
  const [open, setOpen] = useState(false);
  const [, setTick] = useState(0);

  // wall-clock tracking for the current run (client-side; reset on each new run)
  const start = useRef<number | null>(null);
  const end = useRef<number | null>(null);
  const prevRunning = useRef(false);

  const running = !!training?.running;
  useEffect(() => {
    if (running && !prevRunning.current) {
      start.current = performance.now();
      end.current = null;
    } else if (!running && prevRunning.current) {
      end.current = performance.now();
    }
    prevRunning.current = running;
    if (!training) {
      start.current = null;
      end.current = null;
    }
  }, [running, training]);

  // live refresh of elapsed/throughput while a run streams and the panel is open
  useEffect(() => {
    if (!open || !running) return;
    const id = setInterval(() => setTick((t) => t + 1), 250);
    return () => clearInterval(id);
  }, [open, running]);

  const elapsed =
    start.current != null ? ((running ? performance.now() : end.current ?? performance.now()) - start.current) / 1000 : 0;
  const ips = elapsed > 0 && training ? training.iter / elapsed : 0;

  const losses = training?.losses ?? {};
  const lossKeys = Object.keys(losses);
  const total = sumLosses(losses);

  let best = Infinity;
  let bestIter = 0;
  for (const h of training?.history ?? []) {
    const tt = sumLosses(h.losses);
    if (tt < best) {
      best = tt;
      bestIter = h.iter;
    }
  }

  const accel = Object.values(predictions).some((p) => p.accel);
  const backend = Object.keys(predictions).length ? (accel ? "WebGPU" : "JS (CPU)") : "–";

  const status = running ? "RUNNING" : training ? "DONE" : "IDLE";
  const statusColor = running ? "var(--accent-a)" : training ? "var(--c-pino)" : "var(--muted)";

  return (
    <div style={{ borderTop: "1px solid var(--hairline)", margin: "12px 0 0", paddingTop: 12 }}>
      <div
        role="button"
        tabIndex={0}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") setOpen((o) => !o);
        }}
        style={{ display: "flex", justifyContent: "space-between", alignItems: "center", cursor: "pointer", userSelect: "none" }}
      >
        <span className="microlabel">{open ? "▾" : "▸"} Stats for nerds</span>
        <span className="num" style={{ fontSize: 9.5, color: statusColor, letterSpacing: "0.04em" }}>
          {running && <span style={{ marginRight: 4 }}>●</span>}
          {status}
        </span>
      </div>

      {open && (
        <div style={{ marginTop: 8 }}>
          <div className="microlabel" style={{ fontSize: 9.5, marginBottom: 2 }}>Training</div>
          {training ? (
            <>
              <Row k="task" v={training.task === "train_pinn" ? "PINN train" : "PINO refine"} />
              <Row k="iter" v={String(training.iter)} />
              <Row k="elapsed" v={`${elapsed.toFixed(1)} s`} />
              <Row k="it / s" v={ips > 0 ? ips.toFixed(1) : "–"} />
              <div style={{ height: 1, background: "var(--hairline)", margin: "5px 0" }} />
              {lossKeys.length ? (
                lossKeys.map((k) => (
                  <Row key={k} k={`L_${k}`} v={(losses[k] ?? 0).toExponential(2)} color={LOSS_COLORS[k]} />
                ))
              ) : (
                <Row k="loss" v="awaiting first step…" />
              )}
              <Row k="L_total" v={total > 0 ? total.toExponential(2) : "–"} />
              <Row k="best" v={best < Infinity ? `${best.toExponential(2)} @${bestIter}` : "–"} color="var(--c-pino)" />
            </>
          ) : (
            <div style={{ fontSize: 10.5, color: "var(--muted)", lineHeight: 1.5, padding: "2px 0 4px" }}>
              No run yet. Press <span className="num">T</span> to train a PINN or <span className="num">R</span> to refine the PINO. Live loss terms stream here.
            </div>
          )}

          <div className="microlabel" style={{ fontSize: 9.5, margin: "8px 0 2px" }}>Engine</div>
          <Row k="backend" v={backend} color={accel ? "var(--c-pino)" : undefined} />
          <Row k="grid" v={`${nx} × ${nt}`} />
          <Row k="ν" v={nu.toExponential(2)} />
          {(["fno", "pino", "pinn"] as const).map((m) =>
            predictions[m] ? <Row key={m} k={`${m} infer`} v={`${predictions[m].ms.toFixed(2)} ms`} /> : null,
          )}
        </div>
      )}
    </div>
  );
}
