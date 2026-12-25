import { useShallow } from "zustand/react/shallow";
import { MODEL_COLORS, MODEL_LABELS } from "../api/types";
import { resolveModels, useStore } from "../store";

type Group = "accuracy" | "physics" | "speed";

function Row({ label, value, color }: { label: string; value: string; color?: string }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", padding: "2px 0" }}>
      <span className="microlabel">{label}</span>
      <span className="num" style={{ fontSize: 12, color: color ?? "var(--ink)" }}>{value}</span>
    </div>
  );
}

function trainCost(models: ReturnType<typeof useStore.getState>["models"], m: string): string {
  const key = m === "pinn" ? "pinn_classic" : m;
  const s = models[key]?.metrics?.train_seconds as number | undefined;
  if (s == null) return "–";
  return s >= 60 ? `${(s / 60).toFixed(0)} min` : `${s.toFixed(0)} s`;
}

// Canonical model inference latency measured on the GPU (metrics.json), NOT the
// in-browser JS recompute time shown on the field panel. PINO shares the FNO
// architecture, so it shares the latency; the PINN is a tiny MLP (sub-ms) but is
// not separately benchmarked here.
function inferMs(models: ReturnType<typeof useStore.getState>["models"], m: string): string {
  const p50 = (models.fno?.metrics?.latency_256_ms as { p50?: number } | undefined)?.p50;
  if ((m === "fno" || m === "pino") && p50 != null) return `${p50.toFixed(1)} ms`;
  return "–";
}

const TITLE: Record<Group, string> = { accuracy: "Accuracy", physics: "Physics score", speed: "Speed · cost" };

export function MetricsCards({ group }: { group: Group }) {
  const { metrics, predictions, models, pinnStatus, training, compareMode, compareSel, isStatic } = useStore(
    useShallow((s) => ({
      metrics: s.metrics,
      predictions: s.predictions,
      models: s.models,
      pinnStatus: s.pinnStatus,
      training: s.training,
      compareMode: s.compareMode,
      compareSel: s.compareSel,
      isStatic: s.isStatic,
    })),
  );
  const trainPinn = useStore((s) => s.trainPinn);
  const refine = useStore((s) => s.refine);
  const shown = resolveModels(compareMode, compareSel);

  return (
    <div className="panel" style={{ padding: 12 }}>
      <span className="microlabel panel-head">Metrics · {TITLE[group]}</span>
      <div style={{ display: "grid", gridTemplateColumns: `repeat(${shown.length || 1}, 1fr)`, gap: 10, marginTop: 8 }}>
        {shown.map((m) => {
          const sc = metrics[m];
          const pred = predictions[m];
          const isPinnRetrain = m === "pinn" && (pinnStatus === "RETRAIN_REQUIRED" || !pred);
          return (
            <div key={m} className="panel-warm" style={{ padding: 10, borderRadius: 10, borderTop: `2px solid ${MODEL_COLORS[m]}` }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                <span style={{ color: MODEL_COLORS[m], fontWeight: 500 }}>{MODEL_LABELS[m]}</span>
              </div>
              {isPinnRetrain ? (
                <div>
                  <div className="pill" style={{ color: "var(--accent-a)", marginBottom: 8 }}>RETRAIN REQUIRED</div>
                  {isStatic ? (
                    <p style={{ fontSize: 11, color: "var(--muted)", margin: 0 }}>
                      A PINN learns one solution, so it can't handle this IC without retraining. Live training runs in the full version.
                    </p>
                  ) : (
                    <>
                      <p style={{ fontSize: 11, color: "var(--muted)", margin: "0 0 8px" }}>A PINN learns one solution. Train it on this IC (~60 s, live).</p>
                      <button className="active" style={{ width: "100%" }} disabled={training?.running} onClick={trainPinn}>
                        Train PINN on this IC
                      </button>
                    </>
                  )}
                </div>
              ) : sc ? (
                <>
                  {group === "accuracy" && (
                    <>
                      <Row label="rel L2" value={(sc.rel_l2 * 100).toFixed(2) + "%"} />
                      <Row label="L∞" value={sc.linf.toFixed(3)} />
                      <Row label="shock Δx" value={sc.shock_dx.toExponential(1)} />
                    </>
                  )}
                  {group === "physics" && (
                    <>
                      <Row label="residual" value={"×" + sc.residual.toFixed(1)} color={sc.residual < 2 ? "var(--c-pino)" : "var(--ink)"} />
                      <Row label="mass drift" value={sc.mass_drift.toExponential(1)} />
                      <Row label="energy" value={sc.energy_ok ? "✓ monotone" : "⚠ rises"} color={sc.energy_ok ? "var(--c-pino)" : "var(--accent-a)"} />
                      {m === "pino" && !isStatic && (
                        <button style={{ width: "100%", marginTop: 8 }} disabled={training?.running} onClick={refine}>
                          Refine with physics
                        </button>
                      )}
                    </>
                  )}
                  {group === "speed" && (
                    <>
                      <Row label="GPU latency" value={inferMs(models, m)} />
                      <Row label="train cost" value={trainCost(models, m)} color="var(--muted)" />
                    </>
                  )}
                </>
              ) : (
                <span className="microlabel">computing…</span>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
