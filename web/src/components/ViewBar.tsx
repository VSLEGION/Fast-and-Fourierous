import { useShallow } from "zustand/react/shallow";
import { MODEL_COLORS, MODEL_LABELS } from "../api/types";
import { type CompareMode, type ViewId, useStore } from "../store";

const VIEWS: { id: ViewId; label: string }[] = [
  { id: "solution", label: "Solution" },
  { id: "accuracy", label: "Accuracy" },
  { id: "physics", label: "Physics" },
  { id: "speed", label: "Speed" },
];
const MODES: { id: CompareMode; label: string }[] = [
  { id: "all", label: "All" },
  { id: "pair", label: "Head-to-head" },
  { id: "single", label: "Single" },
];

export function ViewBar() {
  const { view, compareMode, compareSel } = useStore(
    useShallow((s) => ({ view: s.view, compareMode: s.compareMode, compareSel: s.compareSel })),
  );
  const setView = useStore((s) => s.setView);
  const setCompareMode = useStore((s) => s.setCompareMode);
  const pickCompare = useStore((s) => s.pickCompare);

  return (
    <div
      className="panel"
      style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "8px 12px", gap: 12, flexWrap: "wrap" }}
    >
      <div style={{ display: "flex", gap: 6 }}>
        {VIEWS.map((v) => (
          <button key={v.id} className={view === v.id ? "active" : ""} style={{ fontSize: 12, padding: "5px 15px" }} onClick={() => setView(v.id)}>
            {v.label}
          </button>
        ))}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <span className="microlabel">Compare</span>
        <div style={{ display: "flex", gap: 4 }}>
          {MODES.map((m) => (
            <button key={m.id} className={compareMode === m.id ? "active" : ""} style={{ fontSize: 11, padding: "4px 10px" }} onClick={() => setCompareMode(m.id)}>
              {m.label}
            </button>
          ))}
        </div>
        {compareMode !== "all" && (
          <div style={{ display: "flex", gap: 4, marginLeft: 2 }}>
            {["fno", "pino", "pinn"].map((m) => {
              const on = compareSel.includes(m);
              return (
                <button
                  key={m}
                  onClick={() => pickCompare(m)}
                  style={{
                    fontSize: 11,
                    padding: "4px 10px",
                    borderColor: on ? MODEL_COLORS[m] : "var(--glass-border)",
                    color: on ? MODEL_COLORS[m] : "var(--muted)",
                    opacity: on ? 1 : 0.55,
                  }}
                >
                  {MODEL_LABELS[m]}
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
