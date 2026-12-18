import katex from "katex";
import { useShallow } from "zustand/react/shallow";
import { useStore } from "../store";

const EQ = katex.renderToString("u_t + u\\,u_x = \\nu\\,u_{xx}", { throwOnError: false });

export function TopBar() {
  const { connected, theme, isStatic } = useStore(
    useShallow((s) => ({ connected: s.connected, theme: s.theme, isStatic: s.isStatic })),
  );
  const toggleTheme = useStore((s) => s.toggleTheme);
  const toggleAdmire = useStore((s) => s.toggleAdmire);

  return (
    <header style={{ display: "flex", alignItems: "center", gap: 18, padding: "10px 18px", borderBottom: "1px solid var(--hairline)" }}>
      <span style={{ fontFamily: "var(--font-display)", fontWeight: 700, letterSpacing: "0.02em", fontSize: 19 }} className="accent-text">
        SHOCK LAB
      </span>
      <span style={{ color: "var(--muted)", fontSize: 15 }} dangerouslySetInnerHTML={{ __html: EQ }} />
      <span className="microlabel">Burgers · PINN → FNO → PINO</span>
      <div style={{ flex: 1 }} />
      <button onClick={toggleAdmire} style={{ fontSize: 11 }}>Admire the background</button>
      <button onClick={toggleTheme} style={{ fontSize: 11 }}>{theme === "paper" ? "◐ Studio" : "◑ Paper"}</button>
      {isStatic ? (
        <a
          href="https://github.com/VSLEGION/Fast-and-Fourierous"
          target="_blank"
          rel="noopener noreferrer"
          className="pill"
          style={{ color: "var(--muted)", textDecoration: "none" }}
        >
          ◆ in-browser · source ↗
        </a>
      ) : (
        <span className="pill" style={{ color: connected ? "var(--c-pino)" : "var(--accent-a)" }}>
          {connected ? "● live" : "○ offline"}
        </span>
      )}
    </header>
  );
}
