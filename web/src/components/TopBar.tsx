import { useShallow } from "zustand/react/shallow";
import { useStore } from "../store";
import { ParticleLogo } from "./ParticleLogo";

export function TopBar() {
  const { connected, theme, isStatic } = useStore(
    useShallow((s) => ({ connected: s.connected, theme: s.theme, isStatic: s.isStatic })),
  );
  const toggleTheme = useStore((s) => s.toggleTheme);
  const toggleAdmire = useStore((s) => s.toggleAdmire);

  return (
    <header style={{ display: "flex", alignItems: "center", gap: 18, padding: "12px 20px", borderBottom: "1px solid var(--hairline)" }}>
      <ParticleLogo />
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
