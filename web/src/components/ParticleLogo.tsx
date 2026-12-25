// "SHOCK LAB" wordmark: a smooth anti-aliased text logo with a flowing
// orange->purple gradient at rest, that shatters into flying particles only in a
// bubble around the cursor (and reassembles when it leaves). Pure <canvas>,
// no deps. Respects reduced-motion (static smooth text, no interaction).
import { useEffect, useRef } from "react";

type RGB = [number, number, number];

// Two-colour flowing gradient: orange <-> purple (site --accent-a / --accent-b).
const STOPS: RGB[] = [
  [255, 122, 26], // orange
  [123, 92, 255], // purple
];
function grad(u: number): RGB {
  const n = STOPS.length;
  const f = (((u % 1) + 1) % 1) * n;
  const i = Math.floor(f);
  const t = f - i;
  const a = STOPS[i % n];
  const b = STOPS[(i + 1) % n];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

interface P {
  x: number;
  y: number;
  hx: number;
  hy: number;
  px: number; // previous position (for the wispy trail)
  py: number;
}

interface Props {
  text?: string;
  fontSize?: number;
  gap?: number;
}

export function ParticleLogo({ text = "SHOCK LAB", fontSize = 38, gap = 2 }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const mouse = useRef({ x: -9999, y: -9999 });

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const PAD = 14;
    const DOT = 2.2;
    const HOME = 0.16; // ease back to home
    const R_MOUSE = 48; // cursor bubble radius
    const PUSH = 11;
    const font = `800 ${fontSize}px "Geist", system-ui, sans-serif`;

    let raf = 0;
    let cancelled = false;
    let parts: P[] = [];
    let W = 0;
    let H = 0;
    let baseline = 0;

    const onMove = (e: MouseEvent) => {
      const r = canvas.getBoundingClientRect();
      mouse.current = { x: e.clientX - r.left, y: e.clientY - r.top };
    };
    const onLeave = () => {
      mouse.current = { x: -9999, y: -9999 };
    };

    // flowing orange<->purple gradient across the wordmark
    const textGradient = (t: number): CanvasGradient => {
      const g = ctx.createLinearGradient(0, 0, W, 0);
      const N = 8;
      for (let i = 0; i <= N; i++) {
        const u = i / N;
        const [r, gg, b] = grad(u * 0.85 + t * 0.06);
        g.addColorStop(u, `rgb(${r | 0},${gg | 0},${b | 0})`);
      }
      return g;
    };

    const build = () => {
      if (cancelled) return;
      ctx.font = font;
      const m = ctx.measureText(text);
      const ascent = m.actualBoundingBoxAscent || fontSize * 0.72;
      const descent = m.actualBoundingBoxDescent || fontSize * 0.1;
      const textW = Math.ceil(m.width);
      const textH = Math.ceil(ascent + descent);
      W = textW + PAD * 2;
      H = textH + PAD * 2;
      baseline = PAD + ascent;

      canvas.style.width = W + "px";
      canvas.style.height = H + "px";
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const off = document.createElement("canvas");
      off.width = canvas.width;
      off.height = canvas.height;
      const octx = off.getContext("2d", { willReadFrequently: true });
      if (!octx) return;
      octx.setTransform(dpr, 0, 0, dpr, 0, 0);
      octx.font = font;
      octx.textBaseline = "alphabetic";
      octx.fillStyle = "#fff";
      octx.fillText(text, PAD, baseline);
      const data = octx.getImageData(0, 0, off.width, off.height).data;

      parts = [];
      for (let y = 0; y < H; y += gap) {
        for (let x = 0; x < W; x += gap) {
          const sx = Math.min(off.width - 1, Math.round(x * dpr));
          const sy = Math.min(off.height - 1, Math.round(y * dpr));
          if ((data[(sy * off.width + sx) * 4 + 3] || 0) > 128) {
            parts.push({ x, y, hx: x, hy: y, px: x, py: y }); // start settled -> looks like plain text
          }
        }
      }
    };

    const drawStatic = () => {
      ctx.clearRect(0, 0, W, H);
      ctx.font = font;
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = textGradient(0);
      ctx.fillText(text, PAD, baseline);
    };

    const frame = (now: number) => {
      if (cancelled) return;
      const t = now / 1000;
      const mx = mouse.current.x;
      const my = mouse.current.y;
      const hovering = mx > -1000;

      // physics
      let anyDisplaced = false;
      for (const p of parts) {
        if (hovering) {
          const dx = p.x - mx;
          const dy = p.y - my;
          const d2 = dx * dx + dy * dy;
          if (d2 < R_MOUSE * R_MOUSE) {
            const d = Math.sqrt(d2) || 0.001;
            const f = ((R_MOUSE - d) / R_MOUSE) * PUSH;
            p.x += (dx / d) * f;
            p.y += (dy / d) * f;
          }
        }
        p.x += (p.hx - p.x) * HOME;
        p.y += (p.hy - p.y) * HOME;
        if (!anyDisplaced) {
          const ex = p.x - p.hx;
          const ey = p.y - p.hy;
          if (ex * ex + ey * ey > 4) anyDisplaced = true;
        }
      }

      // 1) smooth text
      ctx.clearRect(0, 0, W, H);
      ctx.font = font;
      ctx.textBaseline = "alphabetic";
      ctx.fillStyle = textGradient(t);
      ctx.fillText(text, PAD, baseline);

      // 2) only when disturbed: punch a soft hole + draw the flying particles
      if (hovering || anyDisplaced) {
        if (hovering) {
          const rg = ctx.createRadialGradient(mx, my, 0, mx, my, R_MOUSE);
          rg.addColorStop(0, "rgba(0,0,0,1)");
          rg.addColorStop(0.72, "rgba(0,0,0,1)");
          rg.addColorStop(1, "rgba(0,0,0,0)");
          ctx.globalCompositeOperation = "destination-out";
          ctx.fillStyle = rg;
          ctx.fillRect(mx - R_MOUSE, my - R_MOUSE, R_MOUSE * 2, R_MOUSE * 2);
          ctx.globalCompositeOperation = "source-over";
        }
        const TAU = Math.PI * 2;
        const r = DOT / 2;
        ctx.lineCap = "round";
        for (const p of parts) {
          const ex = p.x - p.hx;
          const ey = p.y - p.hy;
          const disp2 = ex * ex + ey * ey;
          if (disp2 <= 4) {
            p.px = p.x;
            p.py = p.y;
            continue; // settled -> covered by the smooth text
          }
          const [R, G, B] = grad((p.hx / W) * 0.85 + t * 0.06);
          const col = `${R | 0},${G | 0},${B | 0}`;
          // chromatic offset grows with how far the particle has been flung
          const off = Math.min(3.5, Math.sqrt(disp2) * 0.14);

          // slight wispy trail
          ctx.globalAlpha = 0.2;
          ctx.strokeStyle = `rgb(${col})`;
          ctx.lineWidth = DOT * 0.85;
          ctx.beginPath();
          ctx.moveTo(p.px, p.py);
          ctx.lineTo(p.x, p.y);
          ctx.stroke();

          // chromatic aberration: red / cyan fringes split horizontally
          ctx.globalAlpha = 0.55;
          ctx.fillStyle = "rgb(255,40,70)";
          ctx.beginPath();
          ctx.arc(p.x - off, p.y, r, 0, TAU);
          ctx.fill();
          ctx.fillStyle = "rgb(0,175,255)";
          ctx.beginPath();
          ctx.arc(p.x + off, p.y, r, 0, TAU);
          ctx.fill();

          // true-colour core on top
          ctx.globalAlpha = 1;
          ctx.fillStyle = `rgb(${col})`;
          ctx.beginPath();
          ctx.arc(p.x, p.y, r, 0, TAU);
          ctx.fill();

          p.px = p.x;
          p.py = p.y;
        }
        ctx.globalAlpha = 1;
      }

      raf = requestAnimationFrame(frame);
    };

    const go = () => {
      build();
      if (cancelled) return;
      if (reduce) {
        drawStatic();
        return;
      }
      canvas.addEventListener("mousemove", onMove);
      canvas.addEventListener("mouseleave", onLeave);
      raf = requestAnimationFrame(frame);
    };

    if (document.fonts && document.fonts.load) {
      document.fonts.load(font, text).then(go).catch(go);
    } else {
      go();
    }

    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
      canvas.removeEventListener("mousemove", onMove);
      canvas.removeEventListener("mouseleave", onLeave);
    };
  }, [text, fontSize, gap]);

  return <canvas ref={ref} role="img" aria-label={text} style={{ display: "block" }} />;
}
