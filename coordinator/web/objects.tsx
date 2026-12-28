import { type CSSProperties, type PointerEvent, type ReactNode, type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
let top = 10;

/** A sheet of paper on the desk. Pick it up by its head and put it anywhere. On a phone it stays where it is. */
export function Sheet({ children, head, className = "", tilt = 0, label }: { children: ReactNode; head?: ReactNode; className?: string; tilt?: number; label?: string }) {
  const [at, setAt] = useState({ x: 0, y: 0 });
  const [held, setHeld] = useState(false);
  const [z, setZ] = useState<number>();
  const from = useRef<{ px: number; py: number; x: number; y: number }>(null);
  const down = (e: PointerEvent) => {
    if (e.button !== 0 || matchMedia("(max-width: 900px)").matches || (e.target as Element).closest("button, a, input, textarea, select")) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    from.current = { px: e.clientX, py: e.clientY, ...at };
    setZ(++top);
    setHeld(true);
  };
  const move = (e: PointerEvent) => {
    const f = from.current;
    if (f) setAt({ x: f.x + e.clientX - f.px, y: f.y + e.clientY - f.py });
  };
  const drop = () => { from.current = null; setHeld(false); };
  return (
    <section aria-label={label} className={`sheet ${className} ${held ? "held" : ""}`} style={{ "--x": `${at.x}px`, "--y": `${at.y}px`, "--tilt": `${tilt}deg`, zIndex: z } as CSSProperties}>
      {head && <header className="head" onPointerDown={down} onPointerMove={move} onPointerUp={drop} onPointerCancel={drop} onDoubleClick={() => setAt({ x: 0, y: 0 })} title="Drag to move. Double-click to put it back.">{head}</header>}
      {children}
    </section>
  );
}

export type Ink = "green" | "red" | "blue";
/** What a stamp leaves behind. */
export const Mark = ({ word, ink, by, fresh }: { word: string; ink: Ink; by?: string; fresh?: boolean }) => (
  <div className={`mark ${ink} ${fresh ? "fresh" : ""}`} role="img" aria-label={`Stamped ${word}${by ? `, ${by}` : ""}`}><b>{word}</b>{by && <span>{by}</span>}</div>
);

const HOLD = 520;
/**
 * The only way anything leaves the desk. Press and hold: the stamp travels to the paper, leaves its mark, then the work is done.
 * Keyboard and screen reader users press it like any other button. With `tap`, a plain click is enough, for steps that approve nothing.
 */
export function Stamp({ label, word, ink, locked, busy, tap, target, onStamp }: { label: string; word: string; ink: Ink; locked?: string; busy?: boolean; tap?: boolean; target: RefObject<HTMLElement | null>; onStamp: () => Promise<boolean> }) {
  const tool = useRef<HTMLSpanElement>(null);
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const [short, setShort] = useState(false);
  const [state, setState] = useState<"rest" | "press" | "away">("rest");
  const [landed, setLanded] = useState(false);
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; clearTimeout(timer.current); }; }, []);

  const go = async () => {
    if (state === "away" || busy || locked) return;
    setState("away");
    const paper = target.current;
    if (tool.current && paper && !calm()) {
      paper.scrollIntoView({ block: "nearest" });
      const a = tool.current.getBoundingClientRect();
      const b = paper.getBoundingClientRect();
      const [dx, dy] = [b.left + b.width / 2 - (a.left + a.width / 2), b.top + b.height / 2 - (a.top + a.height * 0.86)];
      const flight = tool.current.animate([
        { transform: "translate(0, 0)" },
        { transform: `translate(${dx * 0.55}px, ${Math.min(dy, 0) * 0.6 - 110}px) scale(1.16)`, offset: 0.45 },
        { transform: `translate(${dx}px, ${dy - 74}px) scale(1.16)`, offset: 0.76, easing: "cubic-bezier(.6,0,1,.6)" },
        { transform: `translate(${dx}px, ${dy}px) scale(1)` },
      ], { duration: 620, easing: "cubic-bezier(.4,0,.2,1)", fill: "forwards" });
      // The work must never wait on an animation the browser has paused or dropped.
      await Promise.race([flight.finished.catch(() => {}), new Promise((r) => setTimeout(r, 900))]);
      setLanded(true);
      paper.closest(".sheet")?.animate([{ translate: "0 0" }, { translate: "0 4px" }, { translate: "0 0" }], { duration: 160 });
      void tool.current?.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: `translate(${dx}px, ${dy - 90}px) scale(1.14)`, offset: 0.35 }, { transform: "translate(0, 0)" }], { duration: 560, delay: 140, easing: "cubic-bezier(.4,0,.2,1)", fill: "both" });
    } else setLanded(true);
    const [ok] = await Promise.all([onStamp(), new Promise((r) => setTimeout(r, calm() ? 0 : 720))]);
    if (!alive.current) return;
    if (!ok) setLanded(false);
    setState("rest");
    tool.current?.getAnimations().forEach((a) => a.cancel());
  };
  const press = (e: PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0 || locked || busy || state !== "rest") return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setState("press");
    setShort(false);
    timer.current = setTimeout(() => { timer.current = undefined; void go(); }, HOLD);
  };
  const release = (e: PointerEvent) => {
    if (timer.current === undefined) return;
    clearTimeout(timer.current);
    timer.current = undefined;
    if (tap && e.type === "pointerup") return void go();
    setState("rest");
    setShort(true);
  };
  return (
    <>
      <button className={`stamp ${ink} ${state} ${short ? "short" : ""}`} disabled={Boolean(locked) || busy} onPointerDown={press} onPointerUp={release} onPointerCancel={release} onClick={(e) => { if (e.detail === 0) void go(); }} aria-label={label} title={locked}>
        <span className="tool" ref={tool} aria-hidden="true"><Tool ink={ink} /></span>
        <svg className="ring" viewBox="0 0 36 36" aria-hidden="true"><circle cx="18" cy="18" r="15.9" pathLength="100" /></svg>
        <span className="says">{label}<small role={short ? "status" : undefined}>{locked ?? (tap ? "Click to start" : short ? "Keep holding until it lands" : "Press and hold")}</small></span>
      </button>
      {landed && target.current && <Landing on={target.current}><Mark word={word} ink={ink} fresh /></Landing>}
    </>
  );
}

import { createPortal } from "react-dom";
const Landing = ({ on, children }: { on: HTMLElement; children: ReactNode }) => createPortal(children, on);

/** A turned wooden handle on a rubber base, drawn once. */
function Tool({ ink }: { ink: Ink }) {
  const id = `wood-${ink}`;
  return (
    <svg viewBox="0 0 88 118">
      <defs>
        <linearGradient id={id} x1="0" x2="1"><stop offset="0" stopColor="#5b3219" /><stop offset=".22" stopColor="#a8683a" /><stop offset=".4" stopColor="#dca46c" /><stop offset=".62" stopColor="#96582e" /><stop offset="1" stopColor="#43230f" /></linearGradient>
        <linearGradient id={`${id}-b`} x1="0" x2="1"><stop offset="0" stopColor="#4a2a15" /><stop offset=".3" stopColor="#b57847" /><stop offset=".7" stopColor="#8a5029" /><stop offset="1" stopColor="#3c1f0d" /></linearGradient>
      </defs>
      <path d="M44 3c13 0 20 9 20 20 0 12-9 17-10 27-1 8 3 15 8 20H26c5-5 9-12 8-20-1-10-10-15-10-27C24 12 31 3 44 3Z" fill={`url(#${id})`} />
      <path d="M31 12c2-4 6-6 10-6" stroke="#ffe9cf" strokeWidth="3" strokeLinecap="round" fill="none" opacity=".75" />
      <path d="M33 47h22M31 52h26" stroke="#3c1f0d" strokeOpacity=".45" strokeWidth="1.4" />
      <rect x="12" y="69" width="64" height="24" rx="3" fill={`url(#${id}-b)`} />
      <path d="M13 73h62" stroke="#f0c493" strokeOpacity=".5" />
      <rect className="rubber" x="9" y="93" width="70" height="13" rx="2" />
      <rect x="9" y="102" width="70" height="5" rx="1.5" fill="#000" opacity=".3" />
    </svg>
  );
}

/** A thread from the words on one paper to the record on another, so you can follow a claim with your eyes. */
export function Thread({ root, from, to, tone = "", watch }: { root: RefObject<HTMLElement | null>; from: string; to: string; tone?: string; watch: unknown }) {
  const [line, setLine] = useState<{ d: string; a: [number, number]; b: [number, number] }>();
  const last = useRef("");
  const measure = useCallback(() => {
    const box = root.current?.getBoundingClientRect();
    const a = root.current?.querySelector(from)?.getClientRects();
    const b = root.current?.querySelector(to)?.getBoundingClientRect();
    if (!box || !a?.length || !b || matchMedia("(max-width: 900px)").matches) { if (last.current) { last.current = ""; setLine(undefined); } return; }
    const s = a[a.length - 1]!;
    const right = b.left + b.width / 2 >= s.left + s.width / 2;
    const p: [number, number] = [(right ? s.right + 11 : s.left - 11) - box.left, s.top + s.height / 2 - box.top];
    const q: [number, number] = [(right ? b.left - 13 : b.right + 13) - box.left, b.top + 14 - box.top];
    const sag = Math.max(14, Math.min(60, Math.hypot(q[0] - p[0], q[1] - p[1]) * 0.14));
    const d = `M${p[0].toFixed(1)} ${p[1].toFixed(1)}C${(p[0] + (q[0] - p[0]) * 0.35).toFixed(1)} ${(p[1] + (q[1] - p[1]) * 0.35 + sag).toFixed(1)} ${(p[0] + (q[0] - p[0]) * 0.7).toFixed(1)} ${(p[1] + (q[1] - p[1]) * 0.7 + sag).toFixed(1)} ${q[0].toFixed(1)} ${q[1].toFixed(1)}`;
    if (d !== last.current) { last.current = d; setLine({ d, a: p, b: q }); }
  }, [root, from, to]);
  useLayoutEffect(measure, [measure, watch]);
  useEffect(() => {
    // Sheets can be dragged and boxes resized, so follow them while the thread is on screen.
    let id = requestAnimationFrame(function tick() { measure(); id = requestAnimationFrame(tick); });
    return () => cancelAnimationFrame(id);
  }, [measure]);
  if (!line) return null;
  return (
    <svg className={`thread ${tone}`} aria-hidden="true">
      <path className="shade" d={line.d} transform="translate(2 5)" />
      <path key={String(watch)} className="line" d={line.d} pathLength={1} />
      {[line.a, line.b].map(([x, y], i) => <g key={i} transform={`translate(${x} ${y})`}><circle className="shade" cx="2" cy="4" r="6" /><circle className="pin" r="6" /><circle cx="-2" cy="-2" r="1.8" fill="#fff" opacity=".8" /></g>)}
    </svg>
  );
}

/** The same words, with one part highlighted as if by a marker pen. */
export function Marked({ text, part, name = "found" }: { text: string; part: string; name?: string }) {
  const at = part ? text.toLowerCase().indexOf(part.toLowerCase()) : -1;
  return at < 0 ? <>{text}</> : <>{text.slice(0, at)}<mark key={part} className={name}>{text.slice(at, at + part.length)}</mark>{text.slice(at + part.length)}</>;
}
