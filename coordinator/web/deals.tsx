import { useEffect, useRef, useState } from "react";
import { api } from "./api.ts";
import { Stamp } from "./objects.tsx";
import { Page, useLoad } from "./pages.tsx";

interface Deal { id: number; name: string; company: string | null; stage: string; amount: number | null; next_step: string; waiting: number | null; last: number | null }
interface Item { kind: string; text: string; quote: string; due: string | null }
interface Write { id: number; kind: string; status: string; error: string | null }
interface FollowUp {
  id: number; version: number; status: string; deal: string; company: string | null; call_date: string; notes: string; items: Item[]; subject: string; email: string;
  source: string; needs_care: boolean; dropped: number; created_by: string; next_step: string; contact_name: string | null; contact_email: string | null; writes: Write[];
}
const KIND: Record<string, string> = { we_owe: "We owe", they_owe: "They owe", meeting: "Next meeting", blocker: "Could block it", budget: "Budget" };
const WRITE: Record<string, string> = { note: "Note on the deal", task: "Task", next_step: "Next step", gmail_draft: "Email draft" };
const STATE: Record<string, string> = { queued: "On its way", working: "On its way", done: "Done", failed: "Not written", unsure: "Check HubSpot", not_connected: "Not connected" };
const isTask = (kind: string) => kind === "we_owe" || kind === "meeting";
const today = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };

function Notes({ text, quote }: { text: string; quote: string }) {
  const mark = useRef<HTMLElement>(null);
  useEffect(() => { void mark.current?.scrollIntoView({ block: "nearest" }); }, [quote]);
  const at = quote ? text.toLowerCase().indexOf(quote.toLowerCase()) : -1;
  return <blockquote>{at < 0 ? text : <>{text.slice(0, at)}<mark ref={mark}>{text.slice(at, at + quote.length)}</mark>{text.slice(at + quote.length)}</>}</blockquote>;
}

function Review({ id, canWork, close }: { id: number; canWork: boolean; close: () => void }) {
  const { data: f, error, load } = useLoad<FollowUp>(`/api/follow-ups/${id}`);
  const [items, setItems] = useState<(Item & { keep: boolean })[]>([]);
  const [mail, setMail] = useState({ subject: "", email: "" });
  const [typed, setTyped] = useState(false);
  const [to, setTo] = useState({ hubspot: true, gmail: true });
  const [picked, setPicked] = useState(0);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const opened = useRef(Date.now());
  const spot = useRef<HTMLDivElement>(null);
  const key = f ? `${f.id}/${f.version}/${f.status}` : "";
  useEffect(() => {
    if (!f) return;
    setItems(f.items.map((i) => ({ ...i, keep: true })));
    setMail({ subject: f.subject, email: f.email });
    setTo({ hubspot: f.items.length > 0, gmail: Boolean(f.contact_email) });
  }, [key]);
  const moving = f?.writes.some((w) => w.status === "queued" || w.status === "working");
  useEffect(() => {
    if (!moving) return;
    const timer = setInterval(() => void load(), 1500);
    return () => clearInterval(timer);
  }, [moving, load]);
  if (!f) return <Page title="Follow-up"><p className="hint">{error || "Loading"}</p></Page>;

  const pending = f.status === "pending";
  const editable = pending && canWork;
  const change = async (index: number, part: Partial<Item & { keep: boolean }>) => {
    const next = items.map((i, n) => (n === index ? { ...i, ...part } : i));
    setItems(next);
    // Keep the email in step with the list, until the person writes in it themselves.
    if (!typed && part.due === undefined) await api<{ subject: string; email: string }>(`/api/follow-ups/${id}/email`, "POST", { items: next.filter((i) => i.keep).map(({ kind, text }) => ({ kind, text })) }).then(setMail, () => {});
  };
  const run = async (work: () => Promise<unknown>) => {
    setBusy(true);
    setProblem("");
    try { await work(); await load(); return true; } catch (e) { setProblem((e as Error).message); return false; } finally { setBusy(false); }
  };
  const seconds = () => (Date.now() - opened.current) / 1000;
  const kept = items.map((i, index) => ({ ...i, index })).filter((i) => i.keep);
  const undated = to.hubspot && kept.some((i) => isTask(i.kind) && !i.due);

  return (
    <main className="page wide">
      <button className="link" onClick={close}>All deals</button>
      <h2>{f.deal}</h2>
      {f.needs_care && pending && <p className="notice bad">Read this one closely. {f.source.startsWith("rules") ? "Simple rules read it, not the model." : ""}</p>}
      {problem && <p className="notice bad" role="alert">{problem}</p>}
      <div className="brief">
        <div className="stack paper">
          {items.length === 0 && <p className="hint">Nothing was promised or decided in these notes.</p>}
          <ul className="found">
            {items.map((i, n) => (
              <li key={n} className={`${i.keep ? "" : "off"} ${n === picked ? "on" : ""}`} onFocus={() => setPicked(n)} onClick={() => setPicked(n)}>
                {editable && <input type="checkbox" checked={i.keep} aria-label={`Keep: ${i.text}`} onChange={(e) => void change(n, { keep: e.target.checked })} />}
                <div>
                  <span className="tag">{KIND[i.kind]}</span>
                  {editable ? <input value={i.text} aria-label={KIND[i.kind]} disabled={!i.keep} onChange={(e) => setItems(items.map((x, m) => (m === n ? { ...x, text: e.target.value } : x)))} onBlur={(e) => { if (e.target.value !== f.items[n]!.text) void change(n, { text: e.target.value }); }} /> : <strong>{i.text}</strong>}
                </div>
                {(isTask(i.kind) || i.due) && (editable ? <input type="date" className={i.keep && isTask(i.kind) && !i.due ? "need" : ""} aria-label="Day" disabled={!i.keep} value={i.due ?? ""} onChange={(e) => void change(n, { due: e.target.value || null })} /> : <span className="tag">{i.due}</span>)}
              </li>
            ))}
          </ul>
          {pending ? (
            <div className="next">
              <div className="spot" ref={spot} />
              <label>Email to {f.contact_name ?? "the customer"}<input value={mail.subject} disabled={!editable || !to.gmail} onChange={(e) => { setTyped(true); setMail({ ...mail, subject: e.target.value }); }} /></label>
              <textarea rows={11} aria-label="Email" value={mail.email} disabled={!editable || !to.gmail} onChange={(e) => { setTyped(true); setMail({ ...mail, email: e.target.value }); }} />
              {editable && (
                <>
                  <div className="ticks">
                    <label><input type="checkbox" checked={to.hubspot} onChange={(e) => setTo({ ...to, hubspot: e.target.checked })} />Update HubSpot</label>
                    <label><input type="checkbox" checked={to.gmail} disabled={!f.contact_email} onChange={(e) => setTo({ ...to, gmail: e.target.checked })} />Create email draft</label>
                  </div>
                  <div className="actions">
                    <Stamp label="Approve follow-up" word="Approved" ink="green" busy={busy} target={spot} locked={undated ? "Pick the missing day first" : !to.hubspot && !to.gmail ? "Pick where it goes" : undefined} onStamp={() => run(() => api(`/api/follow-ups/${id}/approve`, "POST", { version: f.version, seconds: seconds(), items: kept.map(({ index, text, due }) => ({ index, text, due })), ...mail, sendTo: to }).then(() => new Promise((r) => setTimeout(r, 700))))} />
                    <button disabled={busy} onClick={() => void run(() => api(`/api/follow-ups/${id}/dismiss`, "POST", { version: f.version, seconds: seconds() }).then(close))}>Dismiss</button>
                  </div>
                </>
              )}
            </div>
          ) : (
            <ul className="rows">
              {f.writes.map((w) => (
                <li key={w.id}>
                  <div><strong>{WRITE[w.kind]}</strong>{w.error && <span>{w.error}</span>}</div>
                  <span className="actions"><span className={`tag ${["failed", "unsure"].includes(w.status) ? "care" : ""}`}>{STATE[w.status]}</span>
                    {canWork && ["failed", "unsure"].includes(w.status) && <button disabled={busy} onClick={() => void run(() => api(`/api/writes/${w.id}/retry`, "POST"))}>Try again</button>}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
        <aside className="proof" aria-live="polite">
          <h3>Call notes, {f.call_date}</h3>
          <Notes text={f.notes} quote={items[picked]?.quote ?? ""} />
          <p className="hint">Prepared by {f.created_by.replace("agent:", "")}{f.dropped ? `. ${f.dropped} unproven ${f.dropped === 1 ? "item" : "items"} removed` : ""}.</p>
        </aside>
      </div>
    </main>
  );
}

export function Deals({ canWork, openBrief }: { canWork: boolean; openBrief: (id: number) => void }) {
  const { data, error, load } = useLoad<{ connected: boolean; deals: Deal[] }>("/api/deals");
  const [open, setOpen] = useState<number>();
  const [writing, setWriting] = useState<number>();
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const run = async (work: () => Promise<unknown>) => {
    setBusy(true);
    setProblem("");
    try { await work(); } catch (e) { setProblem((e as Error).message); } finally { setBusy(false); }
  };
  if (open) return <Review key={open} id={open} canWork={canWork} close={() => { setOpen(undefined); void load(); }} />;
  return (
    <Page title="Deals">
      {(error || problem) && <p className="notice bad" role="alert">{error || problem}</p>}
      {data?.connected && canWork && <div className="actions"><button disabled={busy} onClick={() => void run(async () => { await api("/api/deals/sync", "POST"); await load(); })}>Refresh from HubSpot</button></div>}
      {data?.deals.length === 0 && <p className="hint">{data.connected ? "Refresh to bring in your open deals." : "Connect HubSpot to see your deals here."}</p>}
      <ul className="rows">
        {data?.deals.map((d) => (
          <li key={d.id} className={writing === d.id ? "tall" : ""}>
            <div><strong>{d.name}</strong><span>{[d.amount && `$${d.amount.toLocaleString()}`, d.next_step ? `Next: ${d.next_step}` : "No next step"].filter(Boolean).join(". ")}</span></div>
            <span className="actions">
              {d.last && !d.waiting && <button onClick={() => setOpen(d.last!)}>Last follow-up</button>}
              {canWork && <button disabled={busy} onClick={() => void run(async () => openBrief((await api<{ id: number }>(`/api/deals/${d.id}/brief`, "POST")).id))}>Before a call</button>}
              {d.waiting ? <button className="primary" onClick={() => setOpen(d.waiting!)}>Review follow-up</button> : canWork && <button onClick={() => setWriting(writing === d.id ? undefined : d.id)}>After a call</button>}
            </span>
            {writing === d.id && (
              <form className="quick" onSubmit={(e) => { e.preventDefault(); const f = new FormData(e.currentTarget); void run(async () => { const r = await api<{ id: number }>(`/api/deals/${d.id}/follow-up`, "POST", { callDate: f.get("date"), notes: f.get("notes") }); setWriting(undefined); setOpen(r.id); }); }}>
                <label className="wide">Your notes<textarea name="notes" rows={5} required minLength={10} autoFocus /></label>
                <label>Call date<input name="date" type="date" defaultValue={today()} max={today()} required /></label>
                <button className="primary" disabled={busy}>{busy ? "Reading" : "Prepare follow-up"}</button>
              </form>
            )}
          </li>
        ))}
      </ul>
    </Page>
  );
}
