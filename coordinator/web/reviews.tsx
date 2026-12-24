import { useState } from "react";
import { api } from "./api.ts";
import { Page, QuickForm, useLoad } from "./pages.tsx";

type Kind = "invoice" | "ticket" | "alert";
interface Row { id: number; kind: Kind; title: string; advice: string; status: string; decision: string | null }
interface Check { label: string; result: "ok" | "problem" | "unknown"; found: string; record: string; from: string }
interface Review extends Row { input: string; checks: Check[]; why: string; draft: string; note: string; source: string; decided_by_name: string | null }
interface Records { vendors: { id: number; name: string; bank_last4: string }[]; orders: { number: string; vendor: string; cents: number; received: boolean }[]; articles: { id: number; title: string }[]; listed: { id: number; name: string; source: string }[] }

const KIND: Record<Kind, string> = { invoice: "Invoice", ticket: "Support", alert: "Screening" };
const ADVICE: Record<string, string> = { pay: "Ready to pay", hold: "Hold", reply: "Answer ready", "hand over": "Needs a person", escalate: "Possible match", "ask for more": "Not enough to decide", "looks different": "Looks different" };
const CHOICES: Record<Kind, [string, string][]> = {
  invoice: [["pay", "Approve for payment"], ["hold", "Hold"]],
  ticket: [["reply", "Approve reply"], ["hand over", "Hand to support"]],
  alert: [["escalate", "Escalate"], ["false match", "Not the same person"]],
};
const DONE: Record<string, string> = { pay: "Approved for payment", hold: "On hold", reply: "Reply approved", "hand over": "Handed to support", escalate: "Escalated", "false match": "Not the same person" };
/** On an alert, a similar record is the worry. Elsewhere, a mismatch is. */
const mark = (kind: Kind, r: Check["result"]) => (r === "unknown" ? "Not known" : kind === "alert" ? (r === "problem" ? "Alike" : "Different") : r === "ok" ? "Fine" : "Check");

export function Reviews({ canWork, isAdmin }: { canWork: boolean; isAdmin: boolean }) {
  const { data, error, load } = useLoad<Row[]>("/api/reviews");
  const [open, setOpen] = useState<Review>();
  const [kind, setKind] = useState<Kind>("invoice");
  const show = async (id: number) => setOpen(await api<Review>(`/api/reviews/${id}`));
  if (open) return <Detail key={open.id} review={open} canWork={canWork} back={() => { setOpen(undefined); void load(); }} />;
  const waiting = data?.filter((r) => r.status === "pending") ?? [];
  const decided = data?.filter((r) => r.status !== "pending") ?? [];
  const list = (rows: Row[]) => (
    <ul className="rows">{rows.map((r) => (
      <li key={r.id}>
        <div><strong>{r.title}</strong><span>{KIND[r.kind]}, {(r.decision ? DONE[r.decision]! : ADVICE[r.advice]!).toLowerCase()}</span></div>
        <button onClick={() => void show(r.id)}>{r.status === "pending" ? "Review" : "Open"}</button>
      </li>
    ))}</ul>
  );
  return (
    <Page title="Reviews">
      {error && <p className="notice bad" role="alert">{error}</p>}
      {data && waiting.length === 0 && <p className="hint">Nothing is waiting.</p>}
      {list(waiting)}
      {canWork && (
        <>
          <h3>Check something new</h3>
          <div className="actions" role="group" aria-label="What to check">{(Object.keys(KIND) as Kind[]).map((k) => <button key={k} className={k === kind ? "on" : ""} aria-pressed={k === kind} onClick={() => setKind(k)}>{KIND[k]}</button>)}</div>
          <QuickForm key={kind} label="Check it" url="/api/reviews" done={(r) => void show(r.id)} build={(f) => (kind === "alert" ? { kind, name: f.get("name"), born: f.get("born"), country: f.get("country") } : { kind, text: f.get("text") })}>
            {kind === "alert" ? (
              <>
                <label>Customer name<input name="name" required /></label>
                <label>Born<input name="born" placeholder="1980-04-23 or 1980" /></label>
                <label>Country<input name="country" /></label>
              </>
            ) : <label className="wide">{kind === "invoice" ? "Text of the invoice" : "Customer's message"}<textarea name="text" rows={6} required /></label>}
          </QuickForm>
        </>
      )}
      {decided.length > 0 && <><h3>Decided</h3>{list(decided)}</>}
      {isAdmin && <RecordForms />}
    </Page>
  );
}

function Detail({ review: r, canWork, back }: { review: Review; canWork: boolean; back: () => void }) {
  const firstWorry = r.checks.findIndex((c) => c.result !== "ok");
  const [picked, setPicked] = useState(Math.max(0, firstWorry));
  const [note, setNote] = useState("");
  const [draft, setDraft] = useState(r.draft);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const [started] = useState(Date.now());
  const check = r.checks[picked];
  const decide = async (decision: string) => {
    setBusy(true);
    try {
      await api(`/api/reviews/${r.id}/decide`, "POST", { decision, note, draft, seconds: (Date.now() - started) / 1000 });
      back();
    } catch (e) {
      setProblem((e as Error).message);
      setBusy(false);
    }
  };
  const needsReason = r.kind === "alert" || (r.kind === "invoice" && r.advice === "hold");
  const [main, other] = CHOICES[r.kind];
  const order = r.kind === "invoice" && r.advice === "hold" ? [other!, main!] : [main!, other!];
  return (
    <main className="page wide">
      <button className="link" onClick={back}>All reviews</button>
      <h2>{r.title}</h2>
      <p className={r.advice === "pay" || r.advice === "reply" || r.advice === "looks different" ? "notice" : "notice bad"}><strong>{ADVICE[r.advice]}.</strong> {r.why}</p>
      <div className="brief">
        <div className="stack">
          <section>
            <h3>What was compared</h3>
            {r.checks.map((c, i) => <button key={i} className="fact check" aria-pressed={i === picked} onClick={() => setPicked(i)}><span>{c.label}</span><b className={c.result}>{mark(r.kind, c.result)}</b></button>)}
          </section>
          <section><h3>{r.kind === "alert" ? "Customer" : "Original"}</h3><blockquote className="original">{r.input}</blockquote></section>
        </div>
        <div className="stack">
          {check && (
            <aside className="proof still" aria-live="polite">
              <h3>{check.label}</h3>
              <dl><dt>{r.kind === "ticket" ? "Used" : r.kind === "alert" ? "Customer" : "Invoice says"}</dt><dd>{check.found}</dd><dt>{check.from}</dt><dd>{check.record}</dd></dl>
            </aside>
          )}
          {r.status !== "pending" ? (
            <div className="next"><h3>{DONE[r.decision!]}</h3><p className="hint">By {r.decided_by_name}</p>{r.note && <p>{r.note}</p>}{r.decision === "reply" && <blockquote className="original">{r.draft}</blockquote>}</div>
          ) : canWork && (
            <div className="next">
              {r.kind === "ticket" && <label>Reply<textarea rows={8} value={draft} onChange={(e) => setDraft(e.target.value)} /></label>}
              {r.kind !== "ticket" && <label>{needsReason ? "Reason" : "Note, if you want one"}<textarea rows={3} value={note} onChange={(e) => setNote(e.target.value)} /></label>}
              {problem && <p className="error" role="alert">{problem}</p>}
              <div className="actions">{order.map(([value, label], i) => <button key={value} className={i === 0 ? "primary" : ""} disabled={busy} onClick={() => void decide(value)}>{label}</button>)}</div>
              <p className="hint">{r.kind === "invoice" ? "This records the approval. No money moves." : r.kind === "ticket" ? "Nothing is sent. Copy the approved reply into your support tool." : "Your reason is kept with the evidence."}</p>
            </div>
          )}
        </div>
      </div>
    </main>
  );
}

function RecordForms() {
  const { data, load } = useLoad<Records>("/api/records");
  if (!data) return null;
  return (
    <details>
      <summary>Records used for checking</summary>
      <h3>Vendors</h3>
      <p className="hint">{data.vendors.map((v) => v.name).join(", ") || "None yet"}</p>
      <QuickForm label="Add vendor" url="/api/records" done={load} build={(f) => ({ type: "vendor", name: f.get("name"), bankLast4: f.get("bank") })}>
        <label>Name<input name="name" required /></label><label>Last 4 of bank account<input name="bank" inputMode="numeric" maxLength={4} required /></label>
      </QuickForm>
      <h3>Purchase orders</h3>
      <ul className="rows">{data.orders.map((o) => <li key={o.number}><div><strong>{o.number}</strong><span>{o.vendor}, ${(o.cents / 100).toLocaleString()}, {o.received ? "received" : "not received"}</span></div>{!o.received && <button onClick={() => void api("/api/records/received", "POST", { number: o.number }).then(load)}>Mark received</button>}</li>)}</ul>
      {data.vendors.length > 0 && <QuickForm label="Add order" url="/api/records" done={load} build={(f) => ({ type: "order", number: f.get("number"), vendorId: Number(f.get("vendor")), amount: Number(f.get("amount")) })}>
        <label>Number<input name="number" placeholder="PO-1070" required /></label><label>Vendor<select name="vendor">{data.vendors.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}</select></label><label>Amount ($)<input name="amount" type="number" min="0.01" step="0.01" required /></label>
      </QuickForm>}
      <h3>Help articles</h3>
      <p className="hint">{data.articles.map((a) => a.title).join(", ") || "None yet"}</p>
      <QuickForm label="Add article" url="/api/records" done={load} build={(f) => ({ type: "article", title: f.get("title"), body: f.get("body") })}>
        <label className="wide">Title<input name="title" required /></label><label className="wide">Text<textarea name="body" rows={3} required /></label>
      </QuickForm>
      <h3>Screening list</h3>
      <p className="hint">{data.listed.map((l) => l.name).join(", ") || "None yet"}</p>
      <QuickForm label="Add entry" url="/api/records" done={load} build={(f) => ({ type: "listed", name: f.get("name"), born: f.get("born"), country: f.get("country"), source: f.get("source"), aliases: (f.get("aliases") as string).split(",").map((s) => s.trim()).filter(Boolean) })}>
        <label>Name<input name="name" required /></label><label>Other names, with commas<input name="aliases" /></label><label>Born<input name="born" placeholder="1968 or 1968-03-14" /></label><label>Country<input name="country" /></label><label>List<input name="source" required /></label>
      </QuickForm>
    </details>
  );
}
