import { type RefObject, useEffect, useRef, useState } from "react";
import { api } from "./api.ts";
import { type Ink, Mark, Marked, Sheet, Stamp, Thread } from "./objects.tsx";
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

export function Reviews({ canWork, isAdmin, first }: { canWork: boolean; isAdmin: boolean; first?: number }) {
  const { data, error, load } = useLoad<Row[]>("/api/reviews");
  const [open, setOpen] = useState<Review>();
  const [kind, setKind] = useState<Kind>("invoice");
  const show = async (id: number) => setOpen(await api<Review>(`/api/reviews/${id}`));
  useEffect(() => { if (first) void show(first).catch(() => {}); }, [first]);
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

const STAMP: Record<string, [string, Ink]> = { pay: ["Pay", "green"], hold: ["On hold", "red"], reply: ["Answered", "blue"], "hand over": ["To a person", "red"], escalate: ["Escalated", "red"], "false match": ["Not a match", "green"] };

/** The words on the original that a check is about, so they can be marked and tied to the record. */
function wordsFor(check: Check, input: string): string {
  const digits = check.found.match(/^Ends in (\d{4})$/)?.[1];
  const tries = digits ? [digits] : [check.found, check.found.replace(/^PO-/, ""), check.found.replace("$", ""), check.found.replace(/\.00$/, "")];
  return tries.find((t) => t && input.toLowerCase().includes(t.toLowerCase())) ?? "";
}

function Detail({ review: r, canWork, back }: { review: Review; canWork: boolean; back: () => void }) {
  const [picked, setPicked] = useState(Math.max(0, r.checks.findIndex((c) => c.result !== "ok")));
  const [note, setNote] = useState("");
  const [draft, setDraft] = useState(r.draft);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const [started] = useState(Date.now());
  const root = useRef<HTMLDivElement>(null);
  const spot = useRef<HTMLDivElement>(null);
  const check = r.checks[picked]!;
  const words = r.kind === "invoice" ? wordsFor(check, r.input) : "";
  const decide = async (decision: string) => {
    setBusy(true);
    try {
      await api(`/api/reviews/${r.id}/decide`, "POST", { decision, note, draft, seconds: (Date.now() - started) / 1000 });
      setTimeout(back, 900);
      return true;
    } catch (e) {
      setProblem((e as Error).message);
      setBusy(false);
      return false;
    }
  };
  const [main, other] = CHOICES[r.kind];
  const order = r.kind === "invoice" && r.advice === "hold" ? [other!, main!] : [main!, other!];
  const gap = r.kind === "ticket" && draft.includes("[[");
  const worry = !["pay", "reply", "looks different"].includes(r.advice);
  const tone = check.result === "unknown" ? "" : check.result === "problem" ? "bad" : "good";
  return (
    <main className="page wide" ref={root}>
      <button className="link" onClick={back}>All reviews</button>
      <h2>{r.title}</h2>
      <p className={worry ? "slip bad" : "slip"}><strong>{ADVICE[r.advice]}.</strong> {r.why}</p>
      <div className="evidence">
        {r.kind === "alert" ? <Cards review={r} spot={spot} /> : (
          <Sheet label="Original" className={r.kind === "invoice" ? "bill" : "message"} tilt={-0.6} head={<h3>{r.kind === "invoice" ? "The invoice" : "Their message"}</h3>}>
            {r.kind === "invoice" ? <Bill text={r.input} part={words} /> : <blockquote>{r.input}</blockquote>}
            {r.kind === "invoice" && <div className="spot" ref={spot} />}
            {r.kind === "invoice" && r.decision && <Mark word={STAMP[r.decision]![0]} ink={STAMP[r.decision]![1]} by={r.decided_by_name ?? ""} />}
          </Sheet>
        )}
        <div className="papers">
          {r.kind !== "alert" && (
            <div className="checks" role="group" aria-label="What was compared">
              {r.checks.map((c, i) => <button key={i} className={`check ${c.result}`} aria-pressed={i === picked} onClick={() => setPicked(i)} onMouseEnter={() => setPicked(i)}><span>{c.label}</span><b>{mark(r.kind, c.result)}</b></button>)}
            </div>
          )}
          {r.kind !== "alert" && (
            <aside className={`card record ${tone}`} aria-live="polite">
              <h3>{check.from}</h3>
              {r.kind === "ticket" && check.record.includes(check.found) ? <p><Marked text={check.record} part={check.found} /></p> : <p>{check.record}</p>}
              {r.kind === "invoice" && <p className="hint">The invoice says: {check.found}</p>}
            </aside>
          )}
          {r.kind === "ticket" && (
            <Sheet label="Reply" className="reply" tilt={0.5} head={<h3>Reply</h3>}>
              <textarea rows={9} aria-label="Reply" value={draft} readOnly={!canWork || r.status !== "pending"} onChange={(e) => setDraft(e.target.value)} />
              <div className="spot" ref={spot} />
              {r.decision && <Mark word={STAMP[r.decision]![0]} ink={STAMP[r.decision]![1]} by={r.decided_by_name ?? ""} />}
            </Sheet>
          )}
          {r.status !== "pending" ? <div className="card"><h3>{DONE[r.decision!]}</h3><p className="hint">By {r.decided_by_name}</p>{r.note && <p>{r.note}</p>}</div> : canWork && (
            <>
              {r.kind !== "ticket" && <label className="card reason">{r.kind === "alert" || r.advice === "hold" ? "Your reason" : "A note, if you want one"}<textarea rows={2} value={note} onChange={(e) => { setNote(e.target.value); setProblem(""); }} /></label>}
              {problem && <p className="slip bad" role="alert">{problem}</p>}
              <div className="tools">
                {order.map(([value, label]) => <Stamp key={value} label={label} word={STAMP[value]![0]} ink={STAMP[value]![1]} busy={busy} target={spot} locked={gap && value === "reply" ? "Fill the gap first" : undefined} onStamp={() => decide(value)} />)}
              </div>
              <p className="on-desk">{r.kind === "invoice" ? "This records the approval. No money moves." : r.kind === "ticket" ? "Nothing is sent. Copy the approved reply into your support tool." : "Your reason is kept with the evidence."}</p>
            </>
          )}
        </div>
      </div>
      {words && <Thread root={root} from=".bill mark" to=".record" tone={tone} watch={picked} />}
    </main>
  );
}

/** An invoice set out the way it was printed: who it is from, then its lines, with amounts to the right. */
function Bill({ text, part }: { text: string; part: string }) {
  const [first = "", ...rest] = text.split("\n").filter((l) => l.trim());
  const at = text.toLowerCase().lastIndexOf(part.toLowerCase());
  let seen = 0;
  const line = (l: string) => {
    const start = text.indexOf(l, seen);
    seen = start + l.length;
    // Mark one place only: the last one, which is where totals and accounts stand.
    return part && at >= start && at < start + l.length ? <Marked text={l} part={part} /> : l;
  };
  return (
    <div className="lines">
      <p className="from">{line(first)}</p>
      {rest.map((l, i) => <p key={i} className={/total/i.test(l) ? "sum" : ""}>{line(l)}</p>)}
    </div>
  );
}

/** Two identity cards side by side. A thread joins each pair of facts: red where they agree, because agreement is the worry. */
function Cards({ review: r, spot }: { review: Review; spot: RefObject<HTMLDivElement | null> }) {
  const root = useRef<HTMLDivElement>(null);
  const facts = (side: "found" | "record") => r.checks.map((c, i) => <div key={i} className={`fact-${side} f${i} ${c.result}`}><dt>{c.label}</dt><dd>{c[side]}</dd></div>);
  return (
    <div className="cards" ref={root}>
      <Sheet label="Customer" className="id" tilt={-1.1} head={<><Face name={r.checks[0]!.found} /><h3>Your customer</h3></>}><dl>{facts("found")}</dl></Sheet>
      <Sheet label="List entry" className="id listed" tilt={0.9} head={<><Face name="?" /><h3>{r.checks[0]!.from.split(":")[0]}</h3></>}>
        <dl>{facts("record")}</dl>
        <div className="spot" ref={spot} />
        {r.decision && <Mark word={STAMP[r.decision]![0]} ink={STAMP[r.decision]![1]} by={r.decided_by_name ?? ""} />}
      </Sheet>
      {r.checks.map((c, i) => <Thread key={i} root={root} from={`.fact-found.f${i} dd`} to={`.fact-record.f${i}`} tone={c.result === "problem" ? "bad" : c.result === "ok" ? "good" : ""} watch={r.id} />)}
    </div>
  );
}
const Face = ({ name }: { name: string }) => <span className="face" aria-hidden="true">{name === "?" ? "?" : name.split(/\s+/).map((p) => p[0]).slice(0, 2).join("")}</span>;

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
