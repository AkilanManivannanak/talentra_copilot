import { useCallback, useEffect, useRef, useState } from "react";
import { type Detail, type QueueItem, api } from "./api.ts";

export const INTENT: Record<string, string> = { confirm: "Accepts a time", reschedule: "Needs new times", decline: "Withdrawing", question: "Has a question", unclear: "Needs a person", offer: "First invite" };
const EFFECT: Record<string, string> = { book: "Books the interview", offer: "Offers these times", withdraw: "Closes the application", reply: "Sends a reply only", none: "Sends a reply only" };
const VERB: Record<string, string> = { book: "Approve booking", offer: "Approve times", withdraw: "Approve and close", reply: "Approve reply", none: "Approve reply" };
const GAP = "[[write the answer here]]";

/** The candidate's message, with the words the agent relied on marked. Selecting text offers it as a phrase to teach. */
function Message({ body, quote, onSelect }: { body: string; quote: string; onSelect: (text: string) => void }) {
  const at = quote ? body.toLowerCase().indexOf(quote.toLowerCase()) : -1;
  return (
    <blockquote onMouseUp={() => onSelect(getSelection()?.toString().trim() ?? "")}>
      {at < 0 ? body : <>{body.slice(0, at)}<mark>{body.slice(at, at + quote.length)}</mark>{body.slice(at + quote.length)}</>}
    </blockquote>
  );
}

export function Desk({ queue, refresh, canWork, selected, select }: { queue: QueueItem[]; refresh: () => Promise<void>; canWork: boolean; selected?: number; select: (id?: number) => void }) {
  const [detail, setDetail] = useState<Detail>();
  const [draft, setDraft] = useState("");
  const [fixing, setFixing] = useState(false);
  const [phrase, setPhrase] = useState("");
  const [notice, setNotice] = useState<{ text: string; bad?: boolean }>();
  const [busy, setBusy] = useState(false);
  const opened = useRef(Date.now());
  const box = useRef<HTMLTextAreaElement>(null);
  const current = selected ?? queue[0]?.id;

  const load = useCallback(async (id: number) => {
    const d = await api<Detail>(`/api/proposals/${id}`);
    setDetail(d);
    setDraft(d.draft);
    setFixing(false);
    setPhrase("");
  }, []);
  useEffect(() => {
    opened.current = Date.now();
    if (current) void load(current).catch((e: Error) => setNotice({ text: e.message, bad: true }));
    else setDetail(undefined);
  }, [current, load]);

  const seconds = () => (Date.now() - opened.current) / 1000;
  const run = async (work: () => Promise<string>, next = true) => {
    setBusy(true);
    try {
      const text = await work();
      if (next) {
        const i = queue.findIndex((q) => q.id === current);
        select((queue[i + 1] ?? queue.find((q) => q.id !== current))?.id);
      }
      await refresh();
      setNotice({ text });
    } catch (e) {
      setNotice({ text: (e as Error).message, bad: true });
    } finally {
      setBusy(false);
    }
  };
  const approve = () => run(async () => {
    const { outbox } = await api<{ outbox: { status: string }[] }>(`/api/proposals/${detail!.id}/approve`, "POST", { version: detail!.version, draft, seconds: seconds() });
    const failed = outbox.some((o) => o.status === "failed");
    if (failed) throw new Error("Approved, but an outside tool did not answer. Retry it from History.");
    return outbox.some((o) => o.status === "done") ? "Approved. The draft is in Gmail." : "Approved. No outside tools are connected, so nothing was sent.";
  });
  const correct = (intent: string, slot: number | null = null) => run(async () => {
    await api(`/api/proposals/${detail!.id}/correct`, "POST", { version: detail!.version, intent, slot, phrase: phrase || undefined });
    await load(detail!.id);
    return phrase ? `Changed. It will recognise "${phrase}" next time.` : "Changed. Check the new reply, then approve.";
  }, false);

  const gap = draft.includes(GAP);
  const fillGap = () => {
    const start = draft.indexOf(GAP);
    box.current?.focus();
    box.current?.setSelectionRange(start, start + GAP.length);
  };

  return (
    <div className="desk">
      <aside aria-label="Waiting replies">
        {queue.map((q) => (
          <button key={q.id} className="item" aria-current={q.id === current ? "true" : undefined} onClick={() => { setNotice(undefined); select(q.id); }}>
            <span className="name">{q.name}</span>
            <span className={`tag ${q.needs_care ? "care" : ""}`}>{INTENT[q.intent]}</span>
            <span className="preview">{q.preview || q.role_title}</span>
          </button>
        ))}
      </aside>
      <main>
        {notice && <p className={notice.bad ? "notice bad" : "notice"} role="status">{notice.text}</p>}
        {!detail ? (
          <div className="empty"><h2>All caught up</h2><p>New replies appear here as they arrive.</p></div>
        ) : (
          <article>
            <div className="who">
              <h2>{detail.name}</h2>
              <p>{detail.role_title}, {detail.stage.toLowerCase()} stage</p>
            </div>
            <div className="pair">
              <section>
                {detail.body ? <Message body={detail.body} quote={detail.quote} onSelect={(t) => detail.body!.includes(t) && setPhrase(t)} /> : <p className="hint">No message yet. This is the first invite.</p>}
                <div className={`reading ${detail.needs_care ? "care" : ""}`}>
                  <h3>{INTENT[detail.intent]}</h3>
                  <p>{detail.reason}</p>
                  {detail.needs_care && <p><strong>Check this one closely.</strong></p>}
                  {canWork && detail.body && detail.status === "pending" && <button className="link" onClick={() => setFixing(!fixing)} aria-expanded={fixing}>{fixing ? "Keep this reading" : "Not right?"}</button>}
                </div>
                {fixing && (
                  <div className="fix">
                    <h3>What did they mean?</h3>
                    <div className="choices">
                      {detail.offered.map((s, i) => <button key={s.start} disabled={busy} onClick={() => correct("confirm", i)}>Accepts {s.label}</button>)}
                      {["reschedule", "decline", "question", "unclear"].map((i) => <button key={i} disabled={busy} onClick={() => correct(i)}>{INTENT[i]}</button>)}
                    </div>
                    <label>Words that show it (optional)<input value={phrase} onChange={(e) => setPhrase(e.target.value)} placeholder="Select them in the message" /></label>
                  </div>
                )}
              </section>
              <section className="next">
                <h3>{EFFECT[detail.action.type]}</h3>
                <textarea ref={box} aria-label="Reply" value={draft} onChange={(e) => setDraft(e.target.value)} readOnly={!canWork || detail.status !== "pending"} rows={Math.max(9, draft.split("\n").length + 1)} />
                {canWork && detail.status === "pending" && (
                  <div className="actions">
                    {gap ? <button className="primary" onClick={fillGap}>Write the answer</button> : <button className="primary" disabled={busy} onClick={approve}>{VERB[detail.action.type]}</button>}
                    <button disabled={busy} onClick={() => run(async () => { await api(`/api/proposals/${detail.id}/dismiss`, "POST", { version: detail.version, seconds: seconds() }); return "Dismissed. Nothing was sent."; })}>Dismiss</button>
                  </div>
                )}
              </section>
            </div>
          </article>
        )}
      </main>
    </div>
  );
}
