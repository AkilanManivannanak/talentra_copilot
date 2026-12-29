import { type CSSProperties, useCallback, useEffect, useRef, useState } from "react";
import { type Detail, type QueueItem, api } from "./api.ts";
import { type Ink, Marked, Sheet, Stamp } from "./objects.tsx";

export const INTENT: Record<string, string> = { confirm: "Accepts a time", reschedule: "Needs new times", decline: "Withdrawing", question: "Has a question", unclear: "Needs a person", offer: "First invite" };
const EFFECT: Record<string, string> = { book: "Books the interview", offer: "Offers these times", withdraw: "Closes the application", reply: "Sends a reply only", none: "Sends a reply only" };
const VERB: Record<string, string> = { book: "Approve booking", offer: "Approve times", withdraw: "Approve and close", reply: "Approve reply", none: "Approve reply" };
const WORD: Record<string, [string, Ink]> = { book: ["Booked", "green"], offer: ["Times offered", "blue"], withdraw: ["Closed", "red"], reply: ["Answered", "blue"], none: ["Answered", "blue"] };
const GAP = "[[write the answer here]]";
/** Each letter lies in the tray at its own slight angle, always the same one. */
const lean = (id: number) => (((id * 37) % 11) - 5) * 0.32;

export function Desk({ queue, refresh, canWork, selected, select }: { queue: QueueItem[]; refresh: () => Promise<void>; canWork: boolean; selected?: number; select: (id?: number) => void }) {
  const [detail, setDetail] = useState<Detail>();
  const [draft, setDraft] = useState("");
  const [fixing, setFixing] = useState(false);
  const [phrase, setPhrase] = useState("");
  const [notice, setNotice] = useState<{ text: string; bad?: boolean }>();
  const [ready, setReady] = useState<{ name: string; text: string; copied: boolean }>();
  const [busy, setBusy] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const opened = useRef(Date.now());
  const box = useRef<HTMLTextAreaElement>(null);
  const spot = useRef<HTMLDivElement>(null);
  const panel = useRef<HTMLElement>(null);
  const current = selected ?? queue[0]?.id;
  // Approving happens at the bottom of the page and the reply to send is at the top.
  useEffect(() => { panel.current?.scrollIntoView({ block: "center" }); }, [ready?.name, ready?.text]);

  const load = useCallback(async (id: number) => {
    const d = await api<Detail>(`/api/proposals/${id}`);
    setDetail(d);
    setDraft(d.draft);
    setFixing(false);
    setPhrase("");
    setLeaving(false);
  }, []);
  useEffect(() => {
    opened.current = Date.now();
    if (current) void load(current).catch((e: Error) => setNotice({ text: e.message, bad: true }));
    else setDetail(undefined);
  }, [current, load]);
  useEffect(() => {
    const step = (e: KeyboardEvent) => {
      if ((e.target as Element).closest("input, textarea, select") || e.metaKey || e.ctrlKey || e.altKey) return;
      const by = e.key === "j" ? 1 : e.key === "k" ? -1 : 0;
      const next = by && queue[queue.findIndex((q) => q.id === current) + by];
      if (next) select(next.id);
    };
    addEventListener("keydown", step);
    return () => removeEventListener("keydown", step);
  }, [queue, current, select]);

  const seconds = () => (Date.now() - opened.current) / 1000;
  const run = async (work: () => Promise<string>, next = true): Promise<boolean> => {
    setBusy(true);
    try {
      const text = await work();
      if (next) {
        // Let the mark be seen, then the finished sheets slide off the desk.
        await new Promise((r) => setTimeout(r, 750));
        setLeaving(true);
        await new Promise((r) => setTimeout(r, 380));
        const i = queue.findIndex((q) => q.id === current);
        select((queue[i + 1] ?? queue.find((q) => q.id !== current))?.id);
      }
      await refresh();
      setNotice({ text });
      return true;
    } catch (e) {
      setNotice({ text: (e as Error).message, bad: true });
      return false;
    } finally {
      setBusy(false);
    }
  };
  const approve = async () => {
    let kept: typeof ready;
    const done = await run(async () => {
      const { outbox } = await api<{ outbox: { status: string }[] }>(`/api/proposals/${detail!.id}/approve`, "POST", { version: detail!.version, draft, seconds: seconds() });
      if (outbox.some((o) => o.status === "failed")) throw new Error("Approved, but an outside tool did not answer. Retry it from History.");
      if (outbox.some((o) => o.status === "done")) return "Approved. The draft is in Gmail.";
      // Without Gmail the person sends the reply themselves. Browsers may refuse to copy here, so the text also stays on screen.
      const copied = (await navigator.clipboard?.writeText(draft).then(() => true, () => false)) ?? false;
      kept = { name: detail!.name, text: draft, copied };
      return "Approved. Nothing was sent: paste the reply into your own email.";
    });
    // Only once the stamped sheets have left, so nothing moves under the stamp.
    if (kept) setReady(kept);
    return done;
  };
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
  const [word, ink] = WORD[detail?.action.type ?? "none"]!;

  return (
    <div className="desk">
      <aside className="tray" aria-label="Waiting replies">
        {queue.map((q) => (
          <button key={q.id} className="letter" style={{ "--lean": `${lean(q.id)}deg` } as CSSProperties} aria-current={q.id === current ? "true" : undefined} onClick={() => { setNotice(undefined); select(q.id); }}>
            <span className="name">{q.name}</span>
            <span className={`tag ${q.needs_care ? "care" : ""}`}>{INTENT[q.intent]}</span>
            <span className="preview">{q.preview || q.role_title}</span>
          </button>
        ))}
        {queue.length === 0 && <p>The tray is empty.</p>}
      </aside>
      <main>
        {notice && <p className={notice.bad ? "slip bad" : "slip"} role="status">{notice.text}</p>}
        {ready && (
          <section className="ready" ref={panel} aria-label="Approved reply">
            <header><h3>Reply to {ready.name}</h3>
              <button className="primary" onClick={() => void navigator.clipboard?.writeText(ready.text).then(() => setReady({ ...ready, copied: true }), () => {})}>{ready.copied ? "Copied" : "Copy reply"}</button>
              <button onClick={() => setReady(undefined)}>Done</button></header>
            <pre tabIndex={0}>{ready.text}</pre>
          </section>
        )}
        {!detail ? (
          <div className="empty"><h2>All caught up</h2><p>New replies land in the tray as they arrive.</p></div>
        ) : (
          <article className={leaving ? "work leaving" : "work"} key={detail.id}>
            <div className="papers">
              <Sheet label="Message" className="message" tilt={-0.7} head={<><h2>{detail.name}</h2><p>{detail.role_title}, {detail.stage.toLowerCase()} stage</p></>}>
                {detail.body ? (
                  <blockquote onMouseUp={() => { const t = getSelection()?.toString().trim() ?? ""; if (detail.body!.includes(t)) setPhrase(t); }}><Marked text={detail.body} part={detail.quote} /></blockquote>
                ) : <p className="hint">No message yet. This is the first invite.</p>}
              </Sheet>
              <div className={`note ${detail.needs_care ? "care" : ""}`}>
                <h3>{INTENT[detail.intent]}</h3>
                <p>{detail.reason}</p>
                {detail.needs_care && <p><strong>Check this one closely.</strong></p>}
                {canWork && detail.body && detail.status === "pending" && <button className="link" onClick={() => setFixing(!fixing)} aria-expanded={fixing}>{fixing ? "Keep this reading" : "Not right?"}</button>}
                {fixing && (
                  <div className="fix">
                    <h3>What did they mean?</h3>
                    <div className="choices">
                      {detail.offered.map((s, i) => <button key={s.start} disabled={busy} onClick={() => void correct("confirm", i)}>Accepts {s.label}</button>)}
                      {["reschedule", "decline", "question", "unclear"].map((i) => <button key={i} disabled={busy} onClick={() => void correct(i)}>{INTENT[i]}</button>)}
                    </div>
                    <label>Words that show it (optional)<input value={phrase} onChange={(e) => setPhrase(e.target.value)} placeholder="Select them in the message" /></label>
                  </div>
                )}
              </div>
            </div>
            <div className="papers">
              <Sheet label="Prepared reply" className="reply" tilt={0.5} head={<h3>{EFFECT[detail.action.type]}</h3>}>
                <textarea ref={box} aria-label="Reply" value={draft} onChange={(e) => setDraft(e.target.value)} readOnly={!canWork || detail.status !== "pending"} rows={Math.max(9, draft.split("\n").length + 1)} />
                <div className="spot" ref={spot} />
                {gap && canWork && <button className="sticky" onClick={fillGap}><strong>Write the answer</strong>The agent does not know this, so it left a gap.</button>}
              </Sheet>
              {canWork && detail.status === "pending" && (
                <div className="tools">
                  <Stamp key={detail.id} label={VERB[detail.action.type]!} word={word} ink={ink} busy={busy} target={spot} locked={gap ? "Fill the gap first" : undefined} onStamp={approve} />
                  <button disabled={busy} onClick={() => void run(async () => { await api(`/api/proposals/${detail.id}/dismiss`, "POST", { version: detail.version, seconds: seconds() }); return "Dismissed. Nothing was sent."; })}>Dismiss</button>
                </div>
              )}
            </div>
          </article>
        )}
      </main>
    </div>
  );
}
