import { useEffect, useState } from "react";
import { api } from "./api.ts";
import { INTENT } from "./desk.tsx";
import { useLoad } from "./pages.tsx";

interface Status { available: boolean; mailbox: string | null; lastSync: string | null; problem: string | null }
export function Google({ isAdmin, canWork }: { isAdmin: boolean; canWork: boolean }) {
  const { data, load } = useLoad<Status>("/api/google");
  const [notice, setNotice] = useState("");
  useEffect(() => {
    const result = new URLSearchParams(location.search).get("google");
    if (!result) return;
    setNotice(result === "connected" ? "Google is connected." : result);
    history.replaceState(null, "", location.pathname);
  }, []);
  const run = (work: () => Promise<string>) => void work().then(setNotice, (e: Error) => setNotice(e.message)).finally(load);
  if (!data) return null;
  return (
    <section className="ai">
      {notice && <p role="status">{notice}</p>}
      {data.mailbox ? (
        <>
          <p><strong>{data.mailbox}</strong> {data.problem ? "needs attention" : "is connected"}.</p>
          <p>{data.problem ?? (data.lastSync ? `Last checked ${new Date(data.lastSync).toLocaleTimeString([], { timeStyle: "short" })}.` : "First check is on its way.")}</p>
          <div className="actions">
            {canWork && <button onClick={() => run(async () => { const { newReplies } = await api<{ newReplies: number }>("/api/google/sync", "POST"); return newReplies ? `${newReplies} new ${newReplies === 1 ? "reply" : "replies"}.` : "Nothing new."; })}>Check now</button>}
            {isAdmin && <button onClick={() => run(async () => { await api("/api/google", "DELETE"); return "Disconnected. The saved key is deleted."; })}>Disconnect</button>}
          </div>
        </>
      ) : data.available ? (
        <>
          <p>Connect the recruiting mailbox. The app reads replies from your candidates, writes drafts, and sees when interviewers are busy. It never sends.</p>
          {isAdmin && <div className="actions"><button className="primary" onClick={() => run(async () => { location.href = (await api<{ url: string }>("/api/google/connect", "POST")).url; return ""; })}>Connect Google</button></div>}
        </>
      ) : <p>Google is not set up on this server. Paste replies in Candidates instead.</p>}
    </section>
  );
}

const WORDS: Record<string, string> = { accept: "confirm", confirm: "confirm", yes: "confirm", reschedule: "reschedule", "new time": "reschedule", decline: "decline", withdraw: "decline", question: "question", unclear: "unclear", other: "unclear" };
interface Outcome { replies: number; right: number; harmful: number; toPerson: number; reader: string; misses: { text: string; want: string; got: string; harmful: boolean }[] }
export function Backtest() {
  const [text, setText] = useState("");
  const [result, setResult] = useState<Outcome>();
  const [error, setError] = useState("");
  const run = async () => {
    setError("");
    try {
      const rows = text.split("\n").map((l) => l.trim()).filter(Boolean).map((line, i) => {
        const at = line.indexOf(":");
        const intent = WORDS[line.slice(0, at).trim().toLowerCase()];
        if (at < 0 || !intent) throw new Error(`Line ${i + 1} should start with accept, reschedule, decline, question or unclear, then a colon.`);
        return { intent, text: line.slice(at + 1).trim() };
      });
      setResult(await api<Outcome>("/api/backtest", "POST", { rows }));
    } catch (e) {
      setError((e as Error).message);
    }
  };
  return (
    <section className="ai">
      <p>Paste replies you already handled, one per line, starting with what they meant. Nothing is saved or sent to candidates.</p>
      <textarea rows={5} aria-label="Past replies" value={text} onChange={(e) => setText(e.target.value)} placeholder={"accept: Tuesday at 10 works for me\nreschedule: I have a conflict that week\ndecline: I took another offer"} />
      <div className="actions"><button onClick={() => void run()} disabled={!text.trim()}>Test it</button></div>
      {error && <p className="error" role="alert">{error}</p>}
      {result && (
        <>
          <p><strong>{result.right} of {result.replies} right.</strong> {result.harmful} harmful, {result.toPerson} handed to a person. Read by {result.reader}.</p>
          {result.misses.length > 0 && <ul className="misses">{result.misses.slice(0, 20).map((m, i) => <li key={i} className={m.harmful ? "care" : ""}>"{m.text}"<span>Meant: {INTENT[m.want]}. Read as: {INTENT[m.got]}.</span></li>)}</ul>}
        </>
      )}
    </section>
  );
}
