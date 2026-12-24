import { useEffect, useRef, useState } from "react";
import { api } from "./api.ts";
import { Marked, Thread } from "./objects.tsx";
import { Page, QuickForm, useLoad } from "./pages.tsx";

interface Source { id: string; title: string; date: string; text: string; url?: string }
interface Brief { id: number; company: string; written_by: string; lines: { section: string; text: string; source: string; quote: string }[]; sources: Source[]; dropped: number; gaps: string[]; useful: boolean | null }
interface Company { id: number; name: string; ticker: string | null; notes: number; brief: number | null }
const TITLES: Record<string, string> = { who: "Who they are", last: "Last time", owed: "Still owed", news: "Public filings", ask: "Worth asking" };

/** One source with the quoted words marked, so any line can be checked in a glance. */
function Proof({ source, quote }: { source: Source; quote: string }) {
  return (
    <aside className="proof" aria-live="polite">
      <h3>{source.title}</h3>
      <p className="hint">{source.date}</p>
      <blockquote><Marked text={source.text} part={quote} /></blockquote>
      {source.url && <a href={source.url} target="_blank" rel="noreferrer">Open at the SEC</a>}
    </aside>
  );
}

export function CallPrep({ canWork, open }: { canWork: boolean; open?: number }) {
  const { data, error, load } = useLoad<Company[]>("/api/accounts");
  const [brief, setBrief] = useState<Brief>();
  const root = useRef<HTMLElement>(null);
  const [picked, setPicked] = useState(0);
  const [busy, setBusy] = useState(0);
  const [problem, setProblem] = useState("");
  const show = async (id: number) => {
    setBrief(await api<Brief>(`/api/briefs/${id}`));
    setPicked(0);
  };
  useEffect(() => { if (open) void run(0, () => show(open)); }, [open]);
  const run = async (company: number, work: () => Promise<void>) => {
    setBusy(company);
    setProblem("");
    try { await work(); } catch (e) { setProblem((e as Error).message); } finally { setBusy(0); }
  };
  const prepare = (id: number) => run(id, async () => {
    await show((await api<{ id: number }>(`/api/accounts/${id}/brief`, "POST")).id);
    await load();
  });
  const rate = (useful: boolean) => run(0, async () => {
    await api(`/api/briefs/${brief!.id}/useful`, "POST", { useful });
    setBrief({ ...brief!, useful });
  });

  if (brief) {
    const line = brief.lines[picked];
    const source = line && brief.sources.find((s) => s.id === line.source);
    return (
      <main className="page wide" ref={root}>
        <button className="link" onClick={() => setBrief(undefined)}>All companies</button>
        <h2>{brief.company}</h2>
        {problem && <p className="notice bad" role="alert">{problem}</p>}
        {brief.gaps.map((g) => <p key={g} className="hint">{g}</p>)}
        <div className="brief">
          <div className="paper">
            {Object.entries(TITLES).map(([key, title]) => {
              const own = brief.lines.map((l, i) => ({ ...l, i })).filter((l) => l.section === key);
              return own.length === 0 ? null : (
                <section key={key}>
                  <h3>{title}</h3>
                  {own.map((l) => <button key={l.i} className="fact" aria-pressed={l.i === picked} onClick={() => setPicked(l.i)}><span>{l.text}</span></button>)}
                </section>
              );
            })}
            <p className="hint">{brief.dropped > 0 ? `${brief.dropped} unsupported ${brief.dropped === 1 ? "line was" : "lines were"} removed. ` : ""}{brief.written_by.startsWith("rules") ? "Quoted straight from the sources." : `Written by ${brief.written_by}, checked against the sources.`}</p>
            {canWork && <div className="actions">{brief.useful === null ? <><button onClick={() => void rate(true)}>Useful</button><button onClick={() => void rate(false)}>Not useful</button></> : <span className="hint">Thanks, noted.</span>}</div>}
          </div>
          {source && <Proof source={source} quote={line.quote} />}
        </div>
        {source && <Thread root={root} from='.fact[aria-pressed="true"] span' to=".proof mark" watch={picked} />}
      </main>
    );
  }
  return (
    <Page title="Call prep">
      {(error || problem) && <p className="notice bad" role="alert">{error || problem}</p>}
      <ul className="rows">
        {data?.map((c) => (
          <li key={c.id}>
            <div><strong>{c.name}</strong><span>{c.notes} meeting {c.notes === 1 ? "note" : "notes"}{c.ticker ? `, ${c.ticker}` : ""}</span></div>
            <span className="actions">
              {c.brief && <button onClick={() => void run(c.id, () => show(c.brief!))}>Last brief</button>}
              {canWork && <button className="primary" disabled={busy === c.id} onClick={() => void prepare(c.id)}>{busy === c.id ? "Preparing" : "Prepare"}</button>}
            </span>
          </li>
        ))}
      </ul>
      {canWork && (
        <>
          <h3>Add a meeting note</h3>
          <Note companies={data ?? []} done={load} />
          <h3>Add a company</h3>
          <QuickForm label="Add" url="/api/accounts" done={load} build={(f) => ({ name: f.get("name"), ticker: (f.get("ticker") as string).trim() || null })}>
            <label>Name<input name="name" required /></label>
            <label>Stock ticker, if public<input name="ticker" placeholder="JPM" /></label>
          </QuickForm>
        </>
      )}
    </Page>
  );
}

function Note({ companies, done }: { companies: Company[]; done: () => void }) {
  const [id, setId] = useState<number>();
  const target = id ?? companies[0]?.id;
  if (!target) return <p className="hint">Add a company first.</p>;
  return (
    <QuickForm label="Save note" url={`/api/accounts/${target}/notes`} done={done} build={(f) => ({ date: f.get("date"), body: f.get("body") })}>
      <label>Company<select value={target} onChange={(e) => setId(Number(e.target.value))}>{companies.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}</select></label>
      <label>Date<input name="date" type="date" required /></label>
      <label className="wide">What was said<textarea name="body" rows={3} required /></label>
    </QuickForm>
  );
}
