import { type ReactNode, useCallback, useEffect, useState } from "react";
import { api } from "./api.ts";

export function useLoad<T>(url: string) {
  const [data, setData] = useState<T>();
  const [error, setError] = useState("");
  const load = useCallback(() => api<T>(url).then(setData, (e: Error) => setError(e.message)), [url]);
  useEffect(() => void load(), [load]);
  return { data, error, load };
}
export const Page = ({ title, children }: { title: string; children: ReactNode }) => <main className="page"><h2>{title}</h2>{children}</main>;

const ZONE = Intl.DateTimeFormat().resolvedOptions().timeZone;
/** Post a small form, then clear it and refresh. Errors show under the form that caused them. */
export function QuickForm({ label, url, build, done, children }: { label: string; url: string; build: (f: FormData) => object; done: (result: any) => void; children: ReactNode }) {
  const [error, setError] = useState("");
  return (
    <form className="quick" onSubmit={async (e) => {
      e.preventDefault();
      const form = e.currentTarget;
      try {
        const result = await api(url, "POST", build(new FormData(form)));
        form.reset();
        setError("");
        done(result);
      } catch (caught) {
        setError((caught as Error).message);
      }
    }}>
      {children}
      <button>{label}</button>
      {error && <p className="error" role="alert">{error}</p>}
    </form>
  );
}

function Interviewers() {
  const { data, load } = useLoad<{ id: number; name: string; start_hour: number; end_hour: number; timezone: string; calendar_note: string | null }[]>("/api/interviewers");
  return (
    <>
      <h3>Interviewers</h3>
      <ul className="rows">{data?.map((v) => <li key={v.id}><div><strong>{v.name}</strong><span>{v.start_hour}:00 to {v.end_hour}:00, {v.timezone.replace("_", " ")}{v.calendar_note ? `. ${v.calendar_note}` : ""}</span></div></li>)}</ul>
      <QuickForm label="Add interviewer" url="/api/interviewers" done={load} build={(f) => ({ name: f.get("name"), email: f.get("email"), timezone: ZONE })}>
        <label>Name<input name="name" required /></label>
        <label>Email<input name="email" type="email" required /></label>
      </QuickForm>
      <QuickForm label="Block days" url="/api/time-off" done={load} build={(f) => ({ interviewerId: Number(f.get("who")) || null, from: f.get("from"), to: f.get("to") })}>
        <label>Who<select name="who"><option value="">Everyone</option>{data?.map((v) => <option key={v.id} value={v.id}>{v.name}</option>)}</select></label>
        <label>First day<input name="from" type="date" required /></label>
        <label>Last day<input name="to" type="date" required /></label>
      </QuickForm>
    </>
  );
}

interface Booking { id: number; name: string; role_title: string; interviewer: string; label: string; starts_at: string; ends_at: string }
const DAY = 86_400_000;
const monday = (d: Date) => { const m = new Date(d.getFullYear(), d.getMonth(), d.getDate()); m.setDate(m.getDate() - ((m.getDay() + 6) % 7)); return m; };
const [OPENS, CLOSES] = [8, 19];

/** A paper week planner. Booked interviews sit at their real time, one colour per interviewer. */
export function Calendar({ isAdmin }: { isAdmin: boolean }) {
  const { data, error } = useLoad<Booking[]>("/api/interviews");
  const [week, setWeek] = useState<Date>();
  const [open, setOpen] = useState<number>();
  const download = async (id: number, name: string) => {
    const url = URL.createObjectURL(new Blob([await api<string>(`/api/interviews/${id}/invite`)], { type: "text/calendar" }));
    Object.assign(document.createElement("a"), { href: url, download: `${name}.ics` }).click();
    URL.revokeObjectURL(url);
  };
  const start = week ?? monday(data?.length ? new Date(data[0]!.starts_at) : new Date());
  const turn = (by: number) => { const d = new Date(start); d.setDate(d.getDate() + by * 7); setWeek(d); };
  const people = [...new Set(data?.map((i) => i.interviewer) ?? [])].sort();
  const days = Array.from({ length: 5 }, (_, i) => { const d = new Date(start); d.setDate(d.getDate() + i); return d; });
  const hours = (d: Date) => d.getHours() + d.getMinutes() / 60;
  return (
    <main className="page wide">
      <div className="turn"><h2>{start.toLocaleDateString([], { month: "long", year: "numeric" })}</h2><button onClick={() => turn(-1)}>Earlier</button><button onClick={() => turn(1)}>Later</button></div>
      {error && <p className="slip bad">{error}</p>}
      {data?.length === 0 && <p className="slip">Nothing booked yet. Approve a reply that accepts a time and it lands here.</p>}
      <div className="planner" key={start.getTime()}>
        <ol className="hours" aria-hidden="true">{Array.from({ length: CLOSES - OPENS }, (_, i) => <li key={i}>{((OPENS + i + 11) % 12) + 1}{OPENS + i < 12 ? " am" : " pm"}</li>)}</ol>
        {days.map((d) => {
          const here = data?.filter((i) => { const t = new Date(i.starts_at); return t >= d && t.getTime() < d.getTime() + DAY; }) ?? [];
          return (
            <section key={d.getTime()} className={d.toDateString() === new Date().toDateString() ? "day today" : "day"}>
              <h3>{d.toLocaleDateString([], { weekday: "short" })}<b>{d.getDate()}</b></h3>
              <div className="grid">
                {here.map((i) => {
                  const t = new Date(i.starts_at);
                  const same = here.filter((o) => o.starts_at === i.starts_at);
                  return (
                    <button key={i.id} className={`booking p${people.indexOf(i.interviewer) % 4}`} aria-expanded={open === i.id} onClick={() => setOpen(open === i.id ? undefined : i.id)}
                      style={{ top: `${((hours(t) - OPENS) / (CLOSES - OPENS)) * 100}%`, left: `${(same.indexOf(i) / same.length) * 100}%`, width: `${100 / same.length}%` }}>
                      <strong>{i.name}</strong><span>{t.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })} with {i.interviewer.split(" ")[0]}</span>
                    </button>
                  );
                })}
              </div>
            </section>
          );
        })}
      </div>
      {data?.filter((i) => i.id === open).map((i) => <div key={i.id} className="card pulled"><h3>{i.name}</h3><p>{i.role_title} with {i.interviewer}</p><p>{i.label}</p><button onClick={() => void download(i.id, i.name)}>Calendar file</button></div>)}
      {isAdmin && <div className="paper"><Interviewers /></div>}
    </main>
  );
}

export function People({ canWork, opened }: { canWork: boolean; opened: (id: number) => void }) {
  const { data, error, load } = useLoad<{ id: number; name: string; email: string; role_title: string; stage: string; waiting: boolean; offered: boolean }[]>("/api/candidates");
  const [problem, setProblem] = useState("");
  const invite = async (id: number) => {
    try {
      opened((await api<{ proposalId: number }>(`/api/candidates/${id}/offer`, "POST")).proposalId);
    } catch (e) {
      setProblem((e as Error).message);
      void load();
    }
  };
  return (
    <Page title="Candidates">
      {(error || problem) && <p className="notice bad" role="alert">{error || problem}</p>}
      <div className="board">
        {["Screening", "Interview", "Rejected"].map((stage) => {
          const here = data?.filter((c) => c.stage === stage) ?? [];
          return (
            <section key={stage}>
              <h3>{stage === "Rejected" ? "Closed" : stage} <span>{here.length}</span></h3>
              {here.map((c) => (
                <div key={c.id} className="card">
                  <strong>{c.name}</strong><span>{c.role_title}</span>
                  {c.waiting ? <span className="tag care">Waiting for you</span> : c.offered ? <span className="tag">Times offered</span> : canWork && stage === "Screening" && <button onClick={() => void invite(c.id)}>Find times</button>}
                </div>
              ))}
            </section>
          );
        })}
      </div>
      {canWork && (
        <>
          <h3>Paste a reply</h3>
          <QuickForm label="Read it" url="/api/inbox" done={(r) => opened(r.proposalId)} build={(f) => ({ from: f.get("from"), body: f.get("body") })}>
            <label>From<select name="from" required>{data?.map((c) => <option key={c.id} value={c.email}>{c.name}</option>)}</select></label>
            <label className="wide">Message<textarea name="body" rows={3} required /></label>
          </QuickForm>
          <h3>Add a candidate</h3>
          <QuickForm label="Add" url="/api/candidates" done={load} build={(f) => ({ name: f.get("name"), email: f.get("email"), roleTitle: f.get("role"), timezone: ZONE })}>
            <label>Name<input name="name" required /></label>
            <label>Email<input name="email" type="email" required /></label>
            <label>Role<input name="role" required /></label>
          </QuickForm>
        </>
      )}
    </Page>
  );
}

export function Activity({ canWork }: { canWork: boolean }) {
  const failed = useLoad<{ proposal_id: number; channel: string; error: string; name: string }[]>("/api/undelivered");
  const { data, error } = useLoad<{ entries: number; brokenAt: number | null; rows: { id: number; at: string; actor: string; action: string; entity: string }[] }>("/api/audit");
  return (
    <Page title="History">
      {error && <p className="notice bad">{error}</p>}
      {data && <p className={data.brokenAt ? "notice bad" : "hint"}>{data.brokenAt ? `Entry ${data.brokenAt} was changed after it was written.` : `${data.entries} entries, none altered.`}</p>}
      {failed.data && failed.data.length > 0 && (
        <ul className="rows">{failed.data.map((o) => (
          <li key={`${o.proposal_id}${o.channel}`}><div><strong>Not delivered: {o.name}</strong><span>{o.channel.replace("_", " ")}, {o.error}</span></div>{canWork && <button onClick={() => void api(`/api/proposals/${o.proposal_id}/retry`, "POST").finally(failed.load)}>Retry</button>}</li>
        ))}</ul>
      )}
      <table>
        <thead><tr><th>When</th><th>Who</th><th>What</th></tr></thead>
        <tbody>{data?.rows.map((r) => <tr key={r.id}><td>{new Date(r.at).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })}</td><td>{r.actor}</td><td>{r.action} {r.entity.replace(":", " ")}</td></tr>)}</tbody>
      </table>
    </Page>
  );
}
