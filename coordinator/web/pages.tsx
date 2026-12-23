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

export function Calendar({ isAdmin }: { isAdmin: boolean }) {
  const { data, error } = useLoad<{ id: number; name: string; role_title: string; interviewer: string; label: string }[]>("/api/interviews");
  const download = async (id: number, name: string) => {
    const url = URL.createObjectURL(new Blob([await api<string>(`/api/interviews/${id}/invite`)], { type: "text/calendar" }));
    Object.assign(document.createElement("a"), { href: url, download: `${name}.ics` }).click();
    URL.revokeObjectURL(url);
  };
  return (
    <Page title="Interviews">
      {error && <p className="notice bad">{error}</p>}
      {data?.length === 0 && <p className="hint">Nothing booked yet. Approve a reply that accepts a time and it lands here.</p>}
      <ul className="rows">
        {data?.map((i) => <li key={i.id}><div><strong>{i.label}</strong><span>{i.name} with {i.interviewer}, {i.role_title}</span></div><button onClick={() => void download(i.id, i.name)}>Calendar file</button></li>)}
      </ul>
      {isAdmin && <Interviewers />}
    </Page>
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
      <ul className="rows">
        {data?.map((c) => (
          <li key={c.id}>
            <div><strong>{c.name}</strong><span>{c.role_title}, {c.stage}</span></div>
            {c.waiting ? <span className="tag">Waiting for you</span> : c.offered ? <span className="tag">Times offered</span> : canWork && c.stage === "Screening" && <button onClick={() => void invite(c.id)}>Find times</button>}
          </li>
        ))}
      </ul>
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
