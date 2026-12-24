import { useState } from "react";
import { Agents } from "./agents.tsx";
import { api } from "./api.ts";
import { INTENT } from "./desk.tsx";
import { Backtest, Google } from "./tools.tsx";
import { Page, useLoad } from "./pages.tsx";

interface Numbers { handled: number; corrected: number; medianSeconds: number | null; baselineMinutes: number | null; hoursSaved: number | null }
interface Ai { model: string | null; enabled: boolean; budget: number; spent: number; connected: Record<string, boolean>; learned: { phrase: string; intent: string; taught_by: string }[] }

export function Results({ isAdmin, canWork }: { isAdmin: boolean; canWork: boolean }) {
  const numbers = useLoad<Numbers>("/api/results");
  const ai = useLoad<Ai>("/api/ai");
  const [error, setError] = useState("");
  const usage = useLoad<{ week: string; people: number; replies: number; follow_ups: number; briefs: number; reviews: number; unchanged: number | null }[]>("/api/usage").data;
  const sales = useLoad<{ handled: number; approved: number; unchanged: number; median: number | null }>("/api/sales-results").data;
  const save = async (change: object) => {
    try {
      await api("/api/settings", "PUT", change);
      setError("");
      await Promise.all([numbers.load(), ai.load()]);
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const n = numbers.data;
  const a = ai.data;
  if (!n || !a) return <Page title="Results"><p className="hint">{numbers.error || ai.error || "Loading"}</p></Page>;
  const used = a.budget ? Math.min(1, a.spent / a.budget) : 1;
  return (
    <Page title="Results">
      {error && <p className="notice bad" role="alert">{error}</p>}
      <section className="saved">
        {n.hoursSaved === null ? (
          <><strong>Time saved: not measured yet</strong><p>{n.baselineMinutes === null ? "Time a few replies the old way, then enter the average." : "Handle some replies to see a number."}</p></>
        ) : (
          <><strong>{n.hoursSaved.toFixed(1)} hours saved</strong><p>{n.handled} replies, against {n.baselineMinutes} minutes each before.</p></>
        )}
        {isAdmin && (
          <form onSubmit={(e) => { e.preventDefault(); const v = new FormData(e.currentTarget).get("m") as string; void save({ baseline_minutes: v ? Number(v) : null }); }}>
            <label>Minutes per reply before<input name="m" type="number" min="0.5" max="240" step="0.5" defaultValue={n.baselineMinutes ?? ""} /></label>
            <button>Save</button>
          </form>
        )}
      </section>
      <dl className="figures">
        <div><dt>Replies handled</dt><dd>{n.handled}</dd></div>
        <div><dt>Typical time each</dt><dd>{n.medianSeconds === null ? "n/a" : `${Math.round(n.medianSeconds)} s`}</dd></div>
        <div><dt>Readings people changed</dt><dd>{n.handled ? `${Math.round((100 * n.corrected) / n.handled)}%` : "n/a"}</dd></div>
      </dl>
      {sales && sales.handled > 0 && (
        <dl className="figures">
          <div><dt>Follow-ups handled</dt><dd>{sales.handled}</dd></div>
          <div><dt>Typical time each</dt><dd>{Math.round(sales.median ?? 0)} s</dd></div>
          <div><dt>Approved without edits</dt><dd>{sales.approved ? `${Math.round((100 * sales.unchanged) / sales.approved)}%` : "n/a"}</dd></div>
        </dl>
      )}
      {usage && usage.length > 0 && (
        <>
          <h3>Used each week</h3>
          <div className="scroll"><table>
            <thead><tr><th>Week of</th><th>People</th><th>Replies</th><th>Follow-ups</th><th>Briefs</th><th>Reviews</th><th>Not edited</th></tr></thead>
            <tbody>{usage.map((w) => <tr key={w.week}><td>{w.week}</td><td>{w.people}</td><td>{w.replies}</td><td>{w.follow_ups}</td><td>{w.briefs}</td><td>{w.reviews}</td><td>{w.unchanged === null ? "n/a" : `${w.unchanged}%`}</td></tr>)}</tbody>
          </table></div>
        </>
      )}
      <h3>AI</h3>
      <div className="ai">
        <p>{a.model ? <><strong>{a.model}</strong> reads replies{a.enabled ? "" : ", currently off"}.</> : "No model connected. Simple rules read replies and pass most to a person."}</p>
        <div className="meter" role="meter" aria-label="AI budget used" aria-valuenow={a.spent} aria-valuemin={0} aria-valuemax={a.budget}><i style={{ width: `${used * 100}%` }} /></div>
        <p>${a.spent.toFixed(2)} of ${a.budget} this month. At the limit, rules take over.</p>
        {isAdmin && (
          <form onSubmit={(e) => { e.preventDefault(); void save({ monthly_budget_usd: Number(new FormData(e.currentTarget).get("b")) }); }}>
            <label>Monthly limit ($)<input name="b" type="number" min="0" step="1" defaultValue={a.budget} required /></label>
            <button>Save</button>
            <button type="button" onClick={() => void save({ ai_enabled: !a.enabled })}>{a.enabled ? "Turn AI off" : "Turn AI on"}</button>
          </form>
        )}
      </div>
      <h3>Google</h3>
      <Google isAdmin={isAdmin} canWork={canWork} />
      {canWork && <><h3>Test it on past replies</h3><Backtest /></>}
      <h3>Other agents</h3>
      <Agents isAdmin={isAdmin} />
      <h3>Connected tools</h3>
      <ul className="chips">{Object.entries(a.connected).map(([name, on]) => <li key={name} className={on ? "on" : ""}>{name === "sec filings" ? "SEC filings" : name === "hubspot" ? "HubSpot" : name[0]!.toUpperCase() + name.slice(1)}{on ? "" : " (not connected)"}</li>)}</ul>
      <h3>Taught by your team</h3>
      {a.learned.length === 0 ? <p className="hint">When you change a reading, mark the words that show it. They appear here.</p> : (
        <ul className="rows">{a.learned.map((l) => <li key={l.phrase}><div><strong>"{l.phrase}"</strong><span>{INTENT[l.intent]}, taught by {l.taught_by}</span></div>{isAdmin && <button onClick={() => void api("/api/learned", "DELETE", { phrase: l.phrase }).then(ai.load)}>Forget</button>}</li>)}</ul>
      )}
    </Page>
  );
}
