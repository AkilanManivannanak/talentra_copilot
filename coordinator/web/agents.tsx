import { useState } from "react";
import { api } from "./api.ts";
import { useLoad } from "./pages.tsx";

interface Data { url: string | null; scopes: Record<string, string>; agents: { id: number; name: string; client_id: string; scopes: string[]; last_used: string | null; revoked_at: string | null; calls: number }[] }
/** Other AI agents that may use this app. Each has its own identity, and none can approve. */
export function Agents({ isAdmin }: { isAdmin: boolean }) {
  const { data, load } = useLoad<Data>("/api/agents");
  const [made, setMade] = useState<{ clientId: string; clientSecret: string }>();
  const [error, setError] = useState("");
  if (!data) return null;
  const run = (work: Promise<unknown>) => void work.then(() => setError(""), (e: Error) => setError(e.message)).finally(load);
  return (
    <>
      {data.agents.length > 0 && (
        <ul className="rows">{data.agents.map((a) => (
          <li key={a.id}>
            <div><strong>{a.name}</strong><span>{a.revoked_at ? "Access removed" : a.scopes.map((s) => data.scopes[s]).join(". ")}</span></div>
            <span className="actions"><span className="tag">{a.calls} {a.calls === 1 ? "call" : "calls"}</span>{isAdmin && !a.revoked_at && <button onClick={() => run(api(`/api/agents/${a.id}`, "DELETE"))}>Remove access</button>}</span>
          </li>
        ))}</ul>
      )}
      {made && (
        <div className="notice"><p><strong>Copy the secret now. It is not shown again.</strong></p><p>Address: <code>{data.url ?? "set APP_URL first"}</code></p><p>Id: <code>{made.clientId}</code></p><p>Secret: <code>{made.clientSecret}</code></p><div className="actions"><button onClick={() => setMade(undefined)}>I have copied it</button></div></div>
      )}
      {error && <p className="error" role="alert">{error}</p>}
      {isAdmin ? (
        <form className="ai" onSubmit={(e) => {
          e.preventDefault();
          const form = e.currentTarget;
          const f = new FormData(form);
          run(api<{ clientId: string; clientSecret: string }>("/api/agents", "POST", { name: f.get("name"), scopes: f.getAll("scope") }).then((r) => { setMade(r); form.reset(); }));
        }}>
          <label>Agent name<input name="name" required maxLength={60} /></label>
          <div className="ticks column">{Object.entries(data.scopes).map(([s, words]) => <label key={s}><input type="checkbox" name="scope" value={s} />{words}</label>)}</div>
          <div className="actions"><button>Add agent</button></div>
        </form>
      ) : data.agents.length === 0 && <p className="hint">No other agents have access.</p>}
    </>
  );
}
