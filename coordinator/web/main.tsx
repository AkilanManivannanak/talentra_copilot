import { useCallback, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { Activity, Calendar, People } from "./pages.tsx";
import { Deals } from "./deals.tsx";
import { Desk } from "./desk.tsx";
import { type QueueItem, type User, api, setToken, signedIn } from "./api.ts";
import { CallPrep } from "./prep.tsx";
import { Reviews } from "./reviews.tsx";
import { Results } from "./results.tsx";
import "./style.css";

const TABS = ["Replies", "Interviews", "Candidates", "Deals", "Call prep", "Reviews", "Results", "History"] as const;
type Tab = (typeof TABS)[number];

function SignIn() {
  const [demo, setDemo] = useState<boolean | null>(null);
  const [error, setError] = useState("");
  useEffect(() => void api<{ demo: boolean }>("/api/config").then((c) => setDemo(c.demo), (e: Error) => setError(e.message)), []);
  const enter = async (url: string, body: object) => {
    try {
      setToken((await api<{ token: string }>(url, "POST", body)).token);
      location.reload();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  return (
    <main className="signin">
      <h1>The busywork, prepared. The decision, yours.</h1>
      <p>Agents read candidate replies, prepare sales calls, and check invoices, support questions and screening alerts. You check the source and approve.</p>
      {demo ? (
        <div className="roles">
          <button className="primary" onClick={() => enter("/api/demo-login", { role: "admin" })}>Open the demo</button>
          <button onClick={() => enter("/api/demo-login", { role: "viewer" })}>View only</button>
          <small>Invented people, nothing is sent. The demo is shared, so do not enter real details.</small>
        </div>
      ) : demo === false ? (
        <form onSubmit={(e) => { e.preventDefault(); const f = new FormData(e.currentTarget); void enter("/api/login", { email: f.get("email"), password: f.get("password") }); }}>
          <label>Email<input name="email" type="email" autoComplete="username" required /></label>
          <label>Password<input name="password" type="password" autoComplete="current-password" required /></label>
          <button className="primary">Sign in</button>
        </form>
      ) : null}
      {error && <p className="error" role="alert">{error}</p>}
    </main>
  );
}

function App() {
  const [user, setUser] = useState<User>();
  const [brief, setBrief] = useState<number>();
  const [tab, setTab] = useState<Tab>(new URLSearchParams(location.search).has("google") ? "Results" : "Replies");
  const [queue, setQueue] = useState<QueueItem[]>([]);
  const [selected, setSelected] = useState<number>();
  const refresh = useCallback(async () => setQueue(await api<QueueItem[]>("/api/queue")), []);
  useEffect(() => {
    void api<User>("/api/me").then(setUser);
    void refresh();
    const timer = setInterval(() => void refresh().catch(() => {}), 15_000);
    return () => clearInterval(timer);
  }, [refresh]);
  if (!user) return null;
  const canWork = user.role !== "viewer";
  return (
    <>
      <header>
        <strong>Coordinator</strong>
        <nav aria-label="Sections">
          {TABS.map((t) => (
            <button key={t} aria-current={tab === t ? "page" : undefined} onClick={() => { setBrief(undefined); setTab(t); }}>
              {t}{t === "Replies" && queue.length > 0 && <b>{queue.length}</b>}
            </button>
          ))}
        </nav>
        <button className="quiet" onClick={() => void api("/api/logout", "POST").finally(() => { setToken(""); location.reload(); })}>Sign out</button>
      </header>
      {tab === "Replies" && <Desk queue={queue} refresh={refresh} canWork={canWork} selected={selected} select={setSelected} />}
      {tab === "Interviews" && <Calendar isAdmin={user.role === "admin"} />}
      {tab === "Candidates" && <People canWork={canWork} opened={(id) => { setSelected(id); void refresh(); setTab("Replies"); }} />}
      {tab === "Deals" && <Deals canWork={canWork} openBrief={(id) => { setBrief(id); setTab("Call prep"); }} />}
      {tab === "Call prep" && <CallPrep canWork={canWork} open={brief} />}
      {tab === "Reviews" && <Reviews canWork={canWork} isAdmin={user.role === "admin"} />}
      {tab === "Results" && <Results isAdmin={user.role === "admin"} canWork={canWork} />}
      {tab === "History" && <Activity canWork={canWork} />}
    </>
  );
}

createRoot(document.getElementById("root")!).render(signedIn() ? <App /> : <SignIn />);
