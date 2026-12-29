import { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Activity, Calendar, People } from "./pages.tsx";
import { Deals } from "./deals.tsx";
import { Desk } from "./desk.tsx";
import { type QueueItem, type User, api, setToken, signedIn } from "./api.ts";
import { openExample, wanted } from "./examples.ts";
import { CallPrep } from "./prep.tsx";
import { Reviews } from "./reviews.tsx";
import { Results } from "./results.tsx";
import "@fontsource-variable/schibsted-grotesk/wght.css";
import "@fontsource-variable/literata/wght.css";
import { Sheet, Stamp } from "./objects.tsx";
import "./style.css";

const TABS = ["Replies", "Interviews", "Candidates", "Deals", "Call prep", "Reviews", "Results", "History"] as const;
type Tab = (typeof TABS)[number];

function SignIn() {
  const [demo, setDemo] = useState<boolean | null>(null);
  const [error, setError] = useState("");
  useEffect(() => void api<{ demo: boolean }>("/api/config").then((c) => setDemo(c.demo), (e: Error) => setError(e.message)), []);
  // A link to an example goes straight to it.
  useEffect(() => { if (demo && wanted()) void api<{ token: string }>("/api/demo-login", "POST", { role: "admin" }).then(({ token }) => { setToken(token); location.reload(); }, (e: Error) => setError(e.message)); }, [demo]);
  const spot = useRef<HTMLDivElement>(null);
  const enter = async (url: string, body: object) => {
    try {
      const { token } = await api<{ token: string }>(url, "POST", body);
      // Long enough to see the mark land.
      setTimeout(() => { setToken(token); location.reload(); }, 850);
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    }
  };
  return (
    <main className="signin">
      <Sheet className="welcome" tilt={-1} head={<strong>Coordinator</strong>}>
        <h1>The busywork, prepared. The decision, yours.</h1>
        <p>Agents read candidate replies, prepare sales calls, and check invoices, support questions and screening alerts. <mark className="found">Nothing leaves this desk until a person stamps it.</mark></p>
        <div className="spot" ref={spot} />
        {demo && <p className="hint">Everyone in the demo is invented and nothing is sent. It is shared, so do not enter real details.</p>}
        {demo === false && (
          <form onSubmit={(e) => { e.preventDefault(); const f = new FormData(e.currentTarget); void enter("/api/login", { email: f.get("email"), password: f.get("password") }); }}>
            <label>Email<input name="email" type="email" autoComplete="username" required /></label>
            <label>Password<input name="password" type="password" autoComplete="current-password" required /></label>
            <button className="primary">Sign in</button>
          </form>
        )}
        {error && <p className="error" role="alert">{error}</p>}
      </Sheet>
      {demo && (
        <div className="tools">
          <Stamp label="Open the demo" word="Come in" ink="green" tap target={spot} onStamp={() => enter("/api/demo-login", { role: "admin" })} />
          <button onClick={() => void enter("/api/demo-login", { role: "viewer" })}>Just look around</button>
        </div>
      )}
    </main>
  );
}

function App() {
  const [user, setUser] = useState<User>();
  const [brief, setBrief] = useState<number>();
  const [tab, setTab] = useState<Tab>(new URLSearchParams(location.search).has("google") ? "Results" : "Replies");
  const [demo, setDemo] = useState(false);
  const [queue, setQueue] = useState<QueueItem[]>([]);
  const [selected, setSelected] = useState<number>();
  const [review, setReview] = useState<number>();
  const [example] = useState(wanted);
  const refresh = useCallback(async () => setQueue(await api<QueueItem[]>("/api/queue")), []);
  useEffect(() => {
    void api<User>("/api/me").then(setUser);
    void api<{ demo: boolean }>("/api/config").then((c) => setDemo(c.demo), () => {});
    void refresh();
    const timer = setInterval(() => void refresh().catch(() => {}), 15_000);
    return () => clearInterval(timer);
  }, [refresh]);
  const role = user?.role;
  useEffect(() => {
    if (!demo || !example || !role || !wanted()) return;
    if (role === "viewer") return void api<{ token: string }>("/api/demo-login", "POST", { role: "admin" }).then(({ token }) => { setToken(token); location.reload(); });
    void openExample(example).then(async (made) => {
      if (made.review) { setReview(made.review); setTab("Reviews"); }
      if (made.proposal) { await refresh(); setSelected(made.proposal); }
    }).catch(() => {});
  }, [demo, example, role, refresh]);
  if (!user) return null;
  const canWork = user.role !== "viewer";
  return (
    <>
      <header>
        <strong>Coordinator</strong>
        <nav aria-label="Sections">
          {TABS.map((t) => (
            <button key={t} aria-current={tab === t ? "page" : undefined} onClick={() => { setBrief(undefined); setReview(undefined); setTab(t); }}>
              {t}{t === "Replies" && queue.length > 0 && <b>{queue.length}</b>}
            </button>
          ))}
        </nav>
        <button className="quiet" onClick={() => void api("/api/logout", "POST").finally(() => { setToken(""); location.reload(); })}>Sign out</button>
      </header>
      {demo && !canWork && (
        <p className="looking">You are only looking, so there is no stamp. <button className="primary" onClick={() => void api<{ token: string }>("/api/demo-login", "POST", { role: "admin" }).then(({ token }) => { setToken(token); location.reload(); })}>Pick up the stamp</button></p>
      )}
      {tab === "Replies" && <Desk queue={queue} refresh={refresh} canWork={canWork} selected={selected} select={setSelected} />}
      {tab === "Interviews" && <Calendar isAdmin={user.role === "admin"} />}
      {tab === "Candidates" && <People canWork={canWork} opened={(id) => { setSelected(id); void refresh(); setTab("Replies"); }} />}
      {tab === "Deals" && <Deals canWork={canWork} openBrief={(id) => { setBrief(id); setTab("Call prep"); }} />}
      {tab === "Call prep" && <CallPrep canWork={canWork} open={brief} />}
      {tab === "Reviews" && <Reviews key={review} first={review} canWork={canWork} isAdmin={user.role === "admin"} />}
      {tab === "Results" && <Results isAdmin={user.role === "admin"} canWork={canWork} />}
      {tab === "History" && <Activity canWork={canWork} />}
    </>
  );
}

createRoot(document.getElementById("root")!).render(signedIn() ? <App /> : <SignIn />);
