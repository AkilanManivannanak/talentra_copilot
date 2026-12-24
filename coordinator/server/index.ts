import { buildApp } from "./app.ts";
import { openDb } from "./db.ts";
import { googleReady, sync } from "./google.ts";
import { modelFromEnv } from "./llm.ts";
import { startTracing } from "./trace.ts";
import { startWorker } from "./worker.ts";
import { assertDemoDatabase, resetDemo, seedDemo } from "./seed.ts";

const stopTracing = await startTracing();
const demo = process.env.DEMO_MODE === "1";
if (!demo && !process.env.DATABASE_URL) {
  console.error("Set DATABASE_URL to a Postgres database, or run `npm run demo` to try it with invented data.");
  process.exit(1);
}
const demoUrl = process.env.DEMO_DATABASE_URL;
if (demo && process.env.DATABASE_URL) {
  console.error("Demo mode has open sign-in, so it will not run against DATABASE_URL. For a hosted demo, set DEMO_DATABASE_URL to an empty database.");
  process.exit(1);
}
if (demo && demoUrl) await assertDemoDatabase(demoUrl);
const db = await openDb(demo ? demoUrl : process.env.DATABASE_URL);
if (demo) await (demoUrl ? resetDemo(db) : seedDemo(db));
const model = modelFromEnv();
const app = await buildApp({ db, model, demo, env: demo ? { ...process.env, HUBSPOT_TOKEN: undefined } : process.env });
const port = Number(process.env.PORT ?? 8787);
await app.listen({ port, host: process.env.HOST ?? "127.0.0.1" });
console.log(`Coordinator is running on http://localhost:${port}${demo ? " (demo data, resets on restart)" : ""}`);

if (!demo && googleReady(process.env)) {
  // One check at a time, a minute apart. A problem is shown in the app and tried again on the next round.
  const loop = async () => {
    if ((await db.query("select 1 from google_connection").catch(() => [])).length) await sync(db, model, process.env).catch((e: Error) => console.error("Google sync:", e.message));
    setTimeout(loop, 60_000).unref();
  };
  void loop();
}
const stopWorker = startWorker(db, demo ? {} : process.env); // the demo never writes to a real CRM or mailbox
for (const signal of ["SIGINT", "SIGTERM"] as const) process.once(signal, () => app.close().then(stopWorker).then(() => db.close()).then(stopTracing).then(() => process.exit(0)));
