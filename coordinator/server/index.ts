import { buildApp } from "./app.ts";
import { openDb } from "./db.ts";
import { modelFromEnv } from "./llm.ts";
import { assertDemoDatabase, resetDemo, seedDemo } from "./seed.ts";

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
const app = await buildApp({ db, model: modelFromEnv(), demo });
const port = Number(process.env.PORT ?? 8787);
await app.listen({ port, host: process.env.HOST ?? "127.0.0.1" });
console.log(`Coordinator is running on http://localhost:${port}${demo ? " (demo data, resets on restart)" : ""}`);
for (const signal of ["SIGINT", "SIGTERM"] as const) process.once(signal, () => app.close().then(() => db.close()).then(() => process.exit(0)));
