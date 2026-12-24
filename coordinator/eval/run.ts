import { readFileSync, writeFileSync } from "node:fs";
import { type Reading, interpret } from "../server/interpret.ts";
import { type CallLog, modelFromEnv, readWithModel } from "../server/llm.ts";

/** The three times every test email is replying to: Tue 12 Jan 10:00, Wed 13 Jan 14:00, Thu 14 Jan 16:00, 2027, New York. */
const SLOTS = ["2027-01-12T15:00:00Z", "2027-01-13T19:00:00Z", "2027-01-14T21:00:00Z"].map((start) => ({
  start,
  end: new Date(Date.parse(start) + 45 * 60_000).toISOString(),
}));
interface Case { id: string; text: string; intent: string; slot: number | null }

const ZONE = "America/New_York";
type Reader = (text: string) => Reading | Promise<Reading>;

export async function score(name: "dev" | "heldout", read: Reader = (text) => interpret(text, SLOTS, ZONE)) {
  const cases: Case[] = JSON.parse(readFileSync(new URL(`./emails.${name}.json`, import.meta.url), "utf8"));
  const misses: string[] = [];
  let correct = 0;
  let harmful = 0;
  let escalated = 0;
  for (const c of cases) {
    const got = await read(c.text);
    const right = got.intent === c.intent && got.slot === c.slot;
    if (right) correct++;
    else misses.push(`${c.id} want ${c.intent}/${c.slot} got ${got.intent}/${got.slot}: ${c.text.slice(0, 70)}`);
    // Harmful = suggests booking a time or closing an application when the person did not say so.
    if (!right && (got.intent === "confirm" || got.intent === "decline")) harmful++;
    if (!right && (got.intent === "unclear" || got.intent === "question")) escalated++;
  }
  return { set: name, emails: cases.length, accuracy: +(correct / cases.length).toFixed(3), harmful, misses_left_to_a_person: escalated, misses };
}

/** Floors sit at the published result, so CI fails when the rules get worse, not because they are weak. */
const FLOOR = { accuracy: 0.48, harmful: 2 };

if (process.argv[1]?.endsWith("run.ts")) {
  const flag = (f: string) => process.argv.includes(f);
  const compared = process.argv[process.argv.indexOf("--compare") + 1];
  if (flag("--compare")) {
    // The same emails, checks and prompt for every model. Prices come from the provider's page: name:in:out, per million tokens.
    const base = modelFromEnv();
    const wanted = (compared ?? "").split(",").map((m) => m.split(":"));
    if (!base || wanted.some(([name, input, output]) => !name || !(Number(input) > 0) || !(Number(output) > 0))) throw new Error("Set ANTHROPIC_API_KEY, then use: --compare model:price_in:price_out,model:price_in:price_out");
    const rows = [];
    for (const [name, input, output] of wanted) {
      const calls: CallLog[] = [];
      const model = { ...base, model: name!, priceIn: Number(input), priceOut: Number(output) };
      const r = await score("heldout", async (text) => (await readWithModel(model, text, SLOTS, ZONE, [], [], async (c) => void calls.push(c))).reading ?? interpret(text, SLOTS, ZONE));
      const lost = calls.filter((c) => /^(http_|unreachable)/.test(c.outcome));
      if (lost.length) { console.error(`${name}: ${lost.length} calls got no answer (${lost[0]!.outcome}), so nothing was saved.`); process.exit(1); }
      const times = calls.map((c) => c.ms).sort((a, b) => a - b);
      rows.push({ model: name, right: r.accuracy, harmful: r.harmful, answers_refused_by_checks: calls.filter((c) => c.outcome !== "ok").length, usd_per_1000: +((calls.reduce((t, c) => t + c.cost, 0) / calls.length) * 1000).toFixed(3), typical_ms: times[Math.floor(times.length / 2)], misses: r.misses });
    }
    console.table(rows.map(({ misses, ...row }) => row));
    if (flag("--write")) writeFileSync(new URL("./results.compare.json", import.meta.url), JSON.stringify(rows, null, 2) + "\n");
  } else if (flag("--model")) {
    const model = modelFromEnv();
    if (!model) throw new Error("Set ANTHROPIC_API_KEY, AI_PRICE_IN and AI_PRICE_OUT first.");
    const calls: CallLog[] = [];
    // Same path as production: a rejected answer falls back to the rules.
    const result = await score("heldout", async (text) =>
      (await readWithModel(model, text, SLOTS, ZONE, [], [], async (c) => void calls.push(c))).reading ?? interpret(text, SLOTS, ZONE));
    const report = { model: model.model, ...result, rejected: calls.filter((c) => c.outcome !== "ok").length, why_rejected: [...new Set(calls.filter((c) => c.outcome !== "ok").map((c) => c.outcome))], cost_usd: +calls.reduce((t, c) => t + c.cost, 0).toFixed(4) };
    console.log(JSON.stringify(report, null, 2));
    const broken = calls.filter((c) => /^(http_|unreachable)/.test(c.outcome)).length;
    if (broken > 0) {
      console.error(`${broken} of ${calls.length} calls never got an answer, so this is not a fair score and was not saved. http_401 means the key is wrong; http_400 or http_403 can mean no credit.`);
      process.exit(1);
    }
    if (flag("--write")) writeFileSync(new URL("./results.model.json", import.meta.url), JSON.stringify(report, null, 2));
  } else {
    const results = [await score("dev"), ...(flag("--dev") ? [] : [await score("heldout")])];
    console.log(JSON.stringify(results, null, 2));
    if (flag("--write")) writeFileSync(new URL("./results.json", import.meta.url), JSON.stringify(results, null, 2));
    if (flag("--assert")) {
      const held = results.at(-1)!;
      const pass = held.accuracy >= FLOOR.accuracy && held.harmful <= FLOOR.harmful;
      console.log(pass ? "PASS" : `FAIL: held-out must stay at or above ${FLOOR.accuracy} with at most ${FLOOR.harmful} harmful suggestions`);
      process.exit(pass ? 0 : 1);
    }
  }
}
