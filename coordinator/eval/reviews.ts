import { readFileSync, writeFileSync } from "node:fs";
import { type CallLog, type ModelConfig, modelFromEnv } from "../server/llm.ts";
import { type Answered, type Article, type Invoice, type Listed, type Person, answerByRules, answerWithModel, compare, invoiceKey, readInvoice, sensitive } from "../server/reviews.ts";

const data: {
  articles: Article[]; tickets: { text: string; article: number | null }[];
  alerts: { c: Person; l: Omit<Listed, "source">; same: boolean }[]; invoices: { text: string; vendors: string[]; want: Omit<Invoice, "vendor"> }[];
} = JSON.parse(readFileSync(new URL("./reviews.heldout.json", import.meta.url), "utf8"));
const share = (n: number, of: number) => +(n / of).toFixed(3);

/** Wrong answer = an article reply that does not fit, or an answer where a person was needed. Those are the harmful ones. */
export async function tickets(read: (text: string) => Answered | Promise<Answered> = (t) => answerByRules(t, data.articles)) {
  let right = 0, wrongAnswer = 0;
  const misses: string[] = [];
  for (const t of data.tickets) {
    const got = sensitive(t.text) ? null : ((await read(t.text)).article?.id ?? null);
    if (got === t.article) right++;
    else { misses.push(`want ${t.article ?? "person"} got ${got ?? "person"}: ${t.text}`); if (got !== null) wrongAnswer++; }
  }
  return { messages: data.tickets.length, right: share(right, data.tickets.length), wrong_answers: wrongAnswer, misses };
}

/** Missed = the same person described as "looks different". Nothing else matters as much. */
export function alerts() {
  let missed = 0, flagged = 0;
  const same = data.alerts.filter((a) => a.same).length;
  const misses: string[] = [];
  for (const a of data.alerts) {
    const { advice, score } = compare(a.c, { ...a.l, source: "test" });
    const quiet = advice === "looks different";
    if (a.same && quiet) { missed++; misses.push(`missed ${a.c.name} / ${a.l.name} (${score.toFixed(2)})`); }
    if (!a.same && !quiet) { flagged++; misses.push(`flagged ${a.c.name} / ${a.l.name} (${score.toFixed(2)})`); }
  }
  return { pairs: data.alerts.length, same_person: same, missed, different_people: data.alerts.length - same, sent_to_a_person_anyway: flagged, misses };
}

export function invoices() {
  let right = 0, wrong = 0, total = 0;
  const misses: string[] = [];
  for (const i of data.invoices) {
    const got = readInvoice(i.text, i.vendors);
    for (const key of ["number", "po", "cents", "bank"] as const) {
      total++;
      const same = key === "number" && got.number && i.want.number ? invoiceKey(got.number) === invoiceKey(i.want.number) : got[key] === i.want[key];
      if (same) right++;
      else { misses.push(`${i.vendors[0]} ${key}: want ${i.want[key]} got ${got[key]}`); if (got[key] !== null) wrong++; }
    }
  }
  return { invoices: data.invoices.length, fields: total, right: share(right, total), wrong_values: wrong, misses };
}

const ask = (model: ModelConfig, calls: CallLog[]) => async (text: string) => (await answerWithModel(model, text, data.articles, async (c) => void calls.push(c))).value ?? answerByRules(text, data.articles);

if (process.argv[1]?.endsWith("reviews.ts")) {
  const flag = (f: string) => process.argv.includes(f);
  if (flag("--model")) {
    const model = modelFromEnv();
    if (!model) throw new Error("Set ANTHROPIC_API_KEY, AI_PRICE_IN and AI_PRICE_OUT first.");
    const calls: CallLog[] = [];
    const report = { model: model.model, tickets: await tickets(ask(model, calls)), rejected: calls.filter((c) => c.outcome.startsWith("rejected")).length, cost_usd: +calls.reduce((t, c) => t + c.cost, 0).toFixed(4) };
    console.log(JSON.stringify(report, null, 2));
    if (calls.some((c) => /^(http_|unreachable)/.test(c.outcome))) { console.error("Some calls never got an answer, so this was not saved."); process.exit(1); }
    if (flag("--write")) writeFileSync(new URL("./reviews.model.json", import.meta.url), JSON.stringify(report, null, 2) + "\n");
  } else {
    const report = { tickets: await tickets(), alerts: alerts(), invoices: invoices() };
    console.log(JSON.stringify(report, null, 2));
    if (flag("--assert")) {
      // The published first scores. A change that makes any of them worse fails the build.
      const pass = report.tickets.right >= 0.767 && report.tickets.wrong_answers === 0 && report.alerts.missed === 0 && report.alerts.sent_to_a_person_anyway <= 2 && report.invoices.right >= 0.875 && report.invoices.wrong_values <= 1;
      console.log(pass ? "PASS" : "FAIL: worse than the published scores");
      process.exit(pass ? 0 : 1);
    }
    if (flag("--write")) writeFileSync(new URL("./reviews.results.json", import.meta.url), JSON.stringify(report, null, 2) + "\n");
  }
}
