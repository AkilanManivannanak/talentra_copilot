import { INTENTS, type Intent, type Reading, interpret } from "./interpret.ts";
import { type CallLog, type ModelConfig, readWithModel } from "./llm.ts";

export interface PastReply { text: string; intent: Intent }
export interface BacktestResult { replies: number; right: number; harmful: number; toPerson: number; byIntent: Record<string, { total: number; right: number }>; misses: { text: string; want: Intent; got: Intent; harmful: boolean }[]; cost: number }

/**
 * Try the reader on replies a team has already handled, before trusting it with new ones.
 * Nothing is stored and nothing is booked. The offered times are not known for old emails, so
 * every working hour of one sample week counts as offered and "confirm" is judged on whether they accepted.
 * A reply that names a calendar date outside that week will look like a request for another time.
 */
export async function backtest(rows: PastReply[], model: ModelConfig | null, log: (c: CallLog) => Promise<void>): Promise<BacktestResult> {
  const slots = Array.from({ length: 5 }, (_, d) => Array.from({ length: 11 }, (_, i) => String(i + 8).padStart(2, "0")).map((h) => ({ start: `2027-01-${11 + d}T${h}:00:00.000Z`, end: `2027-01-${11 + d}T${h}:45:00.000Z` }))).flat();
  const result: BacktestResult = { replies: rows.length, right: 0, harmful: 0, toPerson: 0, byIntent: Object.fromEntries(INTENTS.map((i) => [i, { total: 0, right: 0 }])), misses: [], cost: 0 };
  for (const row of rows) {
    const rules = interpret(row.text, slots, "UTC");
    let got: Reading = rules;
    if (model) got = (await readWithModel(model, row.text, slots, "UTC", [], [], async (c) => { result.cost += c.cost; await log(c); })).reading ?? rules;
    const tally = result.byIntent[row.intent]!;
    tally.total++;
    if (got.intent === row.intent) { result.right++; tally.right++; continue; }
    const harmful = got.intent === "confirm" || got.intent === "decline";
    if (harmful) result.harmful++;
    else if (got.intent === "unclear" || got.intent === "question") result.toPerson++;
    result.misses.push({ text: row.text.slice(0, 160), want: row.intent, got: got.intent, harmful });
  }
  return result;
}
