import { readFileSync, writeFileSync } from "node:fs";
import { type Item, isTask, readByRules, readWithModel } from "../server/followup.ts";
import { type CallLog, modelFromEnv, squash } from "../server/llm.ts";

interface Case { id: string; callDate: string; notes: string; items: { kind: Item["kind"]; has: string; due: string | null }[] }
const cases: Case[] = JSON.parse(readFileSync(new URL("./calls.heldout.json", import.meta.url), "utf8"));
const share = (a: number, b: number) => (b ? +(a / b).toFixed(3) : 0);

/**
 * An expected item is found when an item of the same kind quotes the words that matter. Each can be used once.
 * "Wrong tasks" is the number that matters most: a task or meeting nobody agreed to, or one with the wrong day.
 */
export async function scoreCalls(read: (c: Case) => Item[] | Promise<Item[]>) {
  let expected = 0; let suggested = 0; let found = 0; let dated = 0; let datesRight = 0; let wrongTasks = 0; let noDay = 0;
  const misses: string[] = [];
  for (const c of cases) {
    const left = [...(await read(c))];
    expected += c.items.length;
    suggested += left.length;
    for (const want of c.items) {
      const at = left.findIndex((i) => i.kind === want.kind && squash(i.quote).includes(squash(want.has)));
      if (at < 0) { misses.push(`${c.id} missed ${want.kind}: ${want.has}`); continue; }
      const [got] = left.splice(at, 1);
      found++;
      if (want.due) { dated++; if (got!.due === want.due) datesRight++; }
      if (got!.due !== want.due) misses.push(`${c.id} ${want.has}: day ${got!.due}, should be ${want.due}`);
      if (isTask(want.kind) && got!.due && got!.due !== want.due) wrongTasks++;
      if (isTask(want.kind) && want.due && !got!.due) noDay++;
    }
    for (const extra of left) { misses.push(`${c.id} extra ${extra.kind}: ${extra.text.slice(0, 60)}`); if (isTask(extra.kind)) wrongTasks++; }
  }
  return { calls: cases.length, expected, suggested, found: share(found, expected), correct: share(found, suggested), days_right: share(datesRight, dated), wrong_tasks: wrongTasks, left_for_a_person_to_date: noDay, misses };
}

/** Floors sit at the published result. */
const FLOOR = { found: 0.2, wrong_tasks: 2 };

if (process.argv[1]?.endsWith("calls.ts")) {
  const flag = (f: string) => process.argv.includes(f);
  if (flag("--model")) {
    const model = modelFromEnv();
    if (!model) throw new Error("Set ANTHROPIC_API_KEY, AI_PRICE_IN and AI_PRICE_OUT first.");
    const calls: CallLog[] = [];
    let dropped = 0;
    const result = await scoreCalls(async (c) => {
      const answer = await readWithModel(model, c.notes, c.callDate, async (l) => void calls.push(l));
      dropped += answer.dropped;
      return answer.items ?? readByRules(c.notes, c.callDate); // same fallback as the app
    });
    const report = { model: model.model, ...result, unproven_items_removed: dropped, rejected: calls.filter((c) => c.outcome !== "ok").map((c) => c.outcome), cost_usd: +calls.reduce((t, c) => t + c.cost, 0).toFixed(4) };
    console.log(JSON.stringify(report, null, 2));
    if (calls.some((c) => /^(http_|unreachable)/.test(c.outcome))) {
      console.error("Some calls never got an answer, so this is not a fair score and was not saved. http_401 means the key is wrong; http_400 or http_403 can mean no credit.");
      process.exit(1);
    }
    if (flag("--write")) writeFileSync(new URL("./calls.results.model.json", import.meta.url), JSON.stringify(report, null, 2));
  } else {
    const result = await scoreCalls((c) => readByRules(c.notes, c.callDate));
    console.log(JSON.stringify(result, null, 2));
    if (flag("--write")) writeFileSync(new URL("./calls.results.json", import.meta.url), JSON.stringify(result, null, 2));
    if (flag("--assert")) {
      const pass = result.found >= FLOOR.found && result.wrong_tasks <= FLOOR.wrong_tasks;
      console.log(pass ? "PASS" : `FAIL: must find at least ${FLOOR.found} with at most ${FLOOR.wrong_tasks} wrong tasks`);
      process.exit(pass ? 0 : 1);
    }
  }
}
