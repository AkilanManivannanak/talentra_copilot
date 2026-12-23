import { audit } from "./audit.ts";
import { type Db, type Queryable, one } from "./db.ts";
import { type Intent, type Reading, interpret } from "./interpret.ts";
import { type ModelConfig, logCall, modelStatus, readWithModel } from "./llm.ts";
import { type Calendar, type Constraints, type Slot, findSlots, label, readConstraints } from "./scheduling.ts";

export type Action =
  | { type: "book"; slot: Slot; interviewerId: number }
  | { type: "offer"; slots: Slot[]; interviewerId: number }
  | { type: "withdraw" }
  | { type: "reply" }
  | { type: "none" };

export interface Candidate {
  id: number; name: string; email: string; timezone: string; role_title: string; stage: string;
  talentra_id: string | null; airtable_id: string | null;
}
export interface Proposal {
  id: number; message_id: number | null; candidate_id: number; intent: Intent | "offer"; action: Action; draft: string;
  quote: string; reason: string; source: string; needs_care: boolean; version: number; status: string;
}
interface Interviewer { id: number; name: string; email: string; timezone: string; start_hour: number; end_hour: number }

/** Marks a gap only a person can fill. A draft that still contains one cannot be approved. */
export const GAP = "[[write the answer here]]";

export async function getSetting<T>(q: Queryable, key: string, fallback: T): Promise<T> {
  return (await one<{ value: T }>(q, "select value from settings where key = $1", [key]))?.value ?? fallback;
}

async function calendarFor(q: Queryable, person: Interviewer, exceptCandidate: number): Promise<Calendar> {
  const taken = await q.query<{ starts_at: Date; ends_at: Date }>(
    `select starts_at, ends_at from busy where interviewer_id = $1
     union all select starts_at, ends_at from interviews where interviewer_id = $1 and status = 'booked'`,
    [person.id],
  );
  const held = await q.query<{ slots: Slot[] }>(
    "select slots from offers where interviewer_id = $1 and status = 'open' and candidate_id <> $2",
    [person.id, exceptCandidate],
  );
  return {
    timezone: person.timezone, startHour: person.start_hour, endHour: person.end_hour,
    busy: [...taken.map((b) => ({ start: b.starts_at.toISOString(), end: b.ends_at.toISOString() })), ...held.flatMap((h) => h.slots)],
  };
}

async function openTimes(q: Queryable, candidate: Candidate, now: Date, limits?: Constraints, avoid: Slot[] = []) {
  const people = await q.query<Interviewer>("select * from interviewers order by id");
  let best: { person: Interviewer; slots: Slot[] } | undefined;
  for (const person of people) {
    const calendar = await calendarFor(q, person, candidate.id);
    calendar.busy.push(...avoid);
    const slots = findSlots(calendar, candidate.timezone, now, limits);
    if (slots.length > (best?.slots.length ?? 0)) best = { person, slots };
    if (slots.length === 3) break;
  }
  return best;
}

const first = (c: Candidate) => c.name.split(" ")[0];
const list = (slots: Slot[], zone: string) => slots.map((s) => `- ${label(s.start, zone)}`).join("\n");

/** Turn a reading into one concrete next step and the message that goes with it. */
export async function plan(q: Queryable, candidate: Candidate, reading: Reading, body: string, now: Date): Promise<{ action: Action; draft: string; reason: string }> {
  const offer = await one<{ slots: Slot[]; interviewer_id: number }>(q, "select slots, interviewer_id from offers where candidate_id = $1 and status = 'open'", [candidate.id]);
  const answer = reading.asks ? `\n\nOn your question: ${GAP}` : "";
  const close = "\n\nBest,\nRecruiting";
  const wait = (reason: string) => ({ action: { type: "none" } as Action, draft: `Hi ${first(candidate)},\n\n${GAP}${close}`, reason });

  if (reading.intent === "confirm") {
    const slot = reading.slot === null ? undefined : offer?.slots[reading.slot];
    if (!offer || !slot) return wait("They accept a time, but no matching offer is open.");
    return {
      action: { type: "book", slot, interviewerId: offer.interviewer_id },
      draft: `Hi ${first(candidate)},\n\nYou're booked for your ${candidate.role_title} interview:\n${list([slot], candidate.timezone)}\n\nA calendar invite will follow.${answer}${close}`,
      reason: reading.reason,
    };
  }
  if (reading.intent === "reschedule") {
    const limits = readConstraints(body, offer?.slots ?? [], candidate.timezone, now);
    const found = await openTimes(q, candidate, now, limits, offer?.slots);
    if (!found) return wait("No open times fit what they asked for.");
    return {
      action: { type: "offer", slots: found.slots, interviewerId: found.person.id },
      draft: `Hi ${first(candidate)},\n\nNo problem. Would one of these work instead?\n${list(found.slots, candidate.timezone)}${answer}${close}`,
      reason: reading.reason,
    };
  }
  if (reading.intent === "decline")
    return {
      action: { type: "withdraw" },
      draft: `Hi ${first(candidate)},\n\nThank you for letting us know, and for the time you gave us. We've closed your application for ${candidate.role_title} and wish you well.${close}`,
      reason: reading.reason,
    };
  if (reading.intent === "question")
    return { action: { type: "reply" }, draft: `Hi ${first(candidate)},\n\nThanks for asking. ${GAP}${close}`, reason: reading.reason };
  return wait(reading.reason);
}

export class UserError extends Error {
  constructor(message: string, readonly status = 400) { super(message); }
}

export async function readMessage(db: Queryable, model: ModelConfig | null, candidate: Candidate, body: string): Promise<{ reading: Reading; source: string; care: boolean }> {
  const offer = await one<{ slots: Slot[] }>(db, "select slots from offers where candidate_id = $1 and status = 'open'", [candidate.id]);
  const learned = await db.query<{ phrase: string; intent: Intent }>("select phrase, intent from learned_phrases order by length(phrase) desc");
  const slots = offer?.slots ?? [];
  const rules = interpret(body, slots, candidate.timezone, learned);
  // Messages that try to instruct the system are never sent to a model.
  const hostile = /instructions to the system|beyond the candidate/.test(rules.reason);
  const usable = hostile ? { why: "rules" } : await modelStatus(db, model);
  if ("why" in usable) return { reading: rules, source: usable.why, care: hostile || usable.why !== "rules" || rules.intent === "confirm" || rules.intent === "decline" };

  const { reading, outcome } = await readWithModel(usable.model, body, slots, candidate.timezone, [candidate.name], learned, logCall(db));
  if (!reading) return { reading: rules, source: `rules (${outcome})`, care: true };
  // Two independent readers that land on different actions deserve a slower look.
  const disagree = rules.intent !== "unclear" && (rules.intent !== reading.intent || rules.slot !== reading.slot);
  return { reading, source: usable.model.model, care: disagree };
}

export async function receive(db: Db, model: ModelConfig | null, input: { from: string; body: string; externalId?: string; threadId?: string; rfcId?: string; subject?: string }, now = new Date()): Promise<{ proposalId: number; duplicate: boolean }> {
  const candidate = await one<Candidate>(db, "select * from candidates where email = lower($1)", [input.from]);
  if (!candidate) throw new UserError("No candidate has this email address.", 404);
  if (input.externalId) {
    const seen = await one<{ id: number }>(db, "select p.id from proposals p join messages m on m.id = p.message_id where m.external_id = $1", [input.externalId]);
    if (seen) return { proposalId: seen.id, duplicate: true };
  }
  const { reading, source, care } = await readMessage(db, model, candidate, input.body);
  const step = await plan(db, candidate, reading, input.body, now);
  return db.tx(async (q) => {
    const message = await one<{ id: number }>(q,
      "insert into messages (external_id, candidate_id, body, received_at, thread_id, rfc_id, subject) values ($1,$2,$3,$4,$5,$6,$7) on conflict (external_id) do nothing returning id",
      [input.externalId ?? null, candidate.id, input.body, now, input.threadId ?? null, input.rfcId ?? null, input.subject ?? null]);
    if (!message) throw new UserError("This message is already being handled.", 409);
    const proposal = await one<{ id: number }>(q,
      `insert into proposals (message_id, candidate_id, intent, action, draft, quote, reason, source, needs_care, created_at)
       values ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10) returning id`,
      [message.id, candidate.id, reading.intent, JSON.stringify(step.action), step.draft, reading.quote, step.reason, source, care, now]);
    await audit(q, `agent:${source}`, "suggested", `proposal:${proposal!.id}`, { intent: reading.intent, action: step.action.type });
    return { proposalId: proposal!.id, duplicate: false };
  });
}

/** Suggest first interview times. Like everything else, it waits for approval. */
export async function suggestTimes(db: Db, candidateId: number, actor: string, now = new Date()): Promise<number> {
  const candidate = await one<Candidate>(db, "select * from candidates where id = $1", [candidateId]);
  if (!candidate) throw new UserError("Candidate not found.", 404);
  if (await one(db, "select 1 from proposals where candidate_id = $1 and status = 'pending'", [candidateId])) throw new UserError("This candidate already has something waiting for review.", 409);
  const found = await openTimes(db, candidate, now);
  if (!found) throw new UserError("No interviewer has open times in the next few weeks.", 409);
  return db.tx(async (q) => {
    const row = await one<{ id: number }>(q,
      `insert into proposals (candidate_id, intent, action, draft, reason, source, created_at) values ($1,'offer',$2,$3,$4,'calendar',$5) returning id`,
      [candidate.id, JSON.stringify({ type: "offer", slots: found.slots, interviewerId: found.person.id }),
        `Hi ${first(candidate)},\n\nWe'd like to interview you for ${candidate.role_title}. Which of these works best?\n${list(found.slots, candidate.timezone)}\n\nBest,\nRecruiting`,
        `Open on ${found.person.name}'s calendar.`, now]);
    await audit(q, actor, "suggested", `proposal:${row!.id}`, { action: "offer" });
    return row!.id;
  });
}
