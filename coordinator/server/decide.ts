import { type Candidate, GAP, type Proposal, UserError, plan } from "./agent.ts";
import { audit } from "./audit.ts";
import type { User } from "./auth.ts";
import { type Db, type Queryable, one } from "./db.ts";
import type { Intent } from "./interpret.ts";
import { eventId } from "./connectors.ts";
import { type Slot, label } from "./scheduling.ts";

async function lock(q: Queryable, id: number, version: number): Promise<Proposal> {
  const proposal = await one<Proposal>(q, "select * from proposals where id = $1 for update", [id]);
  if (!proposal) throw new UserError("Not found.", 404);
  if (proposal.status !== "pending") throw new UserError("Someone already handled this.", 409);
  if (proposal.version !== version) throw new UserError("This changed while you were looking at it. Review the new version.", 409);
  return proposal;
}

const isOverlap = (error: unknown) => (error as { code?: string }).code === "23P01";

/** Approve: the only place in the codebase where a booking, stage change or outgoing draft is created. */
export async function approve(db: Db, user: User, id: number, input: { version: number; draft: string; seconds: number }, now = new Date(), env: Record<string, string | undefined> = process.env): Promise<void> {
  try {
    await db.tx(async (q) => {
      const proposal = await lock(q, id, input.version);
      const candidate = (await one<Candidate>(q, "select * from candidates where id = $1", [proposal.candidate_id]))!;
      const { action } = proposal;
      if (input.draft.includes("[[")) throw new UserError(`Replace "${GAP}" before approving.`);
      if (!input.draft.trim()) throw new UserError("The reply is empty.");

      const promised: Slot[] = action.type === "book" ? [action.slot] : action.type === "offer" ? action.slots : [];
      for (const slot of promised) {
        if (!input.draft.includes(label(slot.start, candidate.timezone))) throw new UserError(`The reply no longer mentions ${label(slot.start, candidate.timezone)}, but approving would still use that time. Put it back, or change the reading.`);
        if (Date.parse(slot.start) <= now.getTime()) throw new UserError("One of these times has already passed. Change the reading to get new ones.", 409);
      }

      let stage: string | null = null;
      if (action.type === "book") {
        // The calendar may have changed since this time was offered.
        const clash = await one(q, "select 1 from busy where interviewer_id = $1 and tstzrange(starts_at, ends_at) && tstzrange($2, $3)", [action.interviewerId, action.slot.start, action.slot.end]);
        if (clash) throw new UserError("The interviewer is no longer free at that time. Change the reading to offer new times.", 409);
        await cancelInterview(q, id, candidate.id);
        const made = await one<{ id: number }>(q, "insert into interviews (candidate_id, interviewer_id, starts_at, ends_at) values ($1,$2,$3,$4) returning id", [candidate.id, action.interviewerId, action.slot.start, action.slot.end]);
        const event = eventId(env, made!.id, action.slot.start);
        await q.query("update interviews set calendar_event = $2 where id = $1", [made!.id, event]);
        const host = await one<{ email: string }>(q, "select email from interviewers where id = $1", [action.interviewerId]);
        await queue(q, id, "calendar_event", { event, summary: `${candidate.role_title} interview: ${candidate.name}`, start: action.slot.start, end: action.slot.end, interviewer: host!.email, candidate: candidate.email });
        stage = "Interview";
      }
      if (action.type === "offer" || action.type === "withdraw") {
        await cancelInterview(q, id, candidate.id);
        if (candidate.stage === "Interview") stage = "Screening";
      }
      if (action.type === "withdraw") stage = "Rejected";
      if (action.type !== "reply" && action.type !== "none") await q.query("update offers set status = 'closed' where candidate_id = $1 and status = 'open'", [candidate.id]);
      if (action.type === "offer") await q.query("insert into offers (candidate_id, interviewer_id, slots) values ($1,$2,$3)", [candidate.id, action.interviewerId, JSON.stringify(action.slots)]);

      const mail = await one<{ thread_id: string | null; rfc_id: string | null; subject: string | null }>(q, "select thread_id, rfc_id, subject from messages where id = $1", [proposal.message_id]);
      const subject = mail?.thread_id && mail.subject ? (/^re:/i.test(mail.subject) ? mail.subject : `Re: ${mail.subject}`) : `Your ${candidate.role_title} interview`;
      await queue(q, id, "gmail_draft", { to: candidate.email, subject, body: input.draft, thread: mail?.thread_id ?? null, replyTo: mail?.rfc_id ?? null });
      if (stage) {
        await q.query("update candidates set stage = $1 where id = $2", [stage, candidate.id]);
        await queue(q, id, "talentra_stage", { candidate: candidate.talentra_id, stage });
        await queue(q, id, "airtable_stage", { record: candidate.airtable_id, stage });
      }
      await q.query("update proposals set status = 'approved', draft = $2, decided_at = $3, decided_by = $4, handling_seconds = $5 where id = $1",
        [id, input.draft, now, user.id, Math.max(1, Math.min(3600, Math.round(input.seconds)))]);
      await audit(q, user.email, "approved", `proposal:${id}`, { action: action.type, edited: input.draft !== proposal.draft, stage });
    });
  } catch (error) {
    if (isOverlap(error)) throw new UserError("That time was just taken by another candidate. Change the reading to offer new times.", 409);
    throw error;
  }
}

/** Take a booked interview off our own list and off Google Calendar. */
async function cancelInterview(q: Queryable, proposal: number, candidate: number): Promise<void> {
  const old = await q.query<{ calendar_event: string | null }>("update interviews set status = 'cancelled' where candidate_id = $1 and status = 'booked' returning calendar_event", [candidate]);
  for (const { calendar_event } of old) if (calendar_event) await queue(q, proposal, "calendar_cancel", { event: calendar_event });
}

const queue = (q: Queryable, proposal: number, channel: string, payload: object) =>
  q.query("insert into outbox (proposal_id, channel, payload) values ($1,$2,$3)", [proposal, channel, JSON.stringify(payload)]);

/** A person says the agent misread the message. Re-plan, and optionally teach it the phrase that mattered. */
export async function correct(db: Db, user: User, id: number, input: { version: number; intent: Intent; slot: number | null; phrase?: string }, now = new Date()): Promise<void> {
  await db.tx(async (q) => {
    const proposal = await lock(q, id, input.version);
    if (!proposal.message_id) throw new UserError("There is no message to re-read.");
    const candidate = (await one<Candidate>(q, "select * from candidates where id = $1", [proposal.candidate_id]))!;
    const { body } = (await one<{ body: string }>(q, "select body from messages where id = $1", [proposal.message_id]))!;
    const phrase = input.phrase?.trim() || null;
    if (phrase) {
      if (!body.toLowerCase().includes(phrase.toLowerCase())) throw new UserError("The phrase has to be copied from the message.");
      if (phrase.split(/\s+/).length < 2) throw new UserError("Pick at least two words, so it does not match unrelated messages.");
      if (input.intent === "confirm" || input.intent === "unclear") throw new UserError("Phrases can teach reschedule, decline and question. A booking always needs a named time.");
    }
    const step = await plan(q, candidate, { intent: input.intent, slot: input.slot, quote: phrase ?? "", reason: `Changed by ${user.name}.`, asks: false }, body, now);
    await q.query(
      "update proposals set intent=$2, action=$3, draft=$4, reason=$5, quote=$6, source='person', needs_care=false, corrected=true, version=version+1 where id=$1",
      [id, input.intent, JSON.stringify(step.action), step.draft, step.reason, phrase ?? proposal.quote]);
    await q.query("insert into corrections (proposal_id, from_intent, to_intent, phrase, created_by) values ($1,$2,$3,$4,$5)", [id, proposal.intent, input.intent, phrase, user.id]);
    if (phrase) await q.query("insert into learned_phrases values ($1,$2,$3) on conflict (phrase) do update set intent = excluded.intent, created_by = excluded.created_by", [phrase.toLowerCase(), input.intent, user.id]);
    await audit(q, user.email, "corrected", `proposal:${id}`, { from: proposal.intent, to: input.intent, taught: phrase });
  });
}

export async function dismiss(db: Db, user: User, id: number, input: { version: number; seconds: number }, now = new Date()): Promise<void> {
  await db.tx(async (q) => {
    await lock(q, id, input.version);
    await q.query("update proposals set status='dismissed', decided_at=$2, decided_by=$3, handling_seconds=$4 where id=$1", [id, now, user.id, Math.max(1, Math.min(3600, Math.round(input.seconds)))]);
    await audit(q, user.email, "dismissed", `proposal:${id}`);
  });
}
