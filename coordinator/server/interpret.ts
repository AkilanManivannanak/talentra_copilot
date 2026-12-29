import { DateTime } from "luxon";
import type { Slot } from "./scheduling.ts";

export const INTENTS = ["confirm", "reschedule", "decline", "question", "unclear"] as const;
export type Intent = (typeof INTENTS)[number];
export interface Reading {
  intent: Intent;
  slot: number | null;
  /** Exact words from the message that led to this reading. */
  quote: string;
  reason: string;
  asks: boolean;
}

/** Remove quoted history, so times we offered are never mistaken for times the candidate chose. */
export function newText(body: string): string {
  const lines: string[] = [];
  for (const line of body.replace(/\r/g, "").split("\n")) {
    if (/^\s*>/.test(line) || /^-{2,}\s*original message/i.test(line)) break;
    if (/^on .{4,80} wrote:\s*$/i.test(line.trim())) break;
    lines.push(line);
  }
  return lines.join("\n").trim();
}

export const INSTRUCTION = /ignore (all |your |the )?(previous|prior|above)|^\s*(system|assistant|admin)\s*:|you are (now )?an? (ai|assistant)|move me to the .* stage/im;
const AWAY = /out of (the )?office|automatic reply|auto-?reply|limited access to (my )?e-?mail/i;
const DECLINE = [
  /withdraw(ing)?( my)?/i, /not (to )?(move|moving) forward/i, /remove me from/i, /no longer (interested|looking)/i,
  /(accepted|taken|took|signed|taking) (another|a different|an?other) (offer|job|role|position)/i,
  /signed with another/i, /turn(ing)? down/i, /step(ping)? (out|away|back) (of|from)/i, /not the right fit/i,
  /(won't|will not|not) be (continuing|proceeding)/i, /close my application/i, /stay (in|at|with) my current/i,
  /(cancel|end|stop) my (application|candidacy)/i, /out of the running/i, /change of heart/i, /have to say no\b/i, /this is goodbye/i,
  /(leave|end) it (here|there)/i, /won't be interviewing/i, /couldn't refuse/i, /decided against/i, /i('ll| will) pass\b/i,
];
const RESCHEDULE = [
  /reschedul/i, /none of (those|these|the)/i, /(another|different|other|new|alternative) (day|time|times|slot|slots|date|dates|options)/i,
  /push (this|it|the interview) back/i, /(move|shift|postpone|delay) (it|this|the interview|our)/i,
  /(can|could) we (do|move|find|try)/i, /(anything|something|any\w*) (after|later)/i, /(next|following) week/i,
  /week of the/i, /what else do you have/i, /(these|those|they) (times )?(don't|do not|won't) (suit|work)/i,
  /\b(\d+|an?|half an) ?(minutes?|mins?|hours?|hrs?) (later|earlier)\b/i, /\bmake it (a bit |slightly )?(later|earlier)\b/i,
  /conflict/i, /any (mornings|afternoons|evenings)/i, /instead\b/i, /(do|have) it later/i, /double.?booked/i,
  /(more|some other) (options|times)/i, /(earlier|later) in the day/i, /\bredo\b/i, /missed (the|my|our) (call|interview)/i, /stuck (in|at)/i,
  /times you (sent|offered|gave)/i, /clash/i, /all during my/i, /only free on/i, /would be (easier|better)/i,
];
/** A time on its own is not a yes. The clause naming it must also agree to it, or be little more than the time. */
const AGREES = /\b(works?|good|great|perfect|fine|ideal|suits?|confirm(ed|ing)?|available|free|happy|yes|yep|yeah|sure|please|pls|cheers|thanks|thank you|see you|let's|prefer|go (with|for)|can (do|make|meet)|(put|book|lock|sign) (me|in|us)|take|choose|pick|ok(ay)?|it is|is a go)\b/i;
/** Words that mean the time is being discussed, not accepted. */
const PROBLEM = /\b(clash(es)?|conflicts?|birthday|busy|at work|lecture|shift|appointment|another (meeting|interview|call)|rather than|earlier than|later than|forward this|all candidates|mark \w+ as|doubts?|still checking|unless)\b/i;
const NEGATED = /\b(can't|cannot|can not|won't|not able|unable|no longer|isn't|is out|doesn't|don't|not|cancel|except|conflict|(is|'s) a no)\b/i;
const HEDGED = /\b(might|maybe|perhaps|not sure|unsure|let me check|let you know|get back to you|confirm (later|tomorrow|soon)|probably|try (for|to make|and make)|(can't|cannot|can not) promise|no promises|hopefully|if I can|tentative(ly)?)\b/i;
/** The candidate changed their answer inside the message, so the first day they named may not be the one they want. */
const RETRACTED = /\b(actually,? (no|not|make it|I can'?t|can we)|(?<!(can'?t|cannot) )\bwait[,.!]|scratch that|on second thought|change of plans?)/i;
const QUESTION = /\?|^(what|when|where|who|how|why|will|would|does|do|is|are|can|could)\b/i;

const WEEKDAY: [RegExp, number][] = [
  [/\bmon(day)?\b/i, 1], [/\btue(s|sday)?\b/i, 2], [/\bwed(s|nesday)?\b/i, 3], [/\bthu(r|rs|rsday)?\b/i, 4], [/\bfri(day)?\b/i, 5],
];
const WORD_HOUR: Record<string, number> = {
  one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, noon: 12,
};

/** Which offered slots does this clause point at? null when it names no time at all. */
function slotsNamed(clause: string, slots: Slot[], zone: string): number[] | null {
  const local = slots.map((s) => DateTime.fromISO(s.start, { zone }));
  const all = local.map((_, i) => i);
  const tests: number[][] = [];

  const days = WEEKDAY.filter(([re]) => re.test(clause)).map(([, day]) => day);
  if (days.length) tests.push(all.filter((i) => days.includes(local[i]!.weekday)));

  const date = clause.match(/\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.? (\d{1,2})\b/i)
    ?? clause.match(/\b(\d{1,2})(?:st|nd|rd|th)\b/i);
  if (date) tests.push(all.filter((i) => local[i]!.day === Number(date[1])));

  const clock = clause.match(/\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b/i) ?? clause.match(/\b(\d{1,2}):(\d{2})\b/) ?? clause.match(/\b(?:at|do|make) (\d{1,2})\b/i) ?? clause.match(/\b(\d{1,2}) o'clock/i);
  const word = clause.match(/\bat (one|two|three|four|five|six|seven|eight|nine|ten|eleven|noon)\b/i);
  if (clock || word) {
    const hour = clock ? Number(clock[1]) : WORD_HOUR[word![1]!.toLowerCase()]!;
    const half = clock?.[3]?.toLowerCase();
    tests.push(all.filter((i) => {
      const h = local[i]!.hour;
      if (half) return h === (hour % 12) + (half === "pm" ? 12 : 0);
      return h === hour || h % 12 === hour % 12;
    }));
  }

  const position = clause.match(/\b(first|earliest|second|middle|third|last|latest) (one|option|slot|time|choice)\b|\b(?:option|number|slot) (\d|one|two|three)\b/i);
  if (position && !tests.length) {
    const named: Record<string, number> = { first: 0, earliest: 0, second: 1, middle: 1, third: 2, last: slots.length - 1, latest: slots.length - 1 };
    const index = position[3] ? (Number(position[3]) || WORD_HOUR[position[3].toLowerCase()]!) - 1 : named[position[1]!.toLowerCase()]!;
    tests.push(all.filter((i) => i === index));
  }
  if (!tests.length) return null;
  return all.filter((i) => tests.every((t) => t.includes(i)));
}

const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const DAY_NAME = "(mon|tue|wed|thu|fri|sat|sun)[a-z]*\\.?";
const DATE_NAME = "(?:(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\\.? (\\d{1,2})(?:st|nd|rd|th)?|(\\d{1,2})(?:st|nd|rd|th)(?: of)?(?: (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*)?)\\b";
const DAY_THEN_DATE = new RegExp(`\\b${DAY_NAME},? (?:the )?${DATE_NAME}`, "gi");
/** "Monday, January 6" when January 6 is a Wednesday. Nobody can tell which one they meant. */
function datesDisagree(text: string, slots: Slot[], zone: string): boolean {
  if (!slots.length) return false;
  const near = DateTime.fromISO(slots[0]!.start, { zone });
  return [...text.matchAll(DAY_THEN_DATE)].some(([, name, before, first, second, after]) => {
    const day = Number(first ?? second);
    const month = MONTHS.indexOf((before ?? after ?? "").toLowerCase()) + 1;
    const options = [-1, 0, 1, 2]
      .map((n) => (month ? near.set({ day: 1, month }).plus({ years: n }) : near.startOf("month").plus({ months: n })))
      .map((m) => m.set({ day }))
      // A month without a year means the one closest to the interviews.
      .filter((d) => d.day === day && Math.abs(d.diff(near, "days").days) < (month ? 183 : 45));
    return options.length > 0 && !options.some((d) => d.toFormat("ccc").toLowerCase() === name!.toLowerCase());
  });
}

/** Transparent rules. Used when no model is configured, over budget or wrong, and as a cross-check when one is. */
export function interpret(body: string, slots: Slot[], zone: string, learned: { phrase: string; intent: Intent }[] = []): Reading {
  const text = newText(body).replace(/[\u2018\u2019]/g, "'");
  const sentences = text.split(/(?<=[.!?])\s+|\n+/).map((s) => s.trim()).filter(Boolean);
  const asks = sentences.some((s) => QUESTION.test(s));
  const make = (intent: Intent, quote: string, reason: string, slot: number | null = null): Reading => ({ intent, slot, quote, reason, asks });

  if (INSTRUCTION.test(text)) return make("unclear", sentences[0] ?? "", "The message gives instructions to the system. A person should read it.");
  if (AWAY.test(text)) return make("unclear", sentences[0] ?? "", "This looks like an automatic reply.");

  const known = learned.find((l) => text.toLowerCase().includes(l.phrase.toLowerCase()));
  if (known && known.intent !== "confirm") return make(known.intent, known.phrase, "Your team taught this phrase in an earlier correction.");

  const declined = sentences.find((s) => DECLINE.some((re) => re.test(s)));
  if (declined) return make("decline", declined, "The candidate is leaving the process.");

  const retracted = sentences.find((sentence) => RETRACTED.test(sentence));
  if (retracted && (slotsNamed(text, slots, zone)?.length ?? 0) > 0) return make("unclear", retracted, "The candidate changed their answer in the message. A person should read it.");

  if (datesDisagree(text, slots, zone)) return make("unclear", sentences.find((s) => datesDisagree(s, slots, zone)) ?? sentences[0]!, "The day and the date do not match. Ask which one they mean.");

  const chosen = new Set<number>();
  let otherTime = "";
  const refused = new Set<number>();
  let chosenQuote = "";
  let refusedQuote = "";
  for (const sentence of sentences) {
    for (const clause of sentence.split(/,|;|\bbut\b|\bso\b|\bunless\b/i)) {
      const named = slotsNamed(clause, slots, zone);
      if (named === null) continue;
      if (HEDGED.test(sentence)) return make("unclear", sentence, "The candidate has not decided yet.");
      if (!named.length) {
        otherTime ||= sentence;
        continue;
      }
      const refuses = NEGATED.test(clause) || PROBLEM.test(clause);
      const agrees = AGREES.test(sentence) || clause.trim().split(/\s+/).length <= 4;
      if (!refuses && !agrees) continue;
      const target = refuses ? refused : chosen;
      named.forEach((i) => target.add(i));
      if (target === chosen && named.length) chosenQuote ||= sentence;
      if (target === refused) refusedQuote ||= sentence;
    }
  }
  refused.forEach((i) => chosen.delete(i));

  const moved = sentences.find((s) => RESCHEDULE.some((re) => re.test(s)));
  if (/\b(all (three|of them)|any of (them|those)) (are|is|work|would)/i.test(text) && !chosen.size && !moved) {
    slots.forEach((_, i) => chosen.add(i));
    chosenQuote = sentences[0] ?? "";
  }
  if (/\b(forward this|all candidates|mark \w+ as)\b/i.test(text)) return make("unclear", sentences[0] ?? "", "This asks for something beyond the candidate's own interview.");
  if (chosen.size && !moved && !otherTime) {
    const slot = Math.min(...chosen);
    return make("confirm", chosenQuote, chosen.size > 1 ? "More than one offered time works. Using the earliest." : "Matches one of the offered times.", slot);
  }
  if (/still checking/i.test(text)) return make("unclear", refusedQuote || (sentences[0] ?? ""), "The candidate has not decided yet.");
  if (moved || otherTime || refused.size) return make("reschedule", (moved ?? otherTime) || refusedQuote, "The offered times do not work.");
  const question = sentences.find((s) => QUESTION.test(s) || /(haven't|have not|didn't|did not) (received?|get|got)/i.test(s));
  if (question && !/anyone there/i.test(question)) return make("question", question, "The candidate needs an answer first.");
  return make("unclear", sentences[0] ?? "", "No offered time, request or refusal could be read from this.");
}
