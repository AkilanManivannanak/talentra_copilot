import { DateTime } from "luxon";

const DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const COUNT: Record<string, number> = { a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, ten: 10 };
const MONTH = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?";

/** Finds the words that name a day, so they can be shown to a person and worked out in code. */
export const WHEN = new RegExp(
  [
    "\\b\\d{4}-\\d{2}-\\d{2}\\b",
    `\\b(?:${MONTH})\\.? \\d{1,2}(?:st|nd|rd|th)?\\b`,
    `\\b\\d{1,2}(?:st|nd|rd|th)? (?:of )?(?:${MONTH})\\b`,
    "\\b\\d{1,2}/\\d{1,2}\\b",
    "\\b(?:in|within) (?:\\d+|an?|one|two|three|four|five|six|seven|ten) (?:business |working )?(?:days?|weeks?)\\b",
    "\\b(?:end of (?:the |this )?(?:day|week|month)|eod|eow|eom)\\b",
    `\\b(?:next |this |on |by )?(?:${DAYS.join("|")})\\b`,
    "\\b(?:today|tonight|tomorrow)\\b",
  ].join("|"), "i");

/**
 * Turn "by Friday" into a date, counted from the day of the call. A model is never asked to do this.
 * Returns null for anything vague ("next week", "soon"), so a person picks the day.
 */
export function resolveDay(words: string, callDate: string): string | null {
  const text = words.toLowerCase().match(WHEN)?.[0];
  const call = DateTime.fromISO(callDate, { zone: "utc" });
  if (!text || !call.isValid) return null;
  const out = (d: DateTime) => (d.isValid ? d.toISODate() : null);
  /** A date without a year means the next time it comes round, or the last few days if someone is late writing it up. */
  const dated = (month: number, day: number) => {
    const d = DateTime.fromObject({ year: call.year, month, day }, { zone: "utc" });
    return out(d.isValid && d < call.minus({ days: 7 }) ? d.plus({ years: 1 }) : d);
  };
  const iso = text.match(/\d{4}-\d{2}-\d{2}/);
  if (iso) return out(DateTime.fromISO(iso[0], { zone: "utc" }));
  const named = text.match(new RegExp(`(${MONTH})\\.? (\\d{1,2})`)) ?? text.match(new RegExp(`(\\d{1,2})(?:st|nd|rd|th)? (?:of )?(${MONTH})`));
  if (named) {
    const [a, b] = [named[1]!, named[2]!];
    const [month, day] = /^\d/.test(a) ? [b, a] : [a, b];
    return dated(MONTHS.indexOf(month.slice(0, 3)) + 1, Number(day));
  }
  const slash = text.match(/(\d{1,2})\/(\d{1,2})/);
  if (slash) return dated(Number(slash[1]), Number(slash[2]));
  const away = text.match(/(?:in|within) (\w+) (business |working )?(day|week)/);
  if (away) {
    const n = COUNT[away[1]!] ?? Number(away[1]);
    if (!Number.isFinite(n)) return null;
    if (away[3] === "week") return out(call.plus({ weeks: n }));
    if (!away[2]) return out(call.plus({ days: n }));
    let day = call;
    for (let left = n; left > 0; ) { day = day.plus({ days: 1 }); if (day.weekday <= 5) left--; }
    return out(day);
  }
  if (/^(today|tonight|eod|end of( the| this)? day)/.test(text)) return out(call);
  if (text === "tomorrow") return out(call.plus({ days: 1 }));
  if (/^(eow|end of( the| this)? week)/.test(text)) return out(call.plus({ days: (5 - call.weekday + 7) % 7 }));
  if (/^(eom|end of( the| this)? month)/.test(text)) return out(call.endOf("month"));
  const weekday = DAYS.findIndex((d) => text.endsWith(d)) + 1;
  if (!weekday) return null;
  // "Next Friday" is the one in the following calendar week. A bare "Friday" is the first one after the call.
  if (text.startsWith("next ")) return out(call.startOf("week").plus({ weeks: 1, days: weekday - 1 }));
  return out(call.plus({ days: (weekday - call.weekday + 7) % 7 || 7 }));
}
