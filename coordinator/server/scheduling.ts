import { DateTime, Interval } from "luxon";

export interface Slot {
  start: string;
  end: string;
}
export interface Constraints {
  notBefore?: string;
  part?: "morning" | "afternoon" | "evening";
  exclude: number[];
  only: number[];
}
export interface Calendar {
  timezone: string;
  startHour: number;
  endHour: number;
  busy: Slot[];
}

const MINUTES = 45;
const DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];

export const label = (iso: string, zone: string) =>
  DateTime.fromISO(iso, { zone }).setLocale("en-US").toFormat("cccc, LLLL d 'at' h:mm a ZZZZ");

/** Up to three open times on different days, inside the interviewer's hours and sane hours for the candidate. */
export function findSlots(
  calendar: Calendar,
  candidateZone: string,
  now: Date,
  constraints: Constraints = { exclude: [], only: [] },
  count = 3,
): Slot[] {
  const busy = calendar.busy.map((b) => Interval.fromDateTimes(DateTime.fromISO(b.start), DateTime.fromISO(b.end)));
  const earliest = DateTime.max(
    DateTime.fromJSDate(now).plus({ hours: 24 }),
    constraints.notBefore ? DateTime.fromISO(constraints.notBefore, { zone: calendar.timezone }) : DateTime.fromJSDate(now),
  );
  // Vary the time of day across the options, so one busy pattern does not rule out all three.
  const preferred = [10, 14, 16, 11, 13, 15, 9, 12, 17, 18, 19];
  const slots: Slot[] = [];
  let day = earliest.setZone(calendar.timezone).startOf("day");

  for (let i = 0; i < 45 && slots.length < count; i++, day = day.plus({ days: 1 })) {
    if (day.weekday > 5 || constraints.exclude.includes(day.weekday)) continue;
    if (constraints.only.length && !constraints.only.includes(day.weekday)) continue;
    const offset = slots.length;
    const hours = [...preferred.slice(offset), ...preferred.slice(0, offset)];
    for (const hour of hours) {
      if (hour < calendar.startHour) continue;
      const start = day.set({ hour });
      const end = start.plus({ minutes: MINUTES });
      if (end > day.set({ hour: calendar.endHour }) || start < earliest) continue;
      const local = start.setZone(candidateZone);
      if (local.hour < 8 || local.hour >= 20) continue;
      if (constraints.part === "morning" && local.hour >= 12) continue;
      if (constraints.part === "afternoon" && (local.hour < 12 || local.hour >= 17)) continue;
      if (constraints.part === "evening" && local.hour < 17) continue;
      if (busy.some((b) => b.overlaps(Interval.fromDateTimes(start, end)))) continue;
      slots.push({ start: start.toUTC().toISO()!, end: end.toUTC().toISO()! });
      break;
    }
  }
  return slots;
}

/** Read scheduling limits out of a reply: "after January 18", "next week", "mornings", "not Monday". */
export function readConstraints(text: string, offered: Slot[], zone: string, now: Date): Constraints {
  const t = text.toLowerCase();
  const out: Constraints = { exclude: [], only: [] };
  const base = DateTime.fromISO(offered[0]?.start ?? now.toISOString(), { zone });

  if (/\bmornings?\b/.test(t)) out.part = "morning";
  else if (/\bafternoons?\b/.test(t)) out.part = "afternoon";
  else if (/\bevenings?\b|after work/.test(t)) out.part = "evening";

  DAYS.forEach((name, i) => {
    const day = name.slice(0, 3);
    if (new RegExp(`only (free |available )?(on )?${day}`).test(t)) out.only.push(i + 1);
    else if (new RegExp(`(not|no|except|can't do|cannot do|cancel|can't make it on|unable to do) (on )?${day}`).test(t))
      out.exclude.push(i + 1);
    else if (new RegExp(`\\b${name} instead|do(ing)? ${name}\\b`).test(t)) out.only.push(i + 1);
  });

  const month = t.match(/(after|week of|from|until|past)\s+(the\s+)?(january|february|march|april|may|june|july|august|september|october|november|december)?\s*(\d{1,2})/);
  if (month) {
    const named = month[3] ? DateTime.fromFormat(month[3], "LLLL", { locale: "en-US" }).month : base.month;
    let date = base.set({ month: named, day: Number(month[4]) }).startOf("day");
    if (date < base.startOf("day").minus({ days: 31 })) date = date.plus({ years: 1 });
    out.notBefore = (month[1] === "week of" ? date : date.plus({ days: 1 })).toISODate()!;
  } else if (/(next|following) week|that week|later in (the|january|february|march|april)|week after/.test(t)) {
    out.notBefore = base.startOf("week").plus({ weeks: 1 }).toISODate()!;
  } else if (/few days/.test(t)) {
    out.notBefore = base.plus({ days: 3 }).toISODate()!;
  }
  return out;
}

export function ics(id: number, slot: Slot, summary: string, attendees: string[]): string {
  const stamp = (iso: string) => DateTime.fromISO(iso).toUTC().toFormat("yyyyLLdd'T'HHmmss'Z'");
  const safe = (value: string) => value.replace(/([\\;,])/g, "\\$1").replace(/\r?\n/g, "\\n");
  return [
    "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Talentra//Coordinator//EN", "METHOD:PUBLISH", "BEGIN:VEVENT",
    `UID:interview-${id}@talentra`, `DTSTAMP:${stamp(slot.start)}`, `DTSTART:${stamp(slot.start)}`, `DTEND:${stamp(slot.end)}`,
    `SUMMARY:${safe(summary)}`, ...attendees.map((a) => `ATTENDEE:mailto:${a.replace(/[\r\n]/g, "")}`),
    "END:VEVENT", "END:VCALENDAR", "",
  ].join("\r\n");
}
