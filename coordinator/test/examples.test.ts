import { DateTime } from "luxon";
import { describe, expect, it } from "vitest";
import { interpret } from "../server/interpret.ts";
import { sensitive } from "../server/reviews.ts";
import { REPLIES, REVIEWS } from "../web/example-texts.ts";

// The main README tells visitors what each of these does. If one changes, the README is wrong.
const zone = "America/New_York";
const offers = (first: string) => [0, 1, 2].map((n) => {
  const start = DateTime.fromISO(first, { zone }).plus({ days: n });
  return { start: start.toUTC().toISO()!, end: start.plus({ minutes: 45 }).toUTC().toISO()!, label: start.toFormat("cccc, LLLL d 'at' h:mm a ZZZZ") };
});
const EXPECTED: Record<string, string> = { yes: "confirm", later: "reschedule", wait: "unclear", date: "unclear", orders: "unclear", sarcasm: "confirm" };

describe("the examples in the README do what it says", () => {
  it("covers every example", () => expect(Object.keys(EXPECTED).sort()).toEqual(Object.keys(REPLIES).sort()));
  for (const first of ["2026-12-30T10:00", "2027-01-05T14:00", "2027-03-01T09:00"])
    for (const [name, intent] of Object.entries(EXPECTED))
      it(`${name}, offers from ${first}`, () => {
        const slots = offers(first);
        expect(interpret(REPLIES[name]!(slots), slots, zone).intent).toBe(intent);
      });
  it("the disputed charge goes to a person", () => expect(sensitive(REVIEWS.charge!.text)).not.toBeNull());
});
