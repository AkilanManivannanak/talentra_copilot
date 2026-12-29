import { describe, expect, it } from "vitest";
import { interpret } from "../server/interpret.ts";
import { answerByRules, sensitive } from "../server/reviews.ts";

// Wednesday, Thursday and Friday, January 13 to 15, 2027, at 10:00 AM New York time.
const slots = [
  { start: "2027-01-13T15:00:00Z", end: "2027-01-13T15:45:00Z" },
  { start: "2027-01-14T15:00:00Z", end: "2027-01-14T15:45:00Z" },
  { start: "2027-01-15T15:00:00Z", end: "2027-01-15T15:45:00Z" },
];
const read = (text: string) => interpret(text, slots, "America/New_York");

describe("a reply that names a day but has not committed is never a booking", () => {
  for (const text of [
    "I'll aim for Thursday, but no promises.",
    "Hopefully Friday, I need to see how the week goes.",
    "Wednesday, if I can get the afternoon off.",
    "Let's say Thursday tentatively.",
    "I'll try to make Wednesday work.",
  ])
    it(text, () => expect(read(text).intent).toBe("unclear"));
});

describe("a reply that changes its answer goes to a person instead of booking the first day", () => {
  for (const text of [
    "Friday is good. On second thought, Thursday would be easier.",
    "Wednesday works. Wait, I have a dentist appointment then.",
    "Thursday. Scratch that, I'm away that day.",
    "Actually, make it Friday rather than Wednesday.",
  ])
    it(text, () => expect(read(text).intent).toBe("unclear"));
});

describe("plain answers still book", () => {
  it("a clear choice", () => expect(read("Thursday works for me.")).toMatchObject({ intent: "confirm", slot: 1 }));
  it("can't wait is not a change of mind", () => expect(read("Friday is perfect, can't wait!")).toMatchObject({ intent: "confirm", slot: 2 }));
  it("actually as emphasis", () => expect(read("Wednesday actually suits me best.")).toMatchObject({ intent: "confirm", slot: 0 }));
});

describe("a disputed charge always goes to a person", () => {
  for (const text of [
    "There's a payment on my card for an item I didn't buy.",
    "Why was I charged for a subscription? I never signed up or ordered anything.",
    "This order isn't mine, please explain the charge.",
  ])
    it(text, () => expect(sensitive(text)).not.toBeNull());
  it("an ordinary billing question is not flagged", () => expect(sensitive("Where do I find last month's invoice?")).toBeNull());
});

describe("help articles match words that end in a silent e", () => {
  const articles = [
    { id: 1, title: "Track your order", body: "Your tracking link is in the shipping email. Standard delivery takes 3 to 5 business days." },
    { id: 2, title: "Reset your password", body: "Choose Forgot password on the sign-in page. Check your spam folder if it does not arrive." },
    { id: 3, title: "Download an invoice", body: "Open Billing and choose Invoices. Each invoice can be saved as a PDF." },
  ];
  it("takes and take", () => expect(answerByRules("How many days does standard shipping take?", articles).article?.id).toBe(1));
  it("arrive and arrived", () => expect(answerByRules("The reset password email hasn't arrived yet.", articles).article?.id).toBe(2));
  it("still says no when nothing fits", () => expect(answerByRules("Do you sell gift cards?", articles).article).toBeNull());
});

describe("a request for a different time on the same day is not a booking", () => {
  for (const text of ["Thursday is fine if we can make it an hour later.", "Friday works, but could we start 15 mins earlier?", "Wednesday, but can we make it a bit later?"])
    it(text, () => expect(read(text).intent).not.toBe("confirm"));
});

describe("a day marked as a no is not chosen", () => {
  it("lists each answer", () => expect(read("Wednesday's a no, Thursday's a no, but Friday works.")).toMatchObject({ intent: "confirm", slot: 2 }));
  it("a single no", () => expect(read("Thursday is a no for me.").intent).not.toBe("confirm"));
});

describe("a weekday and a date that disagree go to a person", () => {
  // In January 2027 the 13th is a Wednesday and the 15th is a Friday.
  for (const text of ["Thursday, January 13 works.", "Friday the 14th is great.", "Wednesday, 15th January suits me.", "See you Thurs Jan. 15th!"])
    it(text, () => expect(read(text).intent).toBe("unclear"));
  for (const [text, slot] of [["Thursday, January 14 works.", 1], ["Friday the 15th is great.", 2], ["Wed, Jan 13th works for me.", 0], ["Wednesday 10am works.", 0]] as const)
    it(`${text} still books`, () => expect(read(text)).toMatchObject({ intent: "confirm", slot }));
});
