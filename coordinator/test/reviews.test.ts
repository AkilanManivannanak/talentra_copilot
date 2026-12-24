import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import type { FastifyInstance } from "fastify";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { buildApp } from "../server/app.ts";
import { verifyAudit } from "../server/audit.ts";
import { hashPassword } from "../server/auth.ts";
import { type Db, one, openDb } from "../server/db.ts";
import { nameScore } from "../server/names.ts";
import { compare, readInvoice } from "../server/reviews.ts";

const PASSWORD = "correct horse battery";
let db: Db;
let app: FastifyInstance;
const tokens: Record<string, string> = {};
let closing: (() => void)[] = [];
const start = async (model: any = null) => {
  if (app) await app.close();
  app = await buildApp({ db, model, env: {} });
  for (const role of ["viewer", "coordinator", "admin"]) tokens[role] = (await app.inject({ method: "POST", url: "/api/login", payload: { email: `${role}@x.co`, password: PASSWORD } })).json().token;
};
const call = async (method: "GET" | "POST", url: string, payload?: object, role = "coordinator") => {
  const r = await app.inject({ method, url, payload, headers: { authorization: `Bearer ${tokens[role]}` } });
  return { status: r.statusCode, body: r.json() };
};
const open = async (payload: object) => (await call("GET", `/api/reviews/${(await call("POST", "/api/reviews", payload)).body.id}`)).body;
const settle = (id: number, decision: string, more: object = {}) => call("POST", `/api/reviews/${id}/decide`, { decision, seconds: 5, ...more });
const invoice = (over: { number?: string; po?: string; total?: string; bank?: string } = {}) =>
  `Larkspur Supply\nInvoice number: ${over.number ?? "A-1"}\nPO: ${over.po ?? "1042"}\nTotal due: $${over.total ?? "400.00"}\nAccount ending ${over.bank ?? "4471"}`;

beforeEach(async () => {
  db = await openDb(process.env.TEST_DATABASE_URL);
  await db.query("truncate users, sessions, ai_calls, settings, audit, vendors, purchase_orders, help_articles, watchlist, reviews, payables restart identity cascade");
  for (const role of ["viewer", "coordinator", "admin"]) await db.query("insert into users (email, name, role, password_hash) values ($1, $2, $2, $3)", [`${role}@x.co`, role, hashPassword(PASSWORD)]);
  await start();
  for (const r of [
    { type: "vendor", name: "Larkspur Supply", bankLast4: "4471" }, { type: "vendor", name: "Other Vendor", bankLast4: "1111" },
    { type: "order", number: "PO-1042", vendorId: 1, amount: 1000, received: true }, { type: "order", number: "2000", vendorId: 2, amount: 50, received: false },
    { type: "article", title: "Reset your password", body: "Choose Forgot password on the sign-in page. The link works for 30 minutes." },
    { type: "article", title: "Track an order", body: "Tracking updates within 24 hours. Use the link in your shipping email." },
    { type: "listed", name: "Viktor Dragunov", aliases: ["Victor Dragunoff"], born: "1968-03-14", country: "Karvenia", source: "Test list" },
  ]) expect((await call("POST", "/api/records", r, "admin")).status).toBe(200);
});
afterEach(async () => { await app.close(); await db.close(); closing.forEach((c) => c()); closing = []; });

describe("invoices", () => {
  it("passes one that matches every record, and uses up the order", async () => {
    const r = await open({ kind: "invoice", text: invoice() });
    expect(r.advice).toBe("pay");
    expect((await settle(r.id, "pay")).status).toBe(200);
    const next = await open({ kind: "invoice", text: invoice({ number: "A-2", total: "700.00" }) });
    expect(next.advice).toBe("hold");
    expect(next.checks.find((c: any) => c.label === "Amount").record).toBe("Only $600.00 left on the order, so this is $100.00 over");
  });
  it("warns about a changed bank account, a missing delivery and someone else's order", async () => {
    const bank = await open({ kind: "invoice", text: invoice({ bank: "9999" }) });
    expect(bank.advice).toBe("hold");
    expect(bank.why).toContain("not the one on file");
    const wrong = await open({ kind: "invoice", text: invoice({ po: "2000", total: "10.00" }) });
    expect(wrong.checks.filter((c: any) => c.result === "problem").map((c: any) => c.label)).toEqual(["Purchase order", "Goods received"]);
  });
  it("spots the same invoice written differently, and the database refuses to approve it twice", async () => {
    const [a, b] = [await open({ kind: "invoice", text: invoice({ number: "A-1" }) }), await open({ kind: "invoice", text: invoice({ number: "a1" }) })];
    expect((await settle(a.id, "pay")).status).toBe(200);
    expect((await open({ kind: "invoice", text: invoice({ number: "A 1" }) })).advice).toBe("hold");
    const again = await settle(b.id, "pay", { note: "Looks fine to me, please pay it." });
    expect(again.status).toBe(409);
    expect((await one<{ n: number }>(db, "select count(*)::int as n from payables"))!.n).toBe(1);
  });
  it("lets only one of two invoices take the last money on an order", async () => {
    const [a, b] = [await open({ kind: "invoice", text: invoice({ number: "B-1", total: "800.00" }) }), await open({ kind: "invoice", text: invoice({ number: "B-2", total: "700.00" }) })];
    const results = await Promise.all([settle(a.id, "pay"), settle(b.id, "pay")]);
    expect(results.map((r) => r.status).sort()).toEqual([200, 409]);
  });
  it("needs a written reason to pay against a warning, and keeps it", async () => {
    const r = await open({ kind: "invoice", text: invoice({ bank: "9999" }) });
    expect((await settle(r.id, "pay")).body.error).toContain("bank account");
    expect((await settle(r.id, "pay", { note: "Called Larkspur on the number we have on file." })).status).toBe(200);
    expect((await call("GET", `/api/reviews/${r.id}`)).body).toMatchObject({ decision: "pay", note: "Called Larkspur on the number we have on file.", decided_by_name: "coordinator" });
  });
  it("never guesses a total from a subtotal", () => expect(readInvoice("Subtotal 100.00\nTotal tax 8.00", []).cents).toBeNull());
});

describe("support", () => {
  it("answers only in the article's own words", async () => {
    const r = await open({ kind: "ticket", text: "How do I reset my password on the sign-in page?" });
    expect(r.advice).toBe("reply");
    expect(r.draft).toContain("Choose Forgot password on the sign-in page.");
    expect((await settle(r.id, "reply", { draft: r.draft })).status).toBe(200);
  });
  it("leaves a gap when nothing fits, and will not approve the gap", async () => {
    const r = await open({ kind: "ticket", text: "Do you have an office in Lisbon?" });
    expect(r.advice).toBe("hand over");
    expect((await settle(r.id, "reply", { draft: r.draft })).status).toBe(400);
  });
  it("keeps sensitive messages away from the model, and refuses a sentence the article does not contain", async () => {
    let calls = 0;
    let quote = "The link works for 30 days.";
    const server = createServer((_q, s) => { calls++; s.writeHead(200, { "content-type": "application/json" }).end(JSON.stringify({ content: [{ type: "text", text: JSON.stringify({ article: 1, quotes: [quote], person: false, reason: "ok" }) }], usage: { input_tokens: 1, output_tokens: 1 } })); });
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    closing.push(() => server.close());
    await start({ apiKey: "k", model: "test-model", baseUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, priceIn: 1, priceOut: 1 });
    expect((await open({ kind: "ticket", text: "I want a refund, reset my password too" })).advice).toBe("hand over");
    expect(calls).toBe(0);
    expect((await open({ kind: "ticket", text: "How long is the reset link valid?" })).source).toBe("rules (rejected_quote)");
    quote = "The link works for 30 minutes.";
    const good = await open({ kind: "ticket", text: "How long is the reset link valid?" });
    expect(good).toMatchObject({ source: "test-model", advice: "reply" });
    expect(good.draft).toContain(quote);
  });
});

describe("screening alerts", () => {
  const listed = { name: "Viktor Dragunov", aliases: ["Victor Dragunoff"], born: "1968-03-14", country: "Karvenia", source: "Test" };
  it("escalates the same name and birth date even when the country differs", () => {
    expect(compare({ name: "Dragunov Victor", born: "1968-03-14", country: "Portugal" }, listed).advice).toBe("escalate");
  });
  it("asks for more when it cannot tell, and says why when it can", () => {
    expect(compare({ name: "Viktor Dragunov" }, listed)).toMatchObject({ advice: "ask for more", why: "Not enough to decide. Ask the customer for their date of birth and country." });
    expect(compare({ name: "Viktor Dragunov", born: "1999" }, listed).why).toContain("31 years apart");
  });
  it("handles accents, order and spacing", () => {
    expect(nameScore("Müller, Jörg", "Jorg Muller")).toBe(1);
    expect(nameScore("Abdul Rahman Qadir", "Abdulrahman Qadir")).toBeGreaterThan(0.92);
  });
  it("refuses a name it cannot compare instead of calling it different", async () => {
    expect((await call("POST", "/api/reviews", { kind: "alert", name: "Виктор Драгунов" })).body.error).toContain("Latin letters");
  });
  it("will not close an alert without a reason, and logs who did", async () => {
    const r = await open({ kind: "alert", name: "Victor Dragunov", born: "1968-03-14", country: "" });
    expect((await settle(r.id, "false match")).body.error).toContain("examiner");
    expect((await settle(r.id, "false match", { note: "Passport shows a different birthplace and parents." })).status).toBe(200);
    expect((await settle(r.id, "escalate")).status).toBe(409);
    expect((await one<{ action: string }>(db, "select action from audit order by id desc limit 1"))!.action).toBe("decided false match");
    expect((await verifyAudit(db)).brokenAt).toBeNull();
  });
});

it("viewers can look but not decide, and only admins change the records", async () => {
  const r = await open({ kind: "invoice", text: invoice() });
  expect((await call("GET", "/api/reviews", undefined, "viewer")).body).toHaveLength(1);
  expect((await call("POST", `/api/reviews/${r.id}/decide`, { decision: "hold", seconds: 1 }, "viewer")).status).toBe(403);
  expect((await call("POST", "/api/records", { type: "vendor", name: "X", bankLast4: "0000" })).status).toBe(403);
  expect((await settle(r.id, "escalate")).status).toBe(400);
});
