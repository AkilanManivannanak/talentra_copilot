import type { FastifyInstance } from "fastify";
import { z } from "zod";
import { UserError } from "./agent.ts";
import { audit } from "./audit.ts";
import { one } from "./db.ts";
import { checkAlert, checkInvoice, checkTicket, decide, openReview } from "./reviews.ts";
import type { Context } from "./sales-routes.ts";

const Id = z.object({ id: z.coerce.number().int().positive() });
const Text = z.string().trim().min(5, "Add a little more text.").max(20_000);
const Name = z.string().trim().min(1).max(120);
const Born = z.string().regex(/^\d{4}(-\d{2}-\d{2})?$/, "Use a year, or a full date like 1980-04-23.");
const blank = (v: unknown) => (v === "" ? null : v);
const New = z.discriminatedUnion("kind", [
  z.object({ kind: z.literal("invoice"), text: Text }),
  z.object({ kind: z.literal("ticket"), text: Text }),
  z.object({ kind: z.literal("alert"), name: Name, born: z.preprocess(blank, Born.nullable().default(null)), country: z.preprocess(blank, Name.nullable().default(null)) }),
]);
const Record_ = z.discriminatedUnion("type", [
  z.object({ type: z.literal("vendor"), name: Name, bankLast4: z.string().regex(/^\d{4}$/, "Only the last 4 digits of the account.") }),
  z.object({ type: z.literal("order"), number: z.string().trim().regex(/^(PO[- ]?)?\d[\w-]*$/i, "An order number looks like PO-1042."), vendorId: z.number().int().positive(), amount: z.number().positive().max(100_000_000), received: z.boolean().default(false) }),
  z.object({ type: z.literal("article"), title: Name, body: z.string().trim().min(10).max(10_000) }),
  z.object({ type: z.literal("listed"), name: Name, aliases: z.array(Name).max(50).default([]), born: z.preprocess(blank, Born.nullable().default(null)), country: z.preprocess(blank, Name.nullable().default(null)), source: Name }),
]);

export function reviewRoutes(app: FastifyInstance, { db, model, now, read, work, admin }: Context) {
  app.get("/api/reviews", read, async () => db.query("select id, kind, title, advice, status, decision from reviews order by status = 'decided', case when status = 'pending' then id end, id desc limit 200"));
  app.get("/api/reviews/:id", read, async (request) => {
    const row = await one(db, "select r.*, u.name as decided_by_name from reviews r left join users u on u.id = r.decided_by where r.id = $1", [Id.parse(request.params).id]);
    if (!row) throw new UserError("Not found.", 404);
    return row;
  });
  app.post("/api/reviews", work, async (request) => {
    const input = New.parse(request.body);
    const finding = input.kind === "invoice" ? await checkInvoice(db, input.text) : input.kind === "ticket" ? await checkTicket(db, model, input.text) : await checkAlert(db, input);
    const text = input.kind === "alert" ? `Name: ${input.name}\nBorn: ${input.born ?? "not given"}\nCountry: ${input.country ?? "not given"}` : input.text;
    return { id: await openReview(db, input.kind, text, finding, request.user.email) };
  });
  app.post("/api/reviews/:id/decide", work, async (request) => {
    const body = z.object({ decision: z.string(), note: z.string().max(2000).default(""), draft: z.string().max(10_000).default(""), seconds: z.number().min(0).max(86_400) }).parse(request.body);
    await decide(db, request.user, Id.parse(request.params).id, body, now());
    return { ok: true };
  });

  // --- the records reviews are checked against ---
  app.get("/api/records", read, async () => ({
    vendors: await db.query("select id, name, bank_last4 from vendors order by name"),
    orders: await db.query("select p.number, v.name as vendor, p.cents::float8 as cents, p.received from purchase_orders p join vendors v on v.id = p.vendor_id order by p.number"),
    articles: await db.query("select id, title from help_articles order by title"),
    listed: await db.query("select id, name, source from watchlist order by name"),
  }));
  app.post("/api/records", admin, async (request) => {
    const r = Record_.parse(request.body);
    try {
      if (r.type === "vendor") await db.query("insert into vendors (name, bank_last4) values ($1,$2)", [r.name, r.bankLast4]);
      if (r.type === "order") await db.query("insert into purchase_orders (number, vendor_id, cents, received) values ($1,$2,$3,$4)", [r.number.toUpperCase().replace(/^(PO[- ]?)?/, "PO-"), r.vendorId, Math.round(r.amount * 100), r.received]);
      if (r.type === "article") await db.query("insert into help_articles (title, body) values ($1,$2)", [r.title, r.body]);
      if (r.type === "listed") await db.query("insert into watchlist (name, aliases, born, country, source) values ($1,$2,$3,$4,$5)", [r.name, JSON.stringify(r.aliases), r.born, r.country, r.source]);
    } catch (error) {
      const { code } = error as { code?: string };
      if (code === "23505") throw new UserError("This is already on file.", 409);
      if (code === "23503") throw new UserError("That vendor does not exist.", 404);
      throw error;
    }
    await db.tx((q) => audit(q, request.user.email, `added ${r.type}`, "records"));
    return { ok: true };
  });
  app.post("/api/records/received", work, async (request) => {
    const { number } = z.object({ number: z.string() }).parse(request.body);
    const row = await one(db, "update purchase_orders set received = true where number = $1 returning number", [number]);
    if (!row) throw new UserError("Order not found.", 404);
    await db.tx((q) => audit(q, request.user.email, "marked received", `order:${number}`));
    return { ok: true };
  });
}
