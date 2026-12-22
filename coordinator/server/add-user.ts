import { hashPassword } from "./auth.ts";
import { openDb } from "./db.ts";

const [email, name, role] = process.argv.slice(2);
const password = process.env.NEW_PASSWORD ?? "";
if (!email || !name || !["viewer", "coordinator", "admin"].includes(role ?? "") || password.length < 12) {
  console.error('Usage: NEW_PASSWORD="at least 12 characters" npm run user:add -- email "Full Name" viewer|coordinator|admin');
  process.exit(1);
}
const db = await openDb();
await db.query("insert into users (email, name, role, password_hash) values (lower($1),$2,$3,$4) on conflict (email) do update set name = excluded.name, role = excluded.role, password_hash = excluded.password_hash", [email, name, role, hashPassword(password)]);
console.log(`${email} can now sign in as ${role}.`);
await db.close();
