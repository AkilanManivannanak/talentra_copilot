import { createHash, randomBytes, scryptSync, timingSafeEqual } from "node:crypto";
import { type Queryable, one } from "./db.ts";

export type Role = "viewer" | "coordinator" | "admin";
export interface User {
  id: number;
  email: string;
  name: string;
  role: Role;
}
const RANK: Record<Role, number> = { viewer: 0, coordinator: 1, admin: 2 };
export const allows = (user: User, needed: Role) => RANK[user.role] >= RANK[needed];

const sha = (value: string) => createHash("sha256").update(value).digest("hex");

export function hashPassword(password: string): string {
  const salt = randomBytes(16);
  return `${salt.toString("hex")}:${scryptSync(password, salt, 32).toString("hex")}`;
}

function passwordMatches(password: string, stored: string | null): boolean {
  // Do the same work for unknown accounts, so response time does not reveal which emails exist.
  const [salt = "00", hash = "00".repeat(32)] = (stored ?? "").split(":");
  const candidate = scryptSync(password, Buffer.from(salt || "00", "hex"), 32);
  return timingSafeEqual(candidate, Buffer.from(hash.padEnd(64, "0"), "hex")) && stored !== null;
}

export async function startSession(q: Queryable, userId: number): Promise<string> {
  const token = randomBytes(32).toString("base64url");
  await q.query("insert into sessions values ($1, $2, now() + interval '12 hours')", [sha(token), userId]);
  return token;
}

export async function login(q: Queryable, email: string, password: string): Promise<string | null> {
  const user = await one<{ id: number; password_hash: string | null }>(
    q,
    "select id, password_hash from users where email = lower($1)",
    [email],
  );
  return passwordMatches(password, user?.password_hash ?? null) && user ? startSession(q, user.id) : null;
}

export function userFor(q: Queryable, token: string): Promise<User | undefined> {
  return one<User>(
    q,
    `select u.id, u.email, u.name, u.role from sessions s join users u on u.id = s.user_id
     where s.token_hash = $1 and s.expires_at > now()`,
    [sha(token)],
  );
}

export const endSession = (q: Queryable, token: string) =>
  q.query("delete from sessions where token_hash = $1", [sha(token)]);
