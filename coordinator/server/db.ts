import { readFileSync } from "node:fs";
import { PGlite } from "@electric-sql/pglite";
import { btree_gist } from "@electric-sql/pglite/contrib/btree_gist";
import pg from "pg";

export interface Queryable {
  query<T = Record<string, unknown>>(sql: string, params?: unknown[]): Promise<T[]>;
}
export interface Db extends Queryable {
  tx<T>(fn: (q: Queryable) => Promise<T>): Promise<T>;
  close(): Promise<void>;
}

const SCHEMA = readFileSync(new URL("./schema.sql", import.meta.url), "utf8");

/** A Postgres server when DATABASE_URL is set, otherwise PGlite (Postgres compiled to WASM). Same SQL for both. */
export async function openDb(url = process.env.DATABASE_URL, dataDir?: string): Promise<Db> {
  const db = url ? openServer(url) : await openEmbedded(dataDir);
  await db.init(SCHEMA);
  return db;
}

type Opened = Db & { init(sql: string): Promise<unknown> };

function openServer(connectionString: string): Opened {
  const pool = new pg.Pool({ connectionString, max: 10 });
  const wrap = (client: pg.Pool | pg.PoolClient): Queryable => ({
    query: async <T>(sql: string, params: unknown[] = []) => (await client.query(sql, params)).rows as T[],
  });
  return {
    ...wrap(pool),
    init: (sql) => pool.query(sql),
    async tx(fn) {
      const client = await pool.connect();
      try {
        await client.query("begin");
        const result = await fn(wrap(client));
        await client.query("commit");
        return result;
      } catch (error) {
        await client.query("rollback");
        throw error;
      } finally {
        client.release();
      }
    },
    close: () => pool.end(),
  };
}

async function openEmbedded(dataDir?: string): Promise<Opened> {
  const lite = await PGlite.create({ dataDir, extensions: { btree_gist } });
  return {
    query: async <T>(sql: string, params: unknown[] = []) => (await lite.query<T>(sql, params)).rows,
    init: (sql) => lite.exec(sql),
    tx: (fn) =>
      lite.transaction((t) =>
        fn({ query: async <T>(sql: string, params: unknown[] = []) => (await t.query<T>(sql, params)).rows }),
      ) as ReturnType<typeof fn>,
    close: () => lite.close(),
  };
}

export async function one<T>(q: Queryable, sql: string, params: unknown[] = []): Promise<T | undefined> {
  return (await q.query<T>(sql, params))[0];
}
