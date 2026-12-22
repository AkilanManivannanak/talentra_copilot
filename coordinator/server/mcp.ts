import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { suggestTimes } from "./agent.ts";
import { type Db, openDb } from "./db.ts";

/** Lets another assistant look at the queue and suggest times. There is no approve tool, on purpose. */
export function buildMcp(db: Db): McpServer {
  const server = new McpServer({ name: "talentra-coordinator", version: "1.0.0" });
  const text = (value: unknown) => ({ content: [{ type: "text" as const, text: JSON.stringify(value, null, 2) }] });

  server.registerTool("list_waiting", { description: "List what is waiting for a person to approve.", inputSchema: {}, annotations: { readOnlyHint: true } }, async () =>
    text(await db.query("select p.id, c.name, c.role_title, p.intent, p.reason, p.needs_care from proposals p join candidates c on c.id = p.candidate_id where p.status = 'pending' order by p.id")));
  server.registerTool("list_interviews", { description: "List booked interviews.", inputSchema: {}, annotations: { readOnlyHint: true } }, async () =>
    text(await db.query("select i.id, c.name, v.name as interviewer, i.starts_at, i.ends_at from interviews i join candidates c on c.id = i.candidate_id join interviewers v on v.id = i.interviewer_id where i.status = 'booked' order by i.starts_at")));
  server.registerTool("suggest_times", { description: "Prepare interview times for a candidate. A person still has to approve before anything is sent.", inputSchema: { candidate_id: z.number().int().positive() } }, async ({ candidate_id }) => {
    try {
      return text({ proposal: await suggestTimes(db, candidate_id, "mcp"), status: "waiting for a person to approve" });
    } catch (error) {
      return { ...text({ error: (error as Error).message }), isError: true };
    }
  });
  return server;
}

if (process.argv[1]?.endsWith("mcp.ts")) {
  if (!process.env.DATABASE_URL) {
    console.error("Set DATABASE_URL to the coordinator's database.");
    process.exit(1);
  }
  await buildMcp(await openDb()).connect(new StdioServerTransport());
}
