import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { suggestTimes } from "./agent.ts";
import { type Agent, SCOPES, type Scope } from "./agents.ts";
import { audit } from "./audit.ts";
import { type Db, openDb } from "./db.ts";
import { prepareFollowUp } from "./followup.ts";
import { refreshDeal } from "./hubspot.ts";
import { type ModelConfig, modelFromEnv } from "./llm.ts";
import { span } from "./trace.ts";

interface Options { model?: ModelConfig | null; env?: Record<string, string | undefined>; now?: () => Date }
interface Tool { scope: Scope; description: string; input: z.ZodRawShape; run(db: Db, args: any, actor: string, o: Options): Promise<unknown> }

/** Everything another agent can ask for. There is no approve tool, on purpose. */
export const TOOLS: Record<string, Tool> = {
  list_waiting: {
    scope: "interviews:read", description: "List candidate replies waiting for a person to approve.", input: {},
    run: (db) => db.query("select p.id, c.name, c.role_title, p.intent, p.reason, p.needs_care from proposals p join candidates c on c.id = p.candidate_id where p.status = 'pending' order by p.id"),
  },
  list_interviews: {
    scope: "interviews:read", description: "List booked interviews.", input: {},
    run: (db) => db.query("select i.id, c.name, v.name as interviewer, i.starts_at, i.ends_at from interviews i join candidates c on c.id = i.candidate_id join interviewers v on v.id = i.interviewer_id where i.status = 'booked' order by i.starts_at"),
  },
  suggest_times: {
    scope: "interviews:propose", description: "Prepare interview times for a candidate. A person still has to approve before anything is sent.", input: { candidate_id: z.number().int().positive() },
    run: async (db, { candidate_id }, actor, o) => ({ proposal: await suggestTimes(db, candidate_id, actor, o.now?.()), status: "waiting for a person to approve" }),
  },
  list_deals: {
    scope: "deals:read", description: "List open sales deals with their stage and next step.", input: {},
    run: (db) => db.query("select d.id, d.name, d.company, d.stage, d.amount, d.next_step, exists(select 1 from follow_ups f where f.deal_id = d.id and f.status = 'pending') as follow_up_waiting from deals d where d.open order by d.id limit 200"),
  },
  prepare_follow_up: {
    scope: "followups:propose", description: "Turn notes from a customer call into a CRM update and a follow-up email. A person still has to approve before anything is written or sent.",
    input: { deal_id: z.number().int().positive(), call_date: z.iso.date(), notes: z.string().trim().min(10).max(20_000) },
    run: async (db, a, actor, o) => {
      await refreshDeal(db, o.env ?? {}, a.deal_id);
      return { follow_up: await prepareFollowUp(db, o.model ?? null, actor, { dealId: a.deal_id, callDate: a.call_date, notes: a.notes }), status: "waiting for a person to approve" };
    },
  },
};

/** Every call is written to the same tamper-evident log as people's actions, with ids but no message text. */
export const logCall = (db: Db, agent: Agent | null, tool: string, result: "ok" | "error" | "not allowed", ms = 0) =>
  db.tx((q) => audit(q, agent ? `agent:${agent.name}` : "mcp", `called ${tool}`, agent ? `agent:${agent.id}` : "mcp", { result, ms }));

/** Without an agent this is the local stdio server, run by someone who already holds the database password. */
export function buildMcp(db: Db, agent: Agent | null = null, options: Options = {}): McpServer {
  const server = new McpServer({ name: "talentra-coordinator", version: "1.1.0" });
  const actor = agent ? `agent:${agent.name}` : "mcp";
  const text = (value: unknown) => ({ content: [{ type: "text" as const, text: JSON.stringify(value, null, 2) }] });
  for (const [name, tool] of Object.entries(TOOLS)) {
    if (agent && !agent.scopes.includes(tool.scope)) continue;
    const annotations = { readOnlyHint: tool.scope.endsWith(":read"), destructiveHint: false };
    server.registerTool(name, { description: tool.description, inputSchema: tool.input, annotations }, (args: unknown) =>
      span(`execute_tool ${name}`, { "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name, "app.agent_id": agent?.id ?? 0 }, async (s) => {
        const started = Date.now();
        try {
          const value = await tool.run(db, args, actor, options);
          await logCall(db, agent, name, "ok", Date.now() - started);
          return text(value);
        } catch (error) {
          s.setAttribute("app.outcome", "error");
          await logCall(db, agent, name, "error", Date.now() - started);
          const known = error instanceof Error && error.constructor.name === "UserError";
          if (!known) console.error(error);
          return { ...text({ error: known ? (error as Error).message : "Something went wrong on our side." }), isError: true };
        }
      }));
  }
  return server;
}

export const scopeList = Object.keys(SCOPES);

if (process.argv[1]?.endsWith("mcp.ts")) {
  if (!process.env.DATABASE_URL) {
    console.error("Set DATABASE_URL to the coordinator's database.");
    process.exit(1);
  }
  await buildMcp(await openDb(), null, { model: modelFromEnv(), env: process.env }).connect(new StdioServerTransport());
}
