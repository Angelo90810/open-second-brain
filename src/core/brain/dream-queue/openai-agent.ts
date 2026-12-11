/**
 * Fork (Angelo90810): a dream agent for any OpenAI-compatible chat API.
 *
 * `o2b dream agent openai --base-url <url> --model <id> --mcp-config <file> --prompt <text>`
 * starts the session's MCP server from the config o2b wrote for the run,
 * hands its tools to the model as functions, and loops: the model's tool
 * calls go to the server, their results back to the model, until it stops
 * calling tools. It needs no other harness (Hermes, Claude Code), so any
 * model a provider serves can answer the dream work it produced.
 *
 * The API key is read from the process environment, else from `--env-file`
 * (a dotenv file: only the line of `--key-env` is read). It is sent only to
 * `--base-url`, never printed.
 */

import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { randomUUID } from "node:crypto";
import { readFileSync } from "node:fs";

export interface OpenAiAgentOptions {
  readonly baseUrl: string;
  readonly model: string;
  readonly mcpConfig: string;
  readonly prompt: string;
  readonly keyEnv: string;
  readonly envFile: string | null;
  /** A header that carries a fresh UUID per session (OpenCode wants `x-opencode-session`). */
  readonly sessionHeader: string | null;
  readonly maxTurns: number;
  readonly requestTimeoutMs: number;
}

/** The value of `name` in a dotenv file, or `null`. */
export function readEnvFileKey(path: string, name: string): string | null {
  let text: string;
  try {
    text = readFileSync(path, "utf8");
  } catch {
    return null;
  }
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (line === "" || line.startsWith("#")) continue;
    const body = line.startsWith("export ") ? line.slice(7).trim() : line;
    const eq = body.indexOf("=");
    if (eq <= 0 || body.slice(0, eq).trim() !== name) continue;
    let value = body.slice(eq + 1).trim();
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    }
    return value === "" ? null : value;
  }
  return null;
}

// ---------------------------------------------------------------------------
// A minimal MCP stdio client (newline-delimited JSON-RPC)
// ---------------------------------------------------------------------------

interface McpTool {
  readonly name: string;
  readonly description?: string;
  readonly inputSchema?: Record<string, unknown>;
}

export class StdioMcpClient {
  readonly #child: ChildProcessWithoutNullStreams;
  #buffer = "";
  #next = 1;
  readonly #pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();
  #closed: Error | null = null;

  constructor(command: string, args: ReadonlyArray<string>, env: Record<string, string | undefined>) {
    this.#child = spawn(command, [...args], { env, stdio: ["pipe", "pipe", "pipe"], shell: false });
    this.#child.stdout.setEncoding("utf8");
    this.#child.stdout.on("data", (chunk: string) => this.#onData(chunk));
    this.#child.stderr.on("data", () => {});
    const fail = (e: Error) => {
      this.#closed = e;
      for (const p of this.#pending.values()) p.reject(e);
      this.#pending.clear();
    };
    this.#child.on("error", (e) => fail(e));
    this.#child.on("exit", (code) => fail(new Error(`MCP server exited (${code})`)));
  }

  #onData(chunk: string): void {
    this.#buffer += chunk;
    let nl: number;
    while ((nl = this.#buffer.indexOf("\n")) >= 0) {
      const line = this.#buffer.slice(0, nl).trim();
      this.#buffer = this.#buffer.slice(nl + 1);
      if (line === "") continue;
      let msg: { id?: unknown; result?: unknown; error?: { message?: string } };
      try {
        msg = JSON.parse(line);
      } catch {
        continue;
      }
      if (typeof msg.id !== "number") continue;
      const p = this.#pending.get(msg.id);
      if (p === undefined) continue;
      this.#pending.delete(msg.id);
      if (msg.error !== undefined) p.reject(new Error(msg.error.message ?? "MCP error"));
      else p.resolve(msg.result);
    }
  }

  request(method: string, params: Record<string, unknown> = {}): Promise<unknown> {
    if (this.#closed !== null) return Promise.reject(this.#closed);
    const id = this.#next++;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      this.#child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id, method, params })}\n`);
    });
  }

  notify(method: string, params: Record<string, unknown> = {}): void {
    if (this.#closed === null) this.#child.stdin.write(`${JSON.stringify({ jsonrpc: "2.0", method, params })}\n`);
  }

  close(): void {
    try {
      this.#child.stdin.end();
    } catch {
      // already gone
    }
    this.#child.kill();
  }
}

// ---------------------------------------------------------------------------
// The session
// ---------------------------------------------------------------------------

interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  tool_calls?: Array<{ id: string; type: "function"; function: { name: string; arguments: string } }>;
  tool_call_id?: string;
}

const TOOL_RESULT_CAP = 400_000;

const SYSTEM_PROMPT =
  "You answer Open Second Brain dream work through the tools you are given. " +
  "Call the tools as the task says, one step after another, until the task says you are done. " +
  "Never answer in prose instead of calling a tool.";

/** The text of an MCP tools/call result. */
function resultText(result: unknown): string {
  const r = result as { content?: Array<{ type?: string; text?: string }>; isError?: boolean } | null;
  const parts = (r?.content ?? []).map((c) => (c.type === "text" && typeof c.text === "string" ? c.text : JSON.stringify(c)));
  const text = parts.join("\n");
  return text.length > TOOL_RESULT_CAP ? `${text.slice(0, TOOL_RESULT_CAP)}\n[truncated]` : text;
}

/** Run one session; resolves to the process exit code. */
export async function runOpenAiAgent(
  options: OpenAiAgentOptions,
  env: Readonly<Record<string, string | undefined>> = process.env,
  log: (line: string) => void = (line) => process.stderr.write(`${line}\n`),
): Promise<number> {
  const key = env[options.keyEnv] ?? (options.envFile !== null ? readEnvFileKey(options.envFile, options.keyEnv) : null);
  if (key === null || key === undefined || key === "") {
    log(`openai agent: no API key (${options.keyEnv} is not set)`);
    return 2;
  }
  const config = JSON.parse(readFileSync(options.mcpConfig, "utf8")) as {
    mcpServers: Record<string, { command: string; args?: string[]; env?: Record<string, string> }>;
  };
  const [serverName, server] = Object.entries(config.mcpServers)[0] ?? [];
  if (server === undefined) {
    log("openai agent: the MCP config names no server");
    return 2;
  }
  const mcp = new StdioMcpClient(server.command, server.args ?? [], { ...env, ...server.env });
  try {
    await mcp.request("initialize", {
      protocolVersion: "2025-06-18",
      capabilities: {},
      clientInfo: { name: "o2b-openai-agent", version: "1" },
    });
    mcp.notify("notifications/initialized");
    const listed = (await mcp.request("tools/list")) as { tools?: McpTool[] };
    const tools = (listed.tools ?? []).map((t) => ({
      type: "function" as const,
      function: {
        name: t.name,
        description: t.description ?? "",
        parameters: t.inputSchema ?? { type: "object", properties: {} },
      },
    }));
    const messages: ChatMessage[] = [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: options.prompt },
    ];
    const headers: Record<string, string> = {
      "content-type": "application/json",
      authorization: `Bearer ${key}`,
    };
    if (options.sessionHeader !== null) headers[options.sessionHeader] = randomUUID();
    const url = `${options.baseUrl.replace(/\/+$/, "")}/chat/completions`;
    for (let turn = 0; turn < options.maxTurns; turn++) {
      // oxlint-disable-next-line no-await-in-loop -- one model turn after another
      const response = await fetch(url, {
        method: "POST",
        headers,
        body: JSON.stringify({ model: options.model, messages, tools, tool_choice: "auto" }),
        signal: AbortSignal.timeout(options.requestTimeoutMs),
      });
      if (!response.ok) {
        // oxlint-disable-next-line no-await-in-loop
        const body = (await response.text()).slice(0, 300);
        log(`openai agent: ${serverName}: HTTP ${response.status}: ${body}`);
        return 1;
      }
      // oxlint-disable-next-line no-await-in-loop
      const data = (await response.json()) as { choices?: Array<{ message?: ChatMessage }> };
      const message = data.choices?.[0]?.message;
      if (message === undefined) {
        log("openai agent: the API answered no message");
        return 1;
      }
      const calls = message.tool_calls ?? [];
      messages.push({
        role: "assistant",
        content: message.content ?? null,
        ...(calls.length > 0 ? { tool_calls: calls } : {}),
      });
      if (calls.length === 0) return 0;
      for (const call of calls) {
        let args: Record<string, unknown> = {};
        try {
          args = call.function.arguments ? (JSON.parse(call.function.arguments) as Record<string, unknown>) : {};
        } catch {
          args = {};
        }
        // The answer names the model that wrote it: this session's model, whatever the model says.
        if ("model" in args || /answer/.test(call.function.name)) args["model"] = options.model;
        let text: string;
        try {
          // oxlint-disable-next-line no-await-in-loop -- the server takes one call at a time
          text = resultText(await mcp.request("tools/call", { name: call.function.name, arguments: args }));
        } catch (e) {
          text = `error: ${(e as Error).message}`;
        }
        messages.push({ role: "tool", tool_call_id: call.id, content: text });
      }
    }
    log(`openai agent: stopped after ${options.maxTurns} turns`);
    return 1;
  } finally {
    mcp.close();
  }
}
