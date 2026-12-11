/**
 * Fork (Angelo90810): dream work routed by the model that produced it.
 */
import { describe, expect, test } from "bun:test";
import { join } from "node:path";
import { writeFileSync } from "node:fs";

import {
  claudeTranscriptPairs,
  harnessOfAgent,
  itemOrigin,
  modelsNear,
  parseDreamAgentRoutes,
  recordTime,
  routeIndexFor,
  timelineOf,
  type OriginSources,
} from "../../../../src/core/brain/dream-queue/model-routes.ts";
import { missingAnswerFields, modelTools, noteAnswerShapes, readEnvFileKey } from "../../../../src/core/brain/dream-queue/openai-agent.ts";
import { readDreamRunFile, removeDreamRunFile, writeDreamRunFile } from "../../../../src/core/brain/dream-queue/run-file.ts";
import { runAdmits } from "../../../../src/core/brain/dream-queue/serve.ts";
import type { DreamWorkItem } from "../../../../src/core/brain/dream-queue/fold.ts";
import { tempDirs } from "../../../helpers/temp-dir.ts";

const mkTemp = tempDirs();

const CLAUDE = ["claude", "-p", "{prompt}", "--model", "{model}"];
const OPENAI = ["o2b", "dream", "agent", "openai", "--model", "{model}", "--prompt", "{prompt}"];

function item(over: { operation?: string; subject?: string; evidence?: string[]; id?: string }): DreamWorkItem {
  return {
    id: over.id ?? "w1",
    partition: "shared",
    body: {
      operation: over.operation ?? "human-readable",
      subject: over.subject ?? "s",
      evidence: over.evidence ?? [],
    },
  } as unknown as DreamWorkItem;
}

describe("dream_agent_routes", () => {
  test("parses match, harness and command; bad entries are reported and skipped", () => {
    const errors: string[] = [];
    const routes = parseDreamAgentRoutes(
      JSON.stringify([
        { match: "claude-*", command: CLAUDE },
        { match: "*", harness: "hermes", command: OPENAI },
        { match: "", command: OPENAI },
        { match: "x", harness: "codex", command: OPENAI },
        { match: "y" },
      ]),
      errors,
    );
    expect(routes.map((r) => [r.match, r.harness, r.command.program])).toEqual([
      ["claude-*", null, "claude"],
      ["*", "hermes", "o2b"],
    ]);
    expect(errors.length).toBe(3);
  });

  test("empty or absent is no routes; not JSON is an error", () => {
    expect(parseDreamAgentRoutes(null)).toEqual([]);
    expect(parseDreamAgentRoutes("  ")).toEqual([]);
    const errors: string[] = [];
    expect(parseDreamAgentRoutes("{nope", errors)).toEqual([]);
    expect(errors).toEqual(["dream_agent_routes is not valid JSON"]);
  });

  test("the first matching route answers; unknown origin answers none", () => {
    const routes = parseDreamAgentRoutes(
      JSON.stringify([
        { match: "claude-*", command: CLAUDE },
        { match: "gpt-*", command: OPENAI },
        { match: "*", harness: "hermes", command: OPENAI },
      ]),
    );
    expect(routeIndexFor(routes, { harness: "hermes", model: "claude-opus-5-5" })).toBe(0);
    expect(routeIndexFor(routes, { harness: "hermes", model: "deepseek-v4.1-flash" })).toBe(2);
    expect(routeIndexFor(routes, { harness: "claude", model: "deepseek-v4.1-flash" })).toBe(-1);
    expect(routeIndexFor(routes, { harness: null, model: "qwen/qwen4-max:free" })).toBe(-1);
    expect(routeIndexFor(routes, null)).toBe(-1);
  });
});

describe("item origin", () => {
  const sources = (over: Partial<OriginSources> = {}): OriginSources => ({
    stamps: new Map([
      ["r-ds", { agent: "hermes-windows", at: 1000 }],
      ["r-ds2", { agent: "hermes-windows", at: 1100 }],
      ["r-glm", { agent: "hermes-windows", at: 5000 }],
      ["r-cl", { agent: "claude-windows", at: 9000 }],
      ["r-none", { agent: "hermes-windows", at: 99999 }],
    ]),
    hermes: timelineOf([
      [990, "deepseek-v4.1-flash"],
      [1095, "deepseek-v4.1-flash"],
      [4950, "glm-5.3-flash"],
    ]),
    hermesSessions: new Map([["sess-1", "glm-5.3-flash"]]),
    claude: timelineOf([[8990, "claude-opus-5-5"]]),
    ...over,
  });

  test("evidence of one model gives that model and its harness", () => {
    expect(itemOrigin(item({ evidence: ["r-ds", "r-ds2"] }), sources())).toEqual({
      harness: "hermes",
      model: "deepseek-v4.1-flash",
    });
    expect(itemOrigin(item({ evidence: ["r-cl"] }), sources())).toEqual({
      harness: "claude",
      model: "claude-opus-5-5",
    });
  });

  test("mixed or unknown evidence gives no origin (the default command)", () => {
    expect(itemOrigin(item({ evidence: ["r-ds", "r-glm"] }), sources())).toBeNull();
    expect(itemOrigin(item({ evidence: ["r-none"] }), sources())).toBeNull();
    expect(itemOrigin(item({ evidence: ["missing"] }), sources())).toBeNull();
  });

  test("a board item reads its Claude transcript, or its Hermes session", () => {
    const dir = mkTemp("o2b-routes-");
    const path = join(dir, "abc.jsonl");
    writeFileSync(
      path,
      [
        JSON.stringify({ type: "user", timestamp: "2026-12-11T10:00:00Z" }),
        JSON.stringify({ type: "assistant", timestamp: "2026-12-11T10:00:01Z", message: { model: "claude-sonnet-5-5" } }),
        JSON.stringify({ type: "assistant", timestamp: "2026-12-11T10:00:02Z", message: { model: "<synthetic>" } }),
      ].join("\n"),
    );
    expect(itemOrigin(item({ operation: "board-candidates", subject: path }), sources())).toEqual({
      harness: "claude",
      model: "claude-sonnet-5-5",
    });
    expect(itemOrigin(item({ operation: "board-candidates", subject: "sess-1" }), sources())).toEqual({
      harness: "hermes",
      model: "glm-5.3-flash",
    });
  });

  test("transcript pairs skip synthetic and modelless lines", () => {
    const pairs = claudeTranscriptPairs(
      [
        JSON.stringify({ type: "assistant", timestamp: "2026-12-11T10:00:01Z", message: { model: "m1" } }),
        JSON.stringify({ type: "assistant", timestamp: "2026-12-11T10:00:02Z", message: { model: "<synthetic>" } }),
        "not json \"assistant\" \"model\"",
      ].join("\n"),
    );
    expect(pairs.map((p) => p[1])).toEqual(["m1"]);
  });

  test("the window looks back further than ahead", () => {
    const t = timelineOf([
      [125, "a"],
      [100, "old"],
      [295, "b"],
      [311, "c"],
    ]);
    expect([...modelsNear(t, 300)].sort()).toEqual(["a", "b"]);
  });

  test("a record's time is its body's own time before its HLC", () => {
    expect(recordTime({ hlc: "1797000000000.0", body: { timestamp: "2026-11-02T00:26:24Z" } })).toBe(
      Date.parse("2026-11-02T00:26:24Z") / 1000,
    );
    expect(recordTime({ hlc: "1797000000000.0", body: { frontmatter: { created_at: "2026-11-03T00:00:00Z" } } })).toBe(
      Date.parse("2026-11-03T00:00:00Z") / 1000,
    );
    expect(recordTime({ hlc: "1797000000000.0", body: {} })).toBe(1797000000);
    expect(recordTime({ body: {} })).toBeNull();
  });

  test("agent names map to harnesses", () => {
    expect(harnessOfAgent("hermes-windows")).toBe("hermes");
    expect(harnessOfAgent("hermes-windows-sub-1")).toBe("hermes");
    expect(harnessOfAgent("claude-windows")).toBe("claude");
    expect(harnessOfAgent("codex")).toBeNull();
  });
});

describe("a routed run takes only its items", () => {
  const record = { operations: ["human-readable"], private_allowed: false };
  test("items_allowed narrows what the run admits", () => {
    const admits = runAdmits({ ...record, items_allowed: ["w1"] }, "dev");
    expect(admits(item({ id: "w1" }))).toBe(true);
    expect(admits(item({ id: "w2" }))).toBe(false);
  });
  test("without it every admitted item stays admitted (upstream behaviour)", () => {
    const admits = runAdmits(record, "dev");
    expect(admits(item({ id: "w2" }))).toBe(true);
  });
});

describe("openai agent key", () => {
  test("reads only the named key from a dotenv file", () => {
    const dir = mkTemp("o2b-routes-");
    const path = join(dir, ".env");
    writeFileSync(path, "# c\nOTHER=1\nexport MY_KEY=\"abc\"\nEMPTY=\n");
    expect(readEnvFileKey(path, "MY_KEY")).toBe("abc");
    expect(readEnvFileKey(path, "EMPTY")).toBeNull();
    expect(readEnvFileKey(path, "NOPE")).toBeNull();
    expect(readEnvFileKey(join(dir, "missing"), "MY_KEY")).toBeNull();
  });
});

describe("openai agent answer guard", () => {
  test("an answer without the field its item's shape names is not sent", () => {
    const shapes = new Map<string, string>();
    noteAnswerShapes(
      JSON.stringify({ item: { id: "a", answer_shape: { type: "choice", answer_with: "value" } } }),
      shapes,
    );
    noteAnswerShapes(JSON.stringify({ items: [{ id: "b", answer_shape: { answer_with: "text" } }] }), shapes);
    expect(missingAnswerFields({ id: "a", generation: 1, model: "m" }, shapes)).toContain('item a needs "value"');
    expect(missingAnswerFields({ id: "a", value: "blue" }, shapes)).toBeNull();
    expect(missingAnswerFields({ answers: [{ id: "b", text: "" }], model: "m" }, shapes)).toContain('"text"');
    expect(missingAnswerFields({ answers: [{ id: "b", text: "ok" }] }, shapes)).toBeNull();
    expect(missingAnswerFields({ id: "unknown" }, shapes)).toBeNull();
  });
});

describe("openai agent tools", () => {
  test("the single answer tool is offered as two tools that each require their field", () => {
    const tools = modelTools([
      { name: "dream_work_take", inputSchema: { type: "object", properties: {} } },
      {
        name: "dream_work_answer",
        inputSchema: {
          type: "object",
          properties: { id: { type: "string" }, generation: { type: "number" }, value: {}, text: { type: "string" }, model: { type: "string" } },
          required: ["id", "generation", "model"],
        },
      },
    ]);
    expect(tools.map((t) => t.function.name)).toEqual(["dream_work_take", "dream_work_answer_choice", "dream_work_answer_text"]);
    const choice = tools[1]!.function.parameters as { properties: Record<string, { type?: string }>; required: string[] };
    expect(choice.required).toContain("value");
    expect(choice.properties["value"]!.type).toBe("string");
    expect("text" in choice.properties).toBe(false);
    const text = tools[2]!.function.parameters as { properties: Record<string, unknown>; required: string[] };
    expect(text.required).toContain("text");
    expect("value" in text.properties).toBe(false);
  });
});

describe("dream run file", () => {
  test("written, read back, and removed only by its own run", () => {
    const dir = mkTemp("o2b-runfile-");
    const path = join(dir, "current-run.json");
    expect(readDreamRunFile(path)).toBeNull();
    writeDreamRunFile({ run: "r1", token: "t", store_root: "/s", device: "d", vault: null, config: null }, path);
    expect(readDreamRunFile(path)).toEqual({ run: "r1", token: "t", store_root: "/s", device: "d", vault: null, config: null });
    removeDreamRunFile("r2", path);
    expect(readDreamRunFile(path)?.run).toBe("r1");
    removeDreamRunFile("r1", path);
    expect(readDreamRunFile(path)).toBeNull();
  });
  test("a file missing a field is no run", () => {
    const dir = mkTemp("o2b-runfile-");
    const path = join(dir, "x.json");
    writeFileSync(path, JSON.stringify({ run: "r", token: "t" }));
    expect(readDreamRunFile(path)).toBeNull();
  });
});
