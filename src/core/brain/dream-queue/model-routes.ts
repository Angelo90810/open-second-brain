/**
 * Dream work routed by the model that produced it (fork Angelo90810).
 *
 * The dream agent of upstream is one command for the whole queue. Here a
 * machine may set `dream_agent_routes`: an ordered JSON array of
 * `{ "match": "<model glob>", "harness"?: "claude" | "hermes", "command": <preset | array> }`.
 * Each ready item gets the model of the session that produced it (its
 * "origin"); the first route whose glob matches that model answers it, with
 * `{model}` in the command's arguments filled with the model. An item whose
 * origin is unknown or mixed (evidence from sessions of different models)
 * goes to the default command (`dream_agent_command`), and so does any
 * route's work when the route's session fails.
 *
 * The origin is read, never written:
 *
 *  1. `board-candidates`: the subject is a session transcript. A Claude
 *     Code transcript (`~/.claude/projects/.../<id>.jsonl`) names the model
 *     of each assistant message; a Hermes session id names its model in
 *     Hermes' `state.db`.
 *  2. Every other operation: each evidence record carries its agent and the
 *     time it was written (the body's own timestamp for records imported by
 *     the store migration, else the HLC). A record of a Hermes agent is
 *     matched to the Hermes messages written around that time, one of a
 *     Claude agent to the Claude Code assistant messages around it. The
 *     item's origin is the one model all of them agree on.
 */

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";

import type { DreamWorkItem } from "./fold.ts";
import { parseDreamAgentCommand, type DreamAgentCommand } from "./agent-config.ts";

export const DREAM_AGENT_ROUTES_KEY = "dream_agent_routes";

/** Seconds before / after a record's time within which a message counts as its turn. */
export const ORIGIN_WINDOW_BEFORE_S = 180;
export const ORIGIN_WINDOW_AFTER_S = 10;

export type OriginHarness = "claude" | "hermes";

export interface DreamAgentRoute {
  /** Glob over the model id (`*` any run of characters, `?` one). */
  readonly match: string;
  readonly harness: OriginHarness | null;
  readonly command: DreamAgentCommand;
}

export interface ItemOrigin {
  readonly harness: OriginHarness | null;
  readonly model: string;
}

/** Parse `dream_agent_routes`; entries that do not parse are reported in `errors` and skipped. */
export function parseDreamAgentRoutes(raw: string | null, errors: string[] = []): DreamAgentRoute[] {
  if (raw === null || raw.trim() === "") return [];
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    errors.push(`${DREAM_AGENT_ROUTES_KEY} is not valid JSON`);
    return [];
  }
  if (!Array.isArray(parsed)) {
    errors.push(`${DREAM_AGENT_ROUTES_KEY} must be a JSON array of routes`);
    return [];
  }
  const routes: DreamAgentRoute[] = [];
  parsed.forEach((entry, i) => {
    const key = `${DREAM_AGENT_ROUTES_KEY}[${i}]`;
    if (typeof entry !== "object" || entry === null || Array.isArray(entry)) {
      errors.push(`${key} must be an object with match and command`);
      return;
    }
    const e = entry as Record<string, unknown>;
    const match = e["match"];
    if (typeof match !== "string" || match.trim() === "") {
      errors.push(`${key}.match must be a model glob`);
      return;
    }
    const harness = e["harness"];
    if (harness !== undefined && harness !== "claude" && harness !== "hermes") {
      errors.push(`${key}.harness must be claude or hermes`);
      return;
    }
    const rawCommand = e["command"];
    const command =
      typeof rawCommand === "string"
        ? parseDreamAgentCommand(rawCommand, `${key}.command`, errors)
        : parseDreamAgentCommand(JSON.stringify(rawCommand ?? null), `${key}.command`, errors);
    if (command === null) return;
    routes.push({ match: match.trim(), harness: (harness as OriginHarness | undefined) ?? null, command });
  });
  return routes;
}

function globToRegExp(glob: string): RegExp {
  const body = glob
    .split("")
    .map((ch) => (ch === "*" ? ".*" : ch === "?" ? "." : ch.replace(/[.+^${}()|[\]\\/]/g, "\\$&")))
    .join("");
  return new RegExp(`^${body}$`, "i");
}

/** The index of the first route that answers `origin`, or -1. */
export function routeIndexFor(routes: ReadonlyArray<DreamAgentRoute>, origin: ItemOrigin | null): number {
  if (origin === null) return -1;
  return routes.findIndex(
    (r) =>
      (r.harness === null || r.harness === origin.harness) && globToRegExp(r.match).test(origin.model),
  );
}

// ---------------------------------------------------------------------------
// Message timelines
// ---------------------------------------------------------------------------

/** Sorted (seconds, model) pairs of one harness. */
export interface Timeline {
  readonly at: Float64Array;
  readonly model: ReadonlyArray<string>;
}

export function timelineOf(pairs: Array<[number, string]>): Timeline {
  pairs.sort((a, b) => a[0] - b[0]);
  return { at: Float64Array.from(pairs.map((p) => p[0])), model: pairs.map((p) => p[1]) };
}

function lowerBound(a: Float64Array, x: number): number {
  let lo = 0;
  let hi = a.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (a[mid]! < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** The models of the messages around `seconds`. */
export function modelsNear(t: Timeline, seconds: number): Set<string> {
  const out = new Set<string>();
  const end = seconds + ORIGIN_WINDOW_AFTER_S;
  for (let i = lowerBound(t.at, seconds - ORIGIN_WINDOW_BEFORE_S); i < t.at.length && t.at[i]! <= end; i++) {
    const m = t.model[i];
    if (m) out.add(m);
  }
  return out;
}

/** The Hermes home: `HERMES_HOME`, else the platform default. */
export function hermesHome(env: Readonly<Record<string, string | undefined>>): string {
  if (env["HERMES_HOME"]) return env["HERMES_HOME"];
  if (process.platform === "win32" && env["LOCALAPPDATA"]) return join(env["LOCALAPPDATA"], "hermes");
  return join(homedir(), ".hermes");
}

/** Hermes messages as a timeline, and each session's model; empty when Hermes or SQLite is absent. */
export async function loadHermesSessions(
  stateDb: string,
): Promise<{ timeline: Timeline; sessions: Map<string, string> }> {
  const empty = { timeline: timelineOf([]), sessions: new Map<string, string>() };
  if (!existsSync(stateDb)) return empty;
  let Database: new (path: string, opts?: { readonly?: boolean }) => {
    query(sql: string): { all(): unknown[] };
    close(): void;
  };
  try {
    ({ Database } = (await import("bun:sqlite")) as never);
  } catch {
    return empty;
  }
  const db = new Database(stateDb, { readonly: true });
  try {
    const sessions = new Map<string, string>();
    for (const row of db.query("select id, model from sessions where model is not null").all() as Array<{
      id: string;
      model: string;
    }>) {
      sessions.set(row.id, row.model);
    }
    const pairs: Array<[number, string]> = [];
    for (const row of db
      .query("select session_id, timestamp from messages where timestamp is not null")
      .all() as Array<{ session_id: string; timestamp: number }>) {
      const m = sessions.get(row.session_id);
      if (m) pairs.push([Number(row.timestamp), m]);
    }
    return { timeline: timelineOf(pairs), sessions };
  } finally {
    db.close();
  }
}

/** The (seconds, model) pairs of a Claude Code transcript's assistant messages. */
export function claudeTranscriptPairs(text: string): Array<[number, string]> {
  const out: Array<[number, string]> = [];
  for (const line of text.split("\n")) {
    if (!line.includes('"assistant"') || !line.includes('"model"')) continue;
    let j: { timestamp?: unknown; message?: { model?: unknown } };
    try {
      j = JSON.parse(line);
    } catch {
      continue;
    }
    const model = j.message?.model;
    const ts = typeof j.timestamp === "string" ? Date.parse(j.timestamp) : NaN;
    if (typeof model === "string" && model !== "" && !model.startsWith("<") && Number.isFinite(ts)) {
      out.push([ts / 1000, model]);
    }
  }
  return out;
}

interface TranscriptCacheEntry {
  readonly mtimeMs: number;
  readonly size: number;
  readonly pairs: Array<[number, string]>;
}

/** Every Claude Code transcript under `projectsDir`, read once per change (cache in `cacheFile`). */
export function loadClaudeTranscripts(projectsDir: string, cacheFile: string | null): Timeline {
  let cache: Record<string, TranscriptCacheEntry> = {};
  if (cacheFile !== null) {
    try {
      cache = JSON.parse(readFileSync(cacheFile, "utf8")) as Record<string, TranscriptCacheEntry>;
    } catch {
      cache = {};
    }
  }
  const next: Record<string, TranscriptCacheEntry> = {};
  const all: Array<[number, string]> = [];
  let dirs: string[] = [];
  try {
    dirs = readdirSync(projectsDir);
  } catch {
    return timelineOf([]);
  }
  for (const d of dirs) {
    let files: string[] = [];
    try {
      files = readdirSync(join(projectsDir, d)).filter((f) => f.endsWith(".jsonl"));
    } catch {
      continue;
    }
    for (const f of files) {
      const path = join(projectsDir, d, f);
      let st: { mtimeMs: number; size: number };
      try {
        st = statSync(path);
      } catch {
        continue;
      }
      const hit = cache[path];
      const entry =
        hit !== undefined && hit.mtimeMs === st.mtimeMs && hit.size === st.size
          ? hit
          : { mtimeMs: st.mtimeMs, size: st.size, pairs: safeTranscriptPairs(path) };
      next[path] = entry;
      for (const p of entry.pairs) all.push(p);
    }
  }
  if (cacheFile !== null) {
    try {
      mkdirSync(dirname(cacheFile), { recursive: true });
      writeFileSync(cacheFile, JSON.stringify(next));
    } catch {
      // A cache that cannot be written is read again next time.
    }
  }
  return timelineOf(all);
}

function safeTranscriptPairs(path: string): Array<[number, string]> {
  try {
    return claudeTranscriptPairs(readFileSync(path, "utf8"));
  } catch {
    return [];
  }
}

// ---------------------------------------------------------------------------
// Store records: agent and time of each evidence id
// ---------------------------------------------------------------------------

export interface RecordStamp {
  readonly agent: string;
  /** Seconds. */
  readonly at: number;
}

const BODY_TIME_KEYS = ["timestamp", "created_at", "ts", "at", "created"] as const;

/** When a record was written: its body's own time (migrated records keep it there), else its HLC. */
export function recordTime(envelope: { hlc?: unknown; body?: unknown }): number | null {
  const body = envelope.body;
  const look = (o: unknown): number | null => {
    if (typeof o !== "object" || o === null) return null;
    const r = o as Record<string, unknown>;
    for (const k of BODY_TIME_KEYS) {
      const v = r[k];
      if (typeof v === "string" && v.startsWith("20")) {
        const t = Date.parse(v);
        if (Number.isFinite(t)) return t / 1000;
      }
    }
    return null;
  };
  const own = look(body) ?? look((body as Record<string, unknown> | undefined)?.["frontmatter"]);
  if (own !== null) return own;
  if (typeof envelope.hlc === "string") {
    const ms = Number(envelope.hlc.split(".")[0]);
    if (Number.isFinite(ms)) return ms / 1000;
  }
  return null;
}

/** The agent and time of every record in the store's shards under `root`. */
export function loadRecordStamps(root: string): Map<string, RecordStamp> {
  const out = new Map<string, RecordStamp>();
  const walk = (dir: string): void => {
    let entries: import("node:fs").Dirent[];
    try {
      entries = readdirSync(dir, { withFileTypes: true });
    } catch {
      return;
    }
    for (const e of entries) {
      const path = join(dir, e.name);
      if (e.isDirectory()) {
        if (e.name !== "blobs") walk(path);
        continue;
      }
      if (!e.name.endsWith(".jsonl")) continue;
      let text: string;
      try {
        text = readFileSync(path, "utf8");
      } catch {
        continue;
      }
      for (const line of text.split("\n")) {
        if (line === "") continue;
        let j: { id?: unknown; agent?: unknown; hlc?: unknown; body?: unknown };
        try {
          j = JSON.parse(line);
        } catch {
          continue;
        }
        if (typeof j.id !== "string" || typeof j.agent !== "string") continue;
        const at = recordTime(j);
        if (at !== null) out.set(j.id, { agent: j.agent, at });
      }
    }
  };
  walk(root);
  return out;
}

/** The harness of an agent name (`hermes-windows`, `hermes-windows-sub-…` -> hermes). */
export function harnessOfAgent(agent: string): OriginHarness | null {
  const a = agent.toLowerCase();
  if (a.startsWith("hermes")) return "hermes";
  if (a.startsWith("claude")) return "claude";
  return null;
}

// ---------------------------------------------------------------------------
// The resolver
// ---------------------------------------------------------------------------

export interface OriginSources {
  readonly stamps: ReadonlyMap<string, RecordStamp>;
  readonly hermes: Timeline;
  readonly hermesSessions: ReadonlyMap<string, string>;
  readonly claude: Timeline;
}

/** Load every source the origin of an item is read from. */
export async function loadOriginSources(input: {
  readonly storeRoot: string;
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly cacheDir: string | null;
}): Promise<OriginSources> {
  const hermes = await loadHermesSessions(join(hermesHome(input.env), "state.db"));
  const claudeDir = input.env["CLAUDE_CONFIG_DIR"]
    ? join(input.env["CLAUDE_CONFIG_DIR"], "projects")
    : join(homedir(), ".claude", "projects");
  const claude = loadClaudeTranscripts(
    claudeDir,
    input.cacheDir === null ? null : join(input.cacheDir, "claude-transcripts-cache.json"),
  );
  return {
    stamps: loadRecordStamps(input.storeRoot),
    hermes: hermes.timeline,
    hermesSessions: hermes.sessions,
    claude,
  };
}

function single<T>(values: Set<T>): T | null {
  return values.size === 1 ? values.values().next().value! : null;
}

/** The origin of one item, or `null` when it is unknown or mixed. */
export function itemOrigin(item: DreamWorkItem, sources: OriginSources): ItemOrigin | null {
  const body = item.body;
  if (body.operation === "board-candidates") {
    const subject = body.subject;
    if (subject.endsWith(".jsonl") && existsSync(subject)) {
      const models = new Set(safeTranscriptPairs(subject).map((p) => p[1]));
      const model = single(models);
      return model === null ? null : { harness: "claude", model };
    }
    const id = basename(subject).replace(/\.jsonl?$/, "");
    const model = sources.hermesSessions.get(id);
    return model === undefined ? null : { harness: "hermes", model };
  }
  const harnesses = new Set<OriginHarness>();
  const models = new Set<string>();
  for (const id of body.evidence) {
    const stamp = sources.stamps.get(id);
    if (stamp === undefined) continue;
    const harness = harnessOfAgent(stamp.agent);
    if (harness === null) continue;
    harnesses.add(harness);
    for (const m of modelsNear(harness === "hermes" ? sources.hermes : sources.claude, stamp.at)) {
      models.add(m);
    }
  }
  const model = single(models);
  if (model === null) return null;
  return { harness: single(harnesses), model };
}
