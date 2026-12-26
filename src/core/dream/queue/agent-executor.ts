/**
 * The launched agent as an executor of the dream work queue (change
 * `dream-launched-agent`, design D4): after the decision model executor,
 * in a live pass on the dream owner's device, when ready work is left
 * that only an agent may do, the worker starts the user's own agent in a
 * short session that sees nothing but the queue, waits within a budget,
 * and ends it.
 *
 *  1. The session may take every text operation, and a closed operation
 *     when the decision model is not active or its use is off.
 *  2. Only a verified command is started (`agent-verified.ts`).
 *  3. The run's budget is the setting, clamped to what the caller has
 *     left less a reserve for the pass; under the minimum no session
 *     starts (`no-time`).
 *  4. The program is started without a shell, with the run's id and token
 *     in its environment; at the deadline it is ended.
 *  5. Every lease the run still holds is released, the run record and
 *     the server's config file are removed.
 *  6. A session that ended badly or answered nothing: the next fallback,
 *     once, with a fresh run.
 *  7. A session that answered and stopped at its item budget: another
 *     session of the same command, while ready work and the run's time
 *     budget last (at least {@link DREAM_AGENT_NEXT_MIN_MS}).
 */

import { mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

import type { StoreHandle } from "../../store/store-open.ts";
import type { DreamOwner } from "../owner/fold.ts";
import { requireDreamPlace } from "../owner/gate.ts";
import type { DreamAgentEnd, DreamAgentHost, DreamDecisionReads, DreamPlace } from "../place.ts";
import type { OwnerProtection } from "../../paths/index.ts";
import { dreamSessionTask } from "./dream-session.ts";
import { dreamAgentEnvName, resolveDreamAgentConfig, type DreamAgentCommand } from "./agent-config.ts";
import { dreamRunFilePath, removeDreamRunFile, writeDreamRunFile } from "./run-file.ts";
import {
  DREAM_AGENT_ROUTES_KEY,
  itemOrigin,
  loadOriginSources,
  parseDreamAgentRoutes,
  routeIndexFor,
  type DreamAgentRoute,
} from "./model-routes.ts";
import { DREAM_AGENT_MIN_MS } from "./constants.ts";
export { DREAM_AGENT_MIN_MS };
import {
  dreamAgentStateDir,
  dreamAgentVerification,
  recordDreamAgentLastRun,
} from "./agent-verified.ts";
import {
  askedOperationNames,
  dreamWorkAsk,
  dreamWorkElsewhere,
  isTextOperation,
  textOperationNames,
} from "./operations.ts";
import { readDreamWork, releaseRunWork, type DreamQueue } from "./queue.ts";
import {
  createDreamRun,
  dreamRunsDir,
  readDreamRunCalls,
  removeDreamRunUnderLock,
  withDreamRunLock,
  type DreamRunCall,
} from "./run-record.ts";
import { closeStaleWork, serveReadyWork } from "./serve.ts";
import {
  type PlatformDirsEnv,
  DREAM_EXECUTOR_SERVER_NAME,
  DREAM_RUN_ENV,
  DREAM_TOKEN_ENV,
  DREAM_WORK_TAKE,
  insideDreamSession,
  requirePolicyOperations,
} from "../../paths/index.ts";

/** Time kept back from the caller's deadline for the pass that follows. */
export const DREAM_AGENT_RESERVE_MS = 90_000;
/** Below this, what is left of a run's budget starts no fallback. */
export const DREAM_AGENT_FALLBACK_MIN_MS = 10_000;
/** Below this, what is left of a run's budget starts no next session after one that met its item budget. */
export const DREAM_AGENT_NEXT_MIN_MS = 20_000;
/** The one diagnostic line of an offer whose serve of an item threw (fixed words). */
const AGENT_SERVE_FAILED_LINE =
  "o2b dream: a work item could not be served for the dream agent; a later take serves it";

export interface AgentExecutorOptions {
  readonly protectToOwner: OwnerProtection;
  readonly platformDirsEnv: PlatformDirsEnv;
  /** Builds this checkout's CLI argv prefix for the started session server. */
  readonly o2bCommand: () => ReadonlyArray<string>;
  /** This machine under the config of the pass. */
  readonly place: DreamPlace;
  /** How the agent's program is found and started. */
  readonly agentHost: DreamAgentHost;
  /** Environment of the settings and of the started program (default `process.env`). */
  readonly env?: Readonly<Record<string, string | undefined>>;
  /** What is left of the caller's own deadline, in ms; absent for the dream verb. */
  readonly callerRemainingMs?: number;
  /** Only these commands (the check); default: the configured ones that are verified. */
  readonly commands?: ReadonlyArray<DreamAgentCommand>;
  /** Only these operations (the check); default: what the decision model does not answer. */
  readonly operations?: ReadonlyArray<string>;
  /** Overrides of the run's bounds (the check). */
  readonly budgetMs?: number;
  readonly items?: number;
  readonly batch?: number;
}

export interface AgentSessionRun {
  readonly agent: string;
  readonly run: string;
  readonly ended: string;
  readonly answered: number;
  readonly models: ReadonlyArray<string>;
  readonly calls: ReadonlyArray<DreamRunCall>;
  readonly failed: boolean;
  /** Why the leases the session still held could not be released at its end (they expire). */
  readonly release_error?: string;
}

export type AgentExecutorResult =
  | {
      readonly status: "skipped";
      readonly reason: "no-work" | "no-command" | "unverified" | "no-time" | "inside-session";
    }
  | {
      readonly status: "ran";
      readonly runs: ReadonlyArray<AgentSessionRun>;
      readonly answered: number;
    };

/**
 * The operations the session may take now: text always; an operation with
 * an ask (design D8 "The executor contract") when no decision model use
 * answers it: one with no `use`, or whose use the decision model does not
 * answer.
 */
export function agentOperations(
  place: DreamPlace,
  env: Readonly<Record<string, string | undefined>>,
  protectToOwner: OwnerProtection,
  platformDirsEnv: PlatformDirsEnv,
  decisions: Pick<
    DreamDecisionReads,
    "decisionModelModeFor" | "decisionThresholdsPathFor" | "resolveDecisionModelConfig"
  >,
): string[] {
  const cfg = decisions.resolveDecisionModelConfig(
    {
      env,
      config: place.config().data,
      vault: place.vault(),
      protectToOwner,
      markSource: platformDirsEnv,
      thresholdsPath: decisions.decisionThresholdsPathFor({}, place.configPath),
      resolveSecret: place.resolveSecret,
    },
    place.configPath,
  );
  const closed = askedOperationNames().filter((op) => {
    if (isTextOperation(op)) return false;
    const use = dreamWorkAsk(op)?.use;
    if (use === undefined || cfg.status !== "active") return true;
    return decisions.decisionModelModeFor(cfg, use) === "off";
  });
  return [...textOperationNames(), ...closed];
}

function fill(arg: string, values: Readonly<Record<string, string>>): string {
  let out = arg;
  for (const [key, value] of Object.entries(values)) out = out.split(key).join(value);
  return out;
}

function endedOf(result: DreamAgentEnd): string {
  if (result.status === "exited") {
    return result.signal !== null ? `exited by ${result.signal}` : `exited ${result.code}`;
  }
  if (result.status === "timed-out") return "timed-out";
  return `not-started: ${result.error}`;
}

/** Start one session of `command` on `store` and await it. */
export async function runAgentSession(
  queue: DreamQueue,
  owner: DreamOwner,
  command: DreamAgentCommand,
  input: {
    readonly budgetMs: number;
    readonly operations: ReadonlyArray<string>;
    /** Builds this checkout's CLI argv prefix for the session server. */
    readonly o2bCommand: () => ReadonlyArray<string>;
    readonly privateAllowed: boolean;
    readonly items: number;
    /** Items per take and per answer call (default 1, the one-item protocol). */
    readonly batch?: number;
    readonly configPath: string;
    readonly env: Readonly<Record<string, string | undefined>>;
    /** The host's owner restriction of the folder that holds the run's tokens and log. */
    readonly protectToOwner: OwnerProtection;
    readonly agentHost: DreamAgentHost;
    /** Fork (model routes): fills `{model}` in the command's arguments. */
    readonly model?: string;
    /** Fork (model routes): the only items the session may take. */
    readonly itemIds?: ReadonlyArray<string>;
    /** Fork (run file): where the session's run is written for a long-lived server; absent, none. */
    readonly runFile?: string;
  },
): Promise<AgentSessionRun> {
  requireAgentHost(input.agentHost, "runAgentSession");
  const store: StoreHandle = queue.store;
  const dsd = store.deviceStateDir;
  // Before the first file: the run record, the session's config with its
  // token, the leases and the log inherit the folder's restriction where
  // file modes mean nothing (Windows).
  const runsDir = dreamRunsDir(dsd);
  mkdirSync(runsDir, { recursive: true, mode: 0o700 });
  if (!input.protectToOwner(runsDir, "directory")) {
    throw new Error(
      `dream agent run refused: the runs folder could not be restricted to its owner: ${runsDir}`,
    );
  }
  const { record, token } = createDreamRun(dsd, {
    ownerRevision: owner.revision,
    budgetMs: input.budgetMs,
    operations: input.operations,
    privateAllowed: input.privateAllowed,
    itemBudget: input.items,
    ...(input.batch !== undefined ? { batch: input.batch } : {}),
    agent: command.label,
    ...(input.itemIds !== undefined ? { itemsAllowed: input.itemIds } : {}),
  });
  const run = record.run;
  const mcpConfigPath = join(runsDir, `${run}.mcp.json`);
  const logPath = join(runsDir, `${run}.log`);
  const [serverProgram, ...serverPrefix] = input.o2bCommand();
  // Absolute: the agent may start the server from another folder.
  const configPath = resolve(input.configPath);
  const serverArgs = [
    ...serverPrefix,
    "mcp",
    "--tool-profile",
    "dream-executor",
    "--config",
    configPath,
    ...(queue.vault !== null ? ["--vault", queue.vault] : []),
  ];
  const sessionEnv: Record<string, string> = {
    [DREAM_RUN_ENV]: run,
    [DREAM_TOKEN_ENV]: token,
    O2B_DEVICE_ID: store.device,
    OPEN_SECOND_BRAIN_STORE_ROOT: store.root,
    OPEN_SECOND_BRAIN_CONFIG: configPath,
    // A session writes its answers: the variable that narrows the server of
    // the host that started the pass is not meant for it.
    OPEN_SECOND_BRAIN_MCP_READ_ONLY: "0",
  };
  writeFileSync(
    mcpConfigPath,
    JSON.stringify(
      {
        mcpServers: {
          [DREAM_EXECUTOR_SERVER_NAME]: {
            command: serverProgram,
            args: serverArgs,
            env: sessionEnv,
          },
        },
      },
      null,
      2,
    ) + "\n",
    { mode: 0o600 },
  );
  // Fork: the same run, for a server that reads it from the run file (`run-file.ts`).
  if (input.runFile !== undefined) {
    writeDreamRunFile(
      {
        run,
        token,
        store_root: store.root,
        device: store.device,
        vault: queue.vault,
        config: configPath,
      },
      input.runFile,
    );
  }
  const values = {
    "{prompt}": dreamSessionTask(run, record.batch),
    "{mcp_config}": mcpConfigPath,
    "{mcp_command}": serverProgram!,
    "{mcp_args_json}": JSON.stringify(serverArgs),
    "{model}": input.model ?? "",
  };
  // Fork: the program `o2b` is this o2b itself (its runtime and entry), so a
  // command can start one of its own verbs (`o2b dream agent openai ...`)
  // without a shell, which a `.cmd` launcher would need on Windows.
  const self = command.program === "o2b" ? input.o2bCommand() : null;
  const program = self !== null ? self[0]! : input.agentHost.findProgram(command.program, input.env);
  const commandArgs = self !== null ? [...self.slice(1), ...command.args] : command.args;
  let result: DreamAgentEnd;
  let calls: DreamRunCall[] = [];
  let releaseError: string | null = null;
  try {
    result =
      program === null
        ? { status: "not-started", error: `${command.program} is not installed` }
        : await input.agentHost.runProgram({
            program,
            args: commandArgs.map((a) => fill(a, values)),
            env: { ...input.env, ...sessionEnv },
            deadline: Date.now() + input.budgetMs,
            logPath,
          });
  } finally {
    // The cleanup never throws past here: a release that cannot be made
    // leaves the leases to expire, and the session is still reported (and
    // the last run recorded) with what it did.
    try {
      withDreamRunLock(dsd, run, () => {
        calls = readDreamRunCalls(dsd, run);
        try {
          releaseRunWork(queue, run);
        } catch (err) {
          releaseError = err instanceof Error ? err.message : String(err);
        } finally {
          removeDreamRunUnderLock(dsd, run);
        }
      });
    } catch (err) {
      releaseError ??= err instanceof Error ? err.message : String(err);
    } finally {
      rmSync(mcpConfigPath, { force: true });
      if (input.runFile !== undefined) removeDreamRunFile(run, input.runFile);
    }
  }
  try {
    renameSync(logPath, join(runsDir, "last-session.log"));
  } catch {
    // No output was written.
  }
  const answered = calls.filter((c) => c.tool === "dream_work_answer" && c.outcome === "accepted");
  const models = [...new Set(answered.map((c) => c.model).filter((m): m is string => !!m))];
  const ended = endedOf(result);
  return {
    agent: command.label,
    run,
    ended,
    answered: answered.length,
    models,
    calls,
    failed: !(result.status === "exited" && result.code === 0) || answered.length === 0,
    ...(releaseError !== null ? { release_error: releaseError } : {}),
  };
}

/** Refuse a caller that left out an operation the agent's program is started with. */
export function requireAgentHost(host: DreamAgentHost | undefined, consumer: string): void {
  requirePolicyOperations(host, ["findProgram", "programVersion", "runProgram"], consumer);
}

/** Whether `session` stopped because a take met its item budget (work may be left). */
function endedAtItemBudget(session: AgentSessionRun): boolean {
  return session.calls.some((c) => c.tool === DREAM_WORK_TAKE && c.outcome === "item-budget");
}

/** Answer what only an agent may answer, within the bounds of this pass. */
export async function runAgentExecutor(
  queue: DreamQueue,
  owner: DreamOwner,
  options: AgentExecutorOptions,
): Promise<AgentExecutorResult> {
  const place = requireDreamPlace(options.place, "runAgentExecutor");
  requireAgentHost(options.agentHost, "runAgentExecutor");
  // The text operations it hands out are reread before each take.
  requirePolicyOperations(queue, ["preferencePageProse"], "runAgentExecutor");
  const dirs = place.dirs();
  const env = options.env ?? dirs.env;
  // No recursion: a dream session never starts another one.
  if (insideDreamSession(dirs.env) || insideDreamSession(env)) {
    return { status: "skipped", reason: "inside-session" };
  }
  const cfg = resolveDreamAgentConfig({ config: place.config().data, env });
  const stateDir = dreamAgentStateDir(dirs);
  const skip = (
    reason: "no-work" | "no-command" | "unverified" | "no-time",
  ): AgentExecutorResult => {
    if (reason !== "no-work") {
      recordDreamAgentLastRun(
        {
          at: new Date().toISOString(),
          status: reason,
          agent: null,
          model: null,
          answered: 0,
          ended: null,
          failed: false,
        },
        stateDir,
      );
    }
    return { status: "skipped", reason };
  };
  const configured =
    options.commands ?? (cfg.command === null ? [] : [cfg.command, ...cfg.fallbacks]);
  let operations = options.operations;
  if (operations === undefined) {
    // Loaded before the first lease, as the groups of the decision executor.
    const { decisionModelModeFor, decisionThresholdsPathFor, resolveDecisionModelConfig } = await (
      await import("../../decision-model/index.ts")
    )
      .openDecisionModel()
      .config();
    const { protectToOwner, platformDirsEnv } = options;
    operations = agentOperations(place, env, protectToOwner, platformDirsEnv, {
      decisionModelModeFor,
      decisionThresholdsPathFor,
      resolveDecisionModelConfig,
    });
  }
  const allowed = new Set(operations);
  // Ready work the session could be handed now: an item of an operation that
  // serves only once its serve built what it is handed, a stale one closed,
  // another device's device-bound item never (`serve.ts`).
  const readyWork = async (): Promise<boolean> => {
    const work = await serveReadyWork(queue, {
      want: 1,
      now: Date.now(),
      filter: (item) =>
        allowed.has(item.body.operation) &&
        (cfg.privateAllowed || item.partition !== "private") &&
        !dreamWorkElsewhere(item, queue.store.device),
    });
    if (work.failed > 0) place.writeWarning(`${AGENT_SERVE_FAILED_LINE}\n`);
    closeStaleWork(queue, work.stale);
    return work.handed.length > 0;
  };
  if (!(await readyWork())) return { status: "skipped", reason: "no-work" };
  if (configured.length === 0) return skip("no-command");
  const commands =
    options.commands ?? configured.filter((c) => dreamAgentVerification(c, stateDir) !== null);
  if (commands.length === 0) return skip("unverified");
  let budget = options.budgetMs ?? cfg.budgetMs;
  if (options.callerRemainingMs !== undefined) {
    budget = Math.min(budget, options.callerRemainingMs - DREAM_AGENT_RESERVE_MS);
  }
  if (budget < DREAM_AGENT_MIN_MS) return skip("no-time");
  // Fork (model routes): with routes set, the queue is answered by the model
  // that produced each item; the default command answers the rest.
  const routes =
    options.commands === undefined ? parseDreamAgentRoutes(routesSetting(env, place.config().data)) : [];
  if (routes.length > 0) {
    const routed = await runRoutedSessions(queue, owner, {
      routes,
      defaults: commands,
      budget,
      operations,
      privateAllowed: cfg.privateAllowed,
      items: options.items ?? cfg.items,
      batch: options.batch ?? cfg.batch,
      configPath: place.configPath,
      env,
      stateDir,
      o2bCommand: options.o2bCommand,
      protectToOwner: options.protectToOwner,
      agentHost: options.agentHost,
      runFile: dreamRunFilePath(dirs),
    });
    if (routed.length > 0) {
      const lastRouted = routed[routed.length - 1]!;
      const total = routed.reduce((n, r) => n + r.answered, 0);
      recordDreamAgentLastRun(
        {
          at: new Date().toISOString(),
          status: "ran",
          agent: lastRouted.agent,
          model: [...new Set(routed.flatMap((r) => r.models))].join(", ") || null,
          answered: total,
          ended: lastRouted.ended,
          failed: lastRouted.failed,
        },
        stateDir,
      );
      return { status: "ran", runs: routed, answered: total };
    }
    return { status: "skipped", reason: "no-work" };
  }
  const started = Date.now();
  const runs: AgentSessionRun[] = [];
  // The first command, then one fallback at most. A session that answered
  // and ended at its item budget is followed by another of the same
  // command while ready work and the time budget last: the item budget
  // bounds one session (its context), the time budget the whole run.
  let index = 0;
  for (;;) {
    const command = commands[index]!;
    const left = budget - (Date.now() - started);
    let session: AgentSessionRun;
    try {
      // oxlint-disable-next-line no-await-in-loop -- sessions run one after another
      session = await runAgentSession(queue, owner, command, {
        protectToOwner: options.protectToOwner,
        budgetMs: left,
        o2bCommand: options.o2bCommand,
        operations,
        privateAllowed: cfg.privateAllowed,
        items: options.items ?? cfg.items,
        batch: options.batch ?? cfg.batch,
        configPath: place.configPath,
        agentHost: options.agentHost,
        env,
        runFile: dreamRunFilePath(dirs),
      });
    } catch (err) {
      try {
        recordDreamAgentLastRun(
          {
            at: new Date().toISOString(),
            status: "ran",
            agent: command.label,
            model: null,
            answered: runs.reduce((n, r) => n + r.answered, 0),
            ended: err instanceof Error ? err.message : String(err),
            failed: true,
          },
          stateDir,
        );
      } catch (recordErr) {
        place.writeWarning(
          `warning: could not record the failed dream agent run: ` +
            `${recordErr instanceof Error ? recordErr.message : String(recordErr)}\n`,
        );
      }
      throw err;
    }
    runs.push(session);
    const leftAfter = budget - (Date.now() - started);
    if (session.failed) {
      if (index > 0 || commands.length < 2 || leftAfter < DREAM_AGENT_FALLBACK_MIN_MS) break;
      index = 1;
      continue;
    }
    if (!endedAtItemBudget(session) || leftAfter < DREAM_AGENT_NEXT_MIN_MS) break;
    // oxlint-disable-next-line no-await-in-loop -- the next session only while work is left
    if (!(await readyWork())) break;
  }
  const last = runs[runs.length - 1]!;
  recordDreamAgentLastRun(
    {
      at: new Date().toISOString(),
      status: "ran",
      agent: last.agent,
      model: last.models[0] ?? null,
      answered: runs.reduce((n, r) => n + r.answered, 0),
      ended: last.ended,
      failed: last.failed,
    },
    stateDir,
  );
  return { status: "ran", runs, answered: runs.reduce((n, r) => n + r.answered, 0) };
}

// ---------------------------------------------------------------------------
// Fork (Angelo90810): model routes
// ---------------------------------------------------------------------------

function routesSetting(
  env: Readonly<Record<string, string | undefined>>,
  config: Readonly<Record<string, string>>,
): string | null {
  const fromEnv = env[dreamAgentEnvName(DREAM_AGENT_ROUTES_KEY)];
  if (fromEnv !== undefined && fromEnv.trim() !== "") return fromEnv;
  const fromConfig = config[DREAM_AGENT_ROUTES_KEY];
  return fromConfig !== undefined && fromConfig.trim() !== "" ? fromConfig : null;
}

interface RouteGroup {
  /** The route's command, or `null` for the default chain. */
  readonly command: DreamAgentCommand | null;
  readonly model: string | null;
  readonly ids: string[];
}

/**
 * Group the ready items by route and run each group's sessions: a route's
 * command first (with `{model}` filled), the default command when that
 * session fails; the default chain (command, then its first fallback)
 * for items no verified route answers. Groups share what is left of the
 * budget in turn. Returns every session started.
 */
async function runRoutedSessions(
  queue: DreamQueue,
  owner: DreamOwner,
  input: {
    readonly routes: ReadonlyArray<DreamAgentRoute>;
    readonly defaults: ReadonlyArray<DreamAgentCommand>;
    readonly budget: number;
    readonly operations: ReadonlyArray<string>;
    readonly privateAllowed: boolean;
    readonly items: number;
    readonly batch: number;
    readonly configPath: string;
    readonly env: Readonly<Record<string, string | undefined>>;
    readonly stateDir: string;
    readonly o2bCommand: () => ReadonlyArray<string>;
    readonly protectToOwner: OwnerProtection;
    readonly agentHost: DreamAgentHost;
    readonly runFile: string;
  },
): Promise<AgentSessionRun[]> {
  const started = Date.now();
  const allowed = new Set(input.operations);
  const now = Date.now();
  const state = readDreamWork(queue.store, {
    now,
    ...(queue.reads !== undefined ? { reads: queue.reads } : {}),
  });
  const ready = state.order
    .map((id) => state.items.get(id)!)
    .filter(
      (item) =>
        item.ready &&
        (item.retry_at === null || Date.parse(item.retry_at) <= now) &&
        allowed.has(item.body.operation) &&
        (input.privateAllowed || item.partition !== "private") &&
        !dreamWorkElsewhere(item, queue.store.device),
    );
  if (ready.length === 0) return [];
  const sources = await loadOriginSources({
    storeRoot: queue.store.root,
    env: input.env,
    cacheDir: input.stateDir,
  });
  const verified = input.routes.map((r) => dreamAgentVerification(r.command, input.stateDir) !== null);
  const groups = new Map<string, RouteGroup>();
  for (const item of ready) {
    const origin = itemOrigin(item, sources);
    const index = routeIndexFor(input.routes, origin);
    const routed = index >= 0 && verified[index] === true;
    const key = routed ? `${index}\u0000${origin!.model}` : "default";
    let group = groups.get(key);
    if (group === undefined) {
      group = routed
        ? { command: input.routes[index]!.command, model: origin!.model, ids: [] }
        : { command: null, model: null, ids: [] };
      groups.set(key, group);
    }
    group.ids.push(item.id);
  }
  // Routed groups first, the default chain last.
  const ordered = [...groups.values()].sort((a, b) => (a.command === null ? 1 : 0) - (b.command === null ? 1 : 0));
  const runs: AgentSessionRun[] = [];
  const session = (command: DreamAgentCommand, group: RouteGroup, budgetMs: number) =>
    runAgentSession(queue, owner, command, {
      budgetMs,
      operations: input.operations,
      o2bCommand: input.o2bCommand,
      protectToOwner: input.protectToOwner,
      agentHost: input.agentHost,
      privateAllowed: input.privateAllowed,
      items: input.items,
      batch: input.batch,
      configPath: input.configPath,
      env: input.env,
      ...(group.model !== null ? { model: group.model } : {}),
      itemIds: group.ids,
      runFile: input.runFile,
    });
  for (let g = 0; g < ordered.length; g++) {
    const group = ordered[g]!;
    const left = input.budget - (Date.now() - started);
    const share = Math.floor(left / (ordered.length - g));
    if (share < DREAM_AGENT_MIN_MS) break;
    const groupStarted = Date.now();
    const chain = group.command !== null ? [group.command, ...input.defaults.slice(0, 1)] : [...input.defaults];
    let index = 0;
    for (;;) {
      const command = chain[index];
      if (command === undefined) break;
      const remaining = share - (Date.now() - groupStarted);
      if (remaining < DREAM_AGENT_FALLBACK_MIN_MS) break;
      // oxlint-disable-next-line no-await-in-loop -- sessions run one after another
      const run = await session(command, group, remaining);
      runs.push(run);
      if (run.failed) {
        if (index > 0) break;
        index = 1;
        continue;
      }
      if (!endedAtItemBudget(run) || share - (Date.now() - groupStarted) < DREAM_AGENT_NEXT_MIN_MS) break;
    }
  }
  return runs;
}
