/**
 * Fork (Angelo90810): the run of the dream session going on now, in a file.
 *
 * Upstream hands a session's MCP server its run in the environment, so the
 * server is started by the session's own program. A harness that keeps its
 * MCP servers in a long-lived process (Hermes' gateway) cannot give one run
 * per session that way. With `OPEN_SECOND_BRAIN_DREAM_RUN_FILE` set, the
 * server starts without a run and reads this file on every call instead;
 * the worker writes it (owner-only) when a session starts and removes it
 * when the session ends. The file holds what the environment would: the
 * run, its token, the store and the vault it is served from.
 */

import { mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";

import type { PlatformDirsEnv } from "../../paths/index.ts";
import { dreamAgentStateDir } from "./agent-verified.ts";

export const DREAM_RUN_FILE_ENV = "OPEN_SECOND_BRAIN_DREAM_RUN_FILE";

export interface DreamRunFile {
  readonly run: string;
  readonly token: string;
  readonly store_root: string;
  readonly device: string;
  readonly vault: string | null;
  readonly config: string | null;
}

/** The machine's one run file (sessions run one at a time). */
export function dreamRunFilePath(dirs: PlatformDirsEnv): string {
  return join(dreamAgentStateDir(dirs), "current-run.json");
}

export function writeDreamRunFile(file: DreamRunFile, path: string): void {
  mkdirSync(dirname(path), { recursive: true, mode: 0o700 });
  writeFileSync(path, `${JSON.stringify(file)}\n`, { mode: 0o600 });
}

/** Remove the file if it still names `run` (a later session's file is left alone). */
export function removeDreamRunFile(run: string, path: string): void {
  if (readDreamRunFile(path)?.run === run) rmSync(path, { force: true });
}

export function readDreamRunFile(path: string): DreamRunFile | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(readFileSync(path, "utf8"));
  } catch {
    return null;
  }
  if (typeof parsed !== "object" || parsed === null) return null;
  const o = parsed as Record<string, unknown>;
  const str = (k: string): string | null => (typeof o[k] === "string" && o[k] !== "" ? (o[k] as string) : null);
  const run = str("run");
  const token = str("token");
  const storeRoot = str("store_root");
  const device = str("device");
  if (run === null || token === null || storeRoot === null || device === null) return null;
  return { run, token, store_root: storeRoot, device, vault: str("vault"), config: str("config") };
}
