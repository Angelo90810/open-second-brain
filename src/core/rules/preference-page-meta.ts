/**
 * A preference page's frontmatter rebuilt from the store's preference
 * fold (task 2.10). A leaf of the preference writer and parser
 * (`preference.ts`), so the readers that walk the fold's pages
 * (`memory-pages.ts`) reach it without importing the writer:
 *
 *  - {@link DERIVED_FIELDS}, the fields a page spells with a `_` prefix;
 *  - {@link storeEntryMeta}, the frontmatter the page of one fold entry
 *    would carry, typed as the legacy parser types it.
 */

import { countersAtReach, type StorePreference } from "../store/read/store-entities.ts";
import type { StoreRecord } from "../store/envelope.ts";
import type { FrontmatterMap } from "../text/index.ts";
import { formatFrontmatter, parseFrontmatterText } from "../vault.ts";
import { isRetiredEntry } from "./preference-store.ts";
import { DERIVED_FIELDS } from "../store/preference-fields.ts";

const DERIVED_FIELD_SET: ReadonlySet<string> = new Set(DERIVED_FIELDS);

/** The derived fields a page always has, with the text `null` for no value (`preference.ts`). */
const NULL_TEXT_FIELDS: ReadonlySet<string> = new Set([
  "confirmed_at",
  "last_evidence_at",
  "confidence_value",
]);

/**
 * `storePreferenceMeta` (`preference.ts`) for an entry the caller already holds, so a
 * reader walking every preference of the fold reads the store once.
 */
export function storeEntryMeta(
  entry: StorePreference,
  slug: string,
): { readonly meta: FrontmatterMap; readonly retired: boolean } {
  const retired = isRetiredEntry(entry);
  const meta: Record<string, unknown> = {};
  for (const [name, value] of Object.entries(entry.state.fields)) {
    // `text` is the page body, not frontmatter (see `textOfFields`).
    if (name === "kind" || name === "id" || name === "text") continue;
    // A write clears a field with `null`: the page then has no such key,
    // but for the three the page writer spells `null`.
    const held = value === null && NULL_TEXT_FIELDS.has(name) ? "null" : value;
    if (held !== null) meta[DERIVED_FIELD_SET.has(name) ? `_${name}` : name] = held;
  }
  // Fork fix (2026-12-22, tumulo sombreado): a retired entry whose retire
  // fields were folded to `null` (a later human create echoed them back as
  // `null`, see `preferenceFields` in `dual-write-records.ts`) must still
  // render a parseable tombstone — `retired_at` and its companions are
  // required. The fold's history holds the human retire that carried them;
  // recover the newest value each field ever had there.
  if (retired) healRetireFieldsFromHistory(meta, entry);
  // Below local reach without the private partition's evidence (task 3.18).
  const counters = countersAtReach(entry);
  meta["_applied_count"] = counters.applied_count;
  meta["_violated_count"] = counters.violated_count;
  meta["kind"] = retired ? "brain-retired" : "brain-preference";
  meta["id"] = `${retired ? "ret" : "pref"}-${slug}`;
  const [typed] = parseFrontmatterText(formatFrontmatter(meta as FrontmatterMap, ""));
  return { meta: typed, retired };
}

/** Retire fields a retired tombstone requires, and the history records carry. */
const RETIRED_REQUIRED_FIELDS = [
  "retired_at",
  "retired_by",
  "retired_reason",
  "user_rejected_reason",
] as const;

function healRetireFieldsFromHistory(
  meta: Record<string, unknown>,
  entry: StorePreference,
): void {
  for (const field of RETIRED_REQUIRED_FIELDS) {
    if (meta[field] !== undefined && meta[field] !== null) continue;
    const recovered = newestHistoryValue(entry, field);
    if (recovered !== null) meta[field] = recovered;
  }
  // Fork fix (2026-12-29, tumulo de view edit): a rule deleted in the view
  // (`o2b-memory/rules.md`) is written as `{ status: "retired" }` alone
  // (view/corrections.ts) - no retired_at, retired_by or retired_reason ever
  // entered the fold, so the tombstone those fields require used to fail
  // parsing ("preference missing field: retired_at"). Synthesize them from
  // the retiring record's clock; the tombstone stays readable.
  const retiring = newestRetiredRecord(entry);
  if (meta["retired_at"] === undefined || meta["retired_at"] === null) {
    const ms = retiring === null ? null : hlcPhysicalMs(retiring);
    if (ms !== null) meta["retired_at"] = new Date(ms).toISOString();
  }
  if (meta["retired_reason"] === undefined || meta["retired_reason"] === null) {
    meta["retired_reason"] = "user-rejected";
  }
  if (meta["retired_by"] === undefined || meta["retired_by"] === null) {
    meta["retired_by"] = "[[o2b-memory/rules.md]]";
  }
}

function newestRetiredRecord(entry: StorePreference): StoreRecord | null {
  const history = [...entry.state.history].reverse();
  for (const record of history) {
    const body = record.body as Record<string, unknown> | undefined;
    const fields = body?.["fields"] as Record<string, unknown> | undefined;
    if (fields?.["status"] === "retired") return record;
  }
  return null;
}

function hlcPhysicalMs(record: StoreRecord): number | null {
  const hlc = (record as unknown as Record<string, unknown>)["hlc"];
  if (hlc !== undefined && hlc !== null && typeof hlc === "object") {
    const physical = (hlc as { physical?: unknown }).physical;
    if (typeof physical === "number" && Number.isFinite(physical)) return physical;
  }
  if (typeof hlc === "string") {
    const physical = Number(hlc.split(".")[0]);
    if (Number.isFinite(physical)) return physical;
  }
  return null;
}

function newestHistoryValue(entry: StorePreference, field: string): unknown {
  const history = [...entry.state.history].reverse();
  for (const record of history) {
    const body = record.body as Record<string, unknown> | undefined;
    const fields = body?.["fields"] as Record<string, unknown> | undefined;
    const value = fields?.[field];
    if (typeof value === "string" && value !== "") return value;
  }
  return null;
}
