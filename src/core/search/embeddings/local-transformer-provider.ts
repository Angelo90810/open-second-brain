/**
 * In-process local transformer embedder (fork: local-transformer embeddings).
 *
 * The opt-in local transformer the hashing embedder's header anticipates:
 * selected by `embedding_provider: local` plus a transformer
 * `embedding_local_model` (for example `intfloat/multilingual-e5-small`). It runs
 * an ONNX sentence-embedding model through `@huggingface/transformers`
 * INSIDE this process:
 *
 *   - no endpoint, no API key, no quota, no content screening;
 *   - no resident server: the model loads on the first `embed()` of the
 *     process and goes away when the process exits;
 *   - the only network use is the one-time model download into the
 *     machine cache (`<cacheBaseDir>/open-second-brain/models`), skipped
 *     entirely when `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_OFFLINE=1`.
 *
 * `@huggingface/transformers` is an OPTIONAL dependency, imported lazily,
 * so installs that never select a transformer model never load it.
 *
 * Asymmetric-instruction families (e5) get their `query:` / `passage:`
 * prefixes exactly as `openai-compat` sends them: the resolved
 * `queryPrefix` / `passagePrefix` from the config.
 */

import { join } from "node:path";

import { cacheBaseDir } from "../../platform-dirs.ts";
import { SearchError } from "../types.ts";
import type { ResolvedEmbeddingConfig } from "../types.ts";
import type { EmbedCallOptions, EmbedKind, EmbeddingProvider, PingResult } from "./contract.ts";
import { findEmbeddingPreset } from "./presets.ts";

/**
 * ONNX exports of the curated presets. The preset names the canonical
 * checkpoint (what the signature and the census key on); the runtime
 * loads its ONNX export. A model string outside this table is loaded as
 * given, so any transformers.js-compatible repo id or local path works.
 */
export const LOCAL_TRANSFORMER_ONNX_REPOS: Readonly<Record<string, string>> = Object.freeze({
  "intfloat/multilingual-e5-small": "Xenova/multilingual-e5-small",
  "intfloat/multilingual-e5-base": "Xenova/multilingual-e5-base",
  "intfloat/multilingual-e5-large": "Xenova/multilingual-e5-large",
  "BAAI/bge-m3": "Xenova/bge-m3",
  "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2":
    "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
  "sentence-transformers/LaBSE": "Xenova/LaBSE",
});

/** Pooling per family: bge uses the CLS token, the rest mean-pool. */
function poolingFor(model: string): "mean" | "cls" {
  return /(^|[/-])bge([/-]|$)/i.test(model) ? "cls" : "mean";
}

/** Machine-side model cache; never inside a vault. */
export function localTransformerCacheDir(): string {
  const override = process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_CACHE_DIR"];
  if (override !== undefined && override.trim() !== "") return override.trim();
  return join(cacheBaseDir(), "open-second-brain", "models");
}

/** Minimal surface of the transformers.js feature-extraction pipeline used here. */
type FeatureExtractor = ((
  texts: string[],
  opts: { pooling: "mean" | "cls"; normalize: boolean },
) => Promise<{ tolist(): number[][] }>) & { dispose?: () => Promise<void> | void };

type TransformersModule = {
  env: { cacheDir: string; allowRemoteModels: boolean };
  pipeline: (task: string, model: string, opts?: Record<string, unknown>) => Promise<unknown>;
};

/**
 * One pipeline per (repo, dtype) per process, shared by every provider
 * instance. A long-lived process (the MCP server) would otherwise hold the
 * model (~450 MB for e5-small) for as long as it runs, so an idle pipeline
 * is disposed after `OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_IDLE_MS` (default
 * 5 min, `0` keeps it loaded) with no embed in flight, and reloads on the
 * next call. The timer is unref'd, so it never keeps a CLI process alive.
 */
interface PipelineSlot {
  readonly pending: Promise<FeatureExtractor>;
  inFlight: number;
  timer: ReturnType<typeof setTimeout> | null;
}
const PIPELINES = new Map<string, PipelineSlot>();

/** Default batch: measured faster and ~200 MB lighter than 32 on e5-small. */
export const LOCAL_TRANSFORMER_DEFAULT_BATCH = 8;

function idleMs(): number {
  const raw = process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_IDLE_MS"];
  const n = raw === undefined || raw.trim() === "" ? 300_000 : Number(raw);
  return Number.isFinite(n) && n >= 0 ? n : 300_000;
}

function scheduleIdleDispose(key: string, slot: PipelineSlot): void {
  const ms = idleMs();
  if (ms === 0 || slot.inFlight > 0) return;
  if (slot.timer !== null) clearTimeout(slot.timer);
  slot.timer = setTimeout(() => {
    if (slot.inFlight > 0 || PIPELINES.get(key) !== slot) return;
    PIPELINES.delete(key);
    void slot.pending.then((fe) => fe.dispose?.()).catch(() => {});
  }, ms);
  (slot.timer as { unref?: () => void }).unref?.();
}

async function loadTransformers(): Promise<TransformersModule> {
  try {
    return (await import("@huggingface/transformers")) as unknown as TransformersModule;
  } catch (err) {
    throw new SearchError(
      "EMBEDDING_DISABLED",
      "the local transformer embedder needs the optional dependency " +
        "'@huggingface/transformers' (run `bun add @huggingface/transformers` in the " +
        `open-second-brain install): ${(err as Error).message}`,
    );
  }
}

export class LocalTransformerProvider implements EmbeddingProvider {
  readonly name = "local";
  readonly model: string;
  dimension: number | null;
  private readonly repo: string;
  private readonly dtype: string;
  private readonly batchSize: number;
  private readonly queryPrefix: string;
  private readonly passagePrefix: string;

  constructor(config: ResolvedEmbeddingConfig) {
    const model = config.localModel?.trim() ?? "";
    if (model === "") {
      throw new SearchError(
        "INVALID_INPUT",
        "embedding_local_model is required for a local transformer",
      );
    }
    this.model = model;
    this.repo = LOCAL_TRANSFORMER_ONNX_REPOS[model] ?? model;
    this.dtype = process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_DTYPE"]?.trim() || "q8";
    this.dimension = config.dimension ?? findEmbeddingPreset(model)?.dimension ?? null;
    const batchEnv = Number(process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_BATCH"] ?? "");
    this.batchSize =
      Number.isInteger(batchEnv) && batchEnv > 0
        ? Math.min(batchEnv, 64)
        : Math.max(1, Math.min(config.batchSize, LOCAL_TRANSFORMER_DEFAULT_BATCH));
    this.queryPrefix = config.queryPrefix ?? "";
    this.passagePrefix = config.passagePrefix ?? "";
  }

  private get slotKey(): string {
    return `${this.repo}\u0000${this.dtype}`;
  }

  /** Acquire the shared pipeline; every acquire is paired with {@link release}. */
  private acquire(): PipelineSlot {
    const key = this.slotKey;
    let slot = PIPELINES.get(key);
    if (slot === undefined) {
      const pending = (async () => {
        const tf = await loadTransformers();
        tf.env.cacheDir = localTransformerCacheDir();
        const offline = process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_OFFLINE"];
        if (offline === "1" || offline === "true") tf.env.allowRemoteModels = false;
        return (await tf.pipeline("feature-extraction", this.repo, {
          dtype: this.dtype,
        })) as FeatureExtractor;
      })();
      const created: PipelineSlot = { pending, inFlight: 0, timer: null };
      // A failed load must not poison later attempts in the same process.
      pending.catch(() => {
        if (PIPELINES.get(key) === created) PIPELINES.delete(key);
      });
      PIPELINES.set(key, created);
      slot = created;
    }
    if (slot.timer !== null) {
      clearTimeout(slot.timer);
      slot.timer = null;
    }
    slot.inFlight += 1;
    return slot;
  }

  private release(slot: PipelineSlot): void {
    slot.inFlight -= 1;
    scheduleIdleDispose(this.slotKey, slot);
  }

  private prefixFor(kind: EmbedKind | undefined): string {
    if (kind === "query") return this.queryPrefix;
    if (kind === "passage") return this.passagePrefix;
    // No kind = a symmetric comparison (entity, principle and document
    // dedup embed both sides the same way). The e5 model card: "Use
    // 'query: ' prefix for symmetric tasks such as semantic similarity".
    // Models without asymmetric prefixes resolve "" here anyway.
    return this.queryPrefix;
  }

  async embed(
    texts: ReadonlyArray<string>,
    kind?: EmbedKind,
    opts?: EmbedCallOptions,
  ): Promise<number[][]> {
    if (texts.length === 0) return [];
    const slot = this.acquire();
    try {
      return await this.embedWith(await slot.pending, texts, kind, opts);
    } finally {
      this.release(slot);
    }
  }

  private async embedWith(
    fe: FeatureExtractor,
    texts: ReadonlyArray<string>,
    kind: EmbedKind | undefined,
    opts: EmbedCallOptions | undefined,
  ): Promise<number[][]> {
    const prefix = this.prefixFor(kind);
    const pooling = poolingFor(this.model);
    const out: number[][] = [];
    for (let i = 0; i < texts.length; i += this.batchSize) {
      if (opts?.signal?.aborted) {
        throw new SearchError("EMBEDDING_PROVIDER_TIMEOUT", "local transformer embed aborted");
      }
      const batch = texts.slice(i, i + this.batchSize).map((t) => prefix + t);
      // Sequential on purpose: one ONNX session per process, batches share it.
      // eslint-disable-next-line no-await-in-loop
      const tensor = await fe(batch, { pooling, normalize: true });
      const vectors = tensor.tolist();
      for (const v of vectors) {
        if (this.dimension === null) this.dimension = v.length;
        if (v.length !== this.dimension) {
          throw new SearchError(
            "EMBEDDING_DIMENSION_MISMATCH",
            `local transformer '${this.model}' returned ${v.length} dimensions, expected ${this.dimension}`,
          );
        }
        out.push(v);
      }
    }
    return out;
  }

  async ping(): Promise<PingResult> {
    try {
      const [v] = await this.embed(["ping"], "query");
      return { ok: true, dimension: v!.length };
    } catch (err) {
      return { ok: false, reason: (err as Error).message };
    }
  }
}
