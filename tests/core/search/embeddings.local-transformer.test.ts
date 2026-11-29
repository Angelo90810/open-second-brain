import { test, expect } from "bun:test";

import { LocalProvider } from "../../../src/core/search/embeddings/local-provider.ts";
import {
  LOCAL_TRANSFORMER_ONNX_REPOS,
  LocalTransformerProvider,
} from "../../../src/core/search/embeddings/local-transformer-provider.ts";
import {
  E5_PASSAGE_PREFIX,
  E5_QUERY_PREFIX,
  effectiveInputWindowTokens,
  passagePrefixSentByProvider,
  queryPrefixSentByProvider,
  resolveEmbeddingPrefixes,
} from "../../../src/core/search/embeddings/presets.ts";
import { makeProvider } from "../../../src/core/search/embeddings/provider.ts";
import {
  isLocalTransformer,
  LOCAL_EMBEDDING_MODEL,
  localEmbeddingModel,
} from "../../../src/core/search/embeddings/signature.ts";
import type { ResolvedEmbeddingConfig } from "../../../src/core/search/types.ts";

const E5 = "intfloat/multilingual-e5-small";

function localConfig(
  overrides: Partial<Omit<ResolvedEmbeddingConfig, "localModel">> & {
    localModel?: string | null;
  } = {},
): ResolvedEmbeddingConfig {
  const localModel = overrides.localModel === undefined ? E5 : overrides.localModel;
  const prefixes = resolveEmbeddingPrefixes(localModel, null, null);
  const { localModel: _drop, ...rest } = overrides;
  return Object.freeze({
    enabled: true,
    provider: "local",
    baseUrl: null,
    model: null,
    ...(localModel === null ? {} : { localModel }),
    apiKey: null,
    dimension: null,
    timeoutMs: 10_000,
    concurrency: 1,
    batchSize: 16,
    costGateUsd: 0,
    maxRetries: 3,
    ...prefixes,
    ...rest,
  });
}

// ── selection ────────────────────────────────────────────────────────────────

test("local without embedding_local_model, or with the hashing name, stays the hashing embedder", () => {
  expect(isLocalTransformer({ provider: "local" })).toBe(false);
  expect(isLocalTransformer({ provider: "local", localModel: "  " })).toBe(false);
  expect(isLocalTransformer({ provider: "local", localModel: LOCAL_EMBEDDING_MODEL })).toBe(false);
  expect(localEmbeddingModel({ provider: "local" })).toBe(LOCAL_EMBEDDING_MODEL);
  expect(makeProvider(localConfig({ localModel: null, dimension: 64 }))).toBeInstanceOf(
    LocalProvider,
  );
});

test("a stale embedding_model never switches the local embedder", () => {
  const cfg = localConfig({ localModel: null, model: E5, dimension: 64 });
  expect(isLocalTransformer(cfg)).toBe(false);
  expect(makeProvider(cfg)).toBeInstanceOf(LocalProvider);
});

test("local with embedding_local_model selects the in-process transformer", () => {
  expect(isLocalTransformer({ provider: "local", localModel: E5 })).toBe(true);
  expect(localEmbeddingModel({ provider: "local", localModel: ` ${E5} ` })).toBe(E5);
  const p = makeProvider(localConfig());
  expect(p).toBeInstanceOf(LocalTransformerProvider);
  expect(p.name).toBe("local");
  expect(p.model).toBe(E5);
  // The curated preset fixes the width before any model is loaded.
  expect(p.dimension).toBe(384);
});

test("a remote provider is never a local transformer, whatever the model", () => {
  expect(isLocalTransformer({ provider: "openai-compat", localModel: E5 })).toBe(false);
});

test("curated presets map to their ONNX exports", () => {
  expect(LOCAL_TRANSFORMER_ONNX_REPOS[E5]).toBe("Xenova/multilingual-e5-small");
});

// ── window and prefixes ──────────────────────────────────────────────────────

test("the transformer has the model's declared window; the hashing embedder has none", () => {
  expect(effectiveInputWindowTokens(localConfig())).toBe(512);
  expect(effectiveInputWindowTokens(localConfig({ localModel: null }))).toBeNull();
  expect(effectiveInputWindowTokens(localConfig({ inputWindowTokens: 300 }))).toBe(300);
});

test("e5 prefixes are counted as sent by the local backend", () => {
  const cfg = localConfig();
  expect(cfg.queryPrefix).toBe(E5_QUERY_PREFIX);
  expect(passagePrefixSentByProvider("local", cfg.passagePrefix, true)).toBe(E5_PASSAGE_PREFIX);
  expect(queryPrefixSentByProvider("local", cfg.queryPrefix, true)).toBe(E5_QUERY_PREFIX);
  // The hashing embedder sends no prefix, whatever is configured.
  expect(passagePrefixSentByProvider("local", "P: ")).toBe("");
  expect(queryPrefixSentByProvider("local", "Q: ")).toBe("");
});

test("a symmetric call (no kind) gets the query prefix, as the e5 card prescribes", () => {
  const p = new LocalTransformerProvider(localConfig()) as unknown as {
    prefixFor(kind?: "query" | "passage"): string;
  };
  expect(p.prefixFor()).toBe(E5_QUERY_PREFIX);
  expect(p.prefixFor("passage")).toBe(E5_PASSAGE_PREFIX);
  const plain = new LocalTransformerProvider(
    localConfig({ localModel: "BAAI/bge-m3" }),
  ) as unknown as { prefixFor(kind?: "query" | "passage"): string };
  expect(plain.prefixFor()).toBe("");
});

test("empty input embeds to nothing without loading a model", async () => {
  const p = new LocalTransformerProvider(localConfig({ localModel: "no/such-model" }));
  expect(await p.embed([])).toEqual([]);
});

// ── real model (opt-in: downloads ~130 MB once) ──────────────────────────────

const REAL = process.env["O2B_TEST_LOCAL_TRANSFORMER"] === "1";

test.skipIf(!REAL)(
  "real e5-small ranks Portuguese paraphrases above unrelated text",
  async () => {
    const p = new LocalTransformerProvider(localConfig());
    const docs = await p.embed(
      [
        "Como reinstalar o Windows e restaurar o backup do PC",
        "Decisão: o JurisOne usa Supabase como banco de dados principal",
        "Receita de bolo de cenoura com cobertura de chocolate",
      ],
      "passage",
    );
    const [q1, q2] = await p.embed(
      ["formatar o computador", "qual banco de dados o jurisone usa"],
      "query",
    );
    const cos = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i]!, 0);
    const best = (q: number[]) =>
      docs.map((d) => cos(q, d)).reduce((bi, s, i, all) => (s > all[bi]! ? i : bi), 0);
    expect(docs[0]!.length).toBe(384);
    expect(best(q1!)).toBe(0);
    expect(best(q2!)).toBe(1);
    // The text the old OpenRouter screener refused embeds like any other.
    const [screened] = await p.embed(["metadata: x\ndata: 2026-11-26"], "passage");
    expect(screened!.length).toBe(384);
  },
  120_000,
);

test.skipIf(!REAL)(
  "an idle pipeline is disposed and transparently reloads on the next embed",
  async () => {
    const saved = process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_IDLE_MS"];
    process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_IDLE_MS"] = "50";
    try {
      const p = new LocalTransformerProvider(localConfig());
      const [a] = await p.embed(["reinstalar o windows"], "query");
      await new Promise((r) => setTimeout(r, 200));
      const [b] = await p.embed(["reinstalar o windows"], "query");
      // Same model, same text: the reloaded pipeline gives the same vector.
      expect(b!.length).toBe(a!.length);
      for (let i = 0; i < a!.length; i++) expect(b![i]!).toBeCloseTo(a![i]!, 5);
    } finally {
      if (saved === undefined) delete process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_IDLE_MS"];
      else process.env["OPEN_SECOND_BRAIN_EMBEDDING_LOCAL_IDLE_MS"] = saved;
    }
  },
  120_000,
);
