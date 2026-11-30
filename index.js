/**
 * dsh-tdai-memory — TencentDB Agent Memory ported into DeepSeek Harness.
 *
 * Reuses the host-neutral core of `tdai-memory-openclaw-plugin`
 * (TdaiCore: L0 conversation capture -> L1 structured facts -> L2 scenes ->
 * L3 persona; vector recall; memory/conversation search) through a thin
 * DshHostAdapter. The existing data directory (~/.memory-tencentdb/memory-tdai)
 * is reused as-is, so previously accumulated memories stay available.
 *
 * Fork note: this fork isolates memory per agent. Each superagent Session (and
 * its companion) gets its own store under `<dataDir>/agents/<id>/` and its own
 * TdaiCore; the master Session and ticket workers share `agents/_shared/`, which
 * adopts the pre-fork single store on first start. See namespaces.js,
 * core-registry.js and memory-core.js. Memory is written per agent but may be
 * read across stores: `scope: "all"` on either search tool merges every
 * existing agent's store (see global-search.js); writes, capture, recall and
 * offload stay inside one namespace. Set `isolatePerAgent: false` to fall
 * back to the single shared store at `<dataDir>`.
 *
 * Wiring:
 *  - `session/event` (turn/start, turn/end) -> L0 capture + pipeline trigger
 *  - `system-prompt/assemble` waterfall -> per-turn recall injection
 *    (relevant L1 memories + L3 persona + L2 scene navigation)
 *  - tools `tdai_memory_search` / `tdai_conversation_search`
 *  - LLM calls (L1/L2/L3 extraction) go through the standalone OpenAI-
 *    compatible runner (config `llm`, falls back to TDAI_LLM_* env vars)
 *  - embeddings through the configurable OpenAI-compatible endpoint
 *    (defaults to the local Qwen3-Embedding-0.6B service on :8088)
 */
import os from "node:os";
import { join } from "node:path";
import z from "@deepseek-ai/schemastery";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { parseConfig } from "./vendor/tdai/config.js";
import { createCoreRegistry } from "./core-registry.js";
import { createTdaiCore, searchConversationsIn, searchMemoriesIn } from "./memory-core.js";
import { SHARED_NAMESPACE, agentsRoot, existingNamespaces, migrateLegacyStore, namespaceOfSession, storeDirForNamespace } from "./namespaces.js";
import { formatGlobalResults, scopeOf, searchStores } from "./global-search.js";
import { createRecallCache, recallWithTimeout } from "./recall-runtime.js";

/** Cordis plugin name. */
const name = "tdai-memory";
/** Services this row injects. */
const inject = ["sessions", "systemPrompt", "tools"];
/** Settings namespace owned by this plugin (Web UI settings section). */
const NS = "tdai-memory";

/** Runtime schema for the tdai-memory row. */
const Config = z.object({
  /** TDAI data directory; default: ~/.memory-tencentdb/memory-tdai. */
  dataDir: z.string().default(""),
  /** LLM used for L1/L2/L3 extraction (OpenAI-compatible). Falls back to TDAI_LLM_* env. */
  llm: z.object({
    baseUrl: z.string().default(""),
    apiKey: z.string().default("").role("secret"),
    model: z.string().default(""),
    maxTokens: z.number().default(4096),
    timeoutMs: z.number().default(120000),
    /** Send a stable session-id header on LLM requests. OpenCode Go and other
     *  gateways require `x-opencode-session` on every request; missing it may
     *  error after 2026-09-06. Value: `sessionId` below, else a persistent
     *  per-instance random id stored under the data dir. */
    sendSessionHeader: z.boolean().default(true),
    /** Header name carrying the session id. */
    sessionHeaderName: z.string().default("x-opencode-session"),
    /** Fixed session id for LLM requests; empty = persistent auto id. */
    sessionId: z.string().default(""),
  }).default({}),
  /** Embedding endpoint (OpenAI-compatible /v1/embeddings). */
  embedding: z.object({
    baseUrl: z.string().default("http://127.0.0.1:8088/v1"),
    apiKey: z.string().default("").role("secret"),
    model: z.string().default("Qwen3-Embedding-0.6B"),
    dimensions: z.number().default(1024),
    sendDimensions: z.boolean().default(false),
  }).default({}),
  /** Capture conversations into L0. */
  captureEnabled: z.boolean().default(true),
  /** L1 extraction pipeline (facts from conversations). */
  extraction: z.object({
    enabled: z.boolean().default(true),
    /** Conflict detection before storing; extra LLM call, disable if flaky.
     *  Off by default: dedup LLM output parsing is flaky (README matches). */
    enableDedup: z.boolean().default(false),
  }).default({}),
  /** Recall injection settings. */
  recall: z.object({
    enabled: z.boolean().default(true),
    maxResults: z.number().default(5),
    scoreThreshold: z.number().default(0.3),
    timeoutMs: z.number().default(3000),
  }).default({}),
  /** Register the two search tools. */
  toolsEnabled: z.boolean().default(true),
  /** Isolate memory per superagent (`<dataDir>/agents/<id>/`). Off: one shared
   *  store at `<dataDir>`, the pre-fork layout, for rollback. */
  isolatePerAgent: z.boolean().default(true),
}).volatile();

/**
 * Whether a derived message is real human input.
 *
 * A `"user"` role alone is not enough: DSH injects synthetic user-role
 * context (system reminders, runtime context, skill catalogs, goal rounds,
 * tool results, …) that must never be treated as user input. Real input is
 * distinguished by `message.source.kind === "user"` (see dsh-llm Message
 * types). Messages without a `source` (older harnesses) are treated as real
 * input to stay compatible.
 */
function isRealUserMessage(m) {
  return m?.role === "user" && (m.source == null || m.source.kind === "user");
}

/** Extract plain text from a dsh message content (block array or string). */
function extractText(content) {
  if (typeof content === "string") return content.trim();
  if (!Array.isArray(content)) return "";
  return content
    .filter((b) => b && b.type === "text" && typeof b.text === "string")
    .map((b) => b.text)
    .join("\n")
    .trim();
}

/**
 * Resolve the config value handed to `apply`.
 *
 * The row schema ends in `.volatile()` (hot-reloadable config). Config
 * validation runs through the standard-schema path, which returns the
 * validated object wrapped in a cosmokit `Volatile`: a frozen `{ get() }`
 * reference whose OWN properties are always `undefined`. Reading
 * `config.toolsEnabled` off it can therefore never be true — the tools guard
 * did exactly that and silently stopped registering the search tools in
 * v0.3.4 (issue #3). Read config through this helper only.
 *
 * The wrapper is a live reference (`updateVolatile` swaps its inner value), so
 * calling this at use time — not once at startup — sees volatile edits.
 */
function runtimeConfigOf(config) {
  return typeof config?.get === "function" ? config.get() : config;
}

function apply(ctx, config) {
  // ── build-once state (rebuildable) ───────────────────────────────────────
  // The TDAI configuration is built once from the resolved row config: the
  // composition entry as base with the Plugins-page values merged in by the host
  // (settings.yaml is no longer a config source since v0.4.0 — see client.js
  // `configForms`). Cores are NOT built here: each namespace gets its own core,
  // created on first use, so the build is deferred past the 0ms window and web
  // boots are never blocked on a namespace's stores and embedding client.
  let tdaiConfig = null;
  let dataDir = "";
  let builtOnce = false;
  /** Whether the deferred build finished; cores are refused before that. */
  let ready = false;
  /** Isolation mode the current build bound its cores to; a config edit applies on reload. */
  let isolated = true;

  /** turn id of the last turn/end per session (capture trigger). */
  const lastTurnEnd = new Map();
  /** turn ids already captured per session (dedup across flushes). */
  const capturedTurns = new Map();
  /** turn/start timestamp per session (L0 capture cursor floor). */
  const turnStarts = new Map();
  /** namespace per session key seen this process (final L1 flush on teardown). */
  const seenSessions = new Map();
  /** recall cache per session: same user text within TTL reuses the result. */
  const recallCache = createRecallCache();

  // One-shot mode (dsh --profile headless): the process exits right after
  // flush, so L1 must finish inside the flush listener. In web mode the
  // long-lived process runs the pipeline in the background instead.
  const isOneShot = process.argv.some((arg) => arg === "headless");

  // Verbose tdai-internal logging goes to the console only when explicitly
  // enabled; routine diagnostics use the dsh logger.
  const verbose = !!process.env.DSH_TDAI_DEBUG;
  const log = (level, m) => {
    if (verbose) console.error(`[tdai-memory] ${m}`);
    else if (level === "warn") ctx.logger.warn(`[tdai-memory] ${m}`);
    else if (level === "error") ctx.logger.error(`[tdai-memory] ${m}`);
  };
  const logger = {
    debug: (m) => log("debug", m),
    info: (m) => log("info", m),
    warn: (m) => log("warn", m),
    error: (m) => log("error", m),
  };
  // Store lifecycle lines are always reported (not verbose-gated): an operator
  // must be able to tell which namespace got which store, and where it lives.
  const storeLog = (level, m) => {
    const text = `[tdai-memory] ${m}`;
    if (level === "warn") ctx.logger.warn(text);
    else if (level === "error") ctx.logger.error(text);
    else ctx.logger.info(text);
  };

  // ── per-namespace cores ──────────────────────────────────────────────────
  // One core (and therefore one store) per memory namespace; see namespaces.js
  // for the rule and core-registry.js for the lifecycle.
  const cores = createCoreRegistry({ create: createCore, log: storeLog });

  /** Namespace a Session id belongs to, as bound by the current build. */
  function namespaceFor(sessionId) {
    return isolated ? namespaceOfSession(sessionId) : SHARED_NAMESPACE;
  }

  /** Build the core of one namespace, bound to that namespace's store dir. */
  async function createCore(namespace) {
    if (!tdaiConfig || !dataDir) {
      throw new Error("tdai-memory is still initializing; retry this call in a moment");
    }
    const storeDir = storeDirForNamespace(dataDir, namespace);
    const core = await createTdaiCore({ config: tdaiConfig, dataDir: storeDir, logger });
    const key = tdaiConfig.llm.apiKey || "";
    storeLog("info", `store ready: namespace=${namespace} dataDir=${storeDir} llm=${tdaiConfig.llm.model} apiKey=${key ? `${key.slice(0, 6)}…` : "<empty>"} embedding=${tdaiConfig.embedding.model}`);
    return core;
  }

  /** The caller's core, or a clear error while the first build is in flight. */
  async function requireCore(sessionId) {
    const namespace = namespaceFor(sessionId);
    if (!ready) throw new Error("tdai-memory is still initializing; retry this call in a moment");
    return cores.get(namespace);
  }

  /**
   * `scope: "all"`: search every store that already exists and merge by score.
   *
   * The namespaces come from `agents/` directories that already hold a
   * `vectors.db`, so this never creates a store. Each one is opened through the
   * same registry an ordinary search uses, four at a time, so a deployment with
   * many specialists does not open every SQLite database at once. A failing
   * store is skipped and counted, never fatal. One info line reports the store
   * count; there is no per-store logging.
   *
   * @param kind `"memory"` (L1) or `"conversation"` (L0).
   */
  async function searchAllStores({ kind, query, limit }) {
    if (!ready) throw new Error("tdai-memory is still initializing; retry this call in a moment");
    const namespaces = existingNamespaces(dataDir);
    const search = async (namespace) => {
      const core = await cores.get(namespace);
      return kind === "memory"
        ? searchMemoriesIn(core, { query, limit })
        : searchConversationsIn(core, { query, limit });
    };
    const found = await searchStores({ namespaces, search, limit, log: storeLog });
    storeLog("info", `scope=all search (${kind}): stores=${found.storesSearched} failed=${found.storesFailed}`);
    return found;
  }

  // ── configuration build (rebuildable) ────────────────────────────────────
  async function build(cfg) {
    if (cfg?.llm?.apiKey) {
      log("debug", `build: using settings config (apiKey=${cfg.llm.apiKey.slice(0, 6)}…)`);
    }
    // A rebuild replaces every store binding: stop serving the old config, then
    // tear down each namespace's core (the next use rebuilds it lazily).
    ready = false;
    await cores.destroyAll();
    dataDir = cfg.dataDir || join(os.homedir(), ".memory-tencentdb", "memory-tdai");
    const nextConfig = parseConfig({
      timezone: "system",
      storeBackend: "sqlite",
      capture: { enabled: cfg.captureEnabled },
      extraction: { enabled: cfg.extraction.enabled, enableDedup: cfg.extraction.enableDedup },
      recall: { ...cfg.recall },
      embedding: {
        enabled: true,
        provider: "openai",
        baseUrl: cfg.embedding.baseUrl,
        apiKey: cfg.embedding.apiKey,
        model: cfg.embedding.model,
        dimensions: cfg.embedding.dimensions,
        sendDimensions: cfg.embedding.sendDimensions,
        timeoutMs: 10000,
      },
      llm: {
        enabled: true,
        baseUrl: cfg.llm.baseUrl || process.env.TDAI_LLM_BASE_URL || "",
        apiKey: cfg.llm.apiKey || process.env.TDAI_LLM_API_KEY || "",
        model: cfg.llm.model || process.env.TDAI_LLM_MODEL || "deepseek-v4-flash",
        maxTokens: cfg.llm.maxTokens,
        timeoutMs: cfg.llm.timeoutMs,
        sendSessionHeader: cfg.llm.sendSessionHeader,
        sessionHeaderName: cfg.llm.sessionHeaderName,
        sessionId: cfg.llm.sessionId,
      },
    });
    tdaiConfig = nextConfig;
    recallCache.clear();
    isolated = cfg.isolatePerAgent !== false;
    if (!isolated) {
      storeLog("warn", "per-agent memory isolation disabled (isolatePerAgent: false); every Session shares the legacy store");
    } else {
      // The pre-fork store becomes `_shared`; a specialist never adopts it.
      await migrateLegacyStore(dataDir, storeLog).catch((error) => {
        storeLog("warn", `legacy store migration failed: ${String(error)}; continuing with the existing layout`);
      });
      storeLog("info", `per-agent memory isolation enabled; one store per namespace under ${agentsRoot(dataDir)}/`);
    }
    ready = true;
    const key = nextConfig.llm.apiKey || "";
    storeLog("info", `configured (dataDir=${dataDir}, llm=${nextConfig.llm.model}, apiKey=${key ? `${key.slice(0, 6)}…` : "<empty>"}, embedding=${nextConfig.embedding.model})`);
  }

  // ── capture: triggered on session/flush (awaitable; runs before process
  //    exit in headless, and at every request boundary in web) ─────────────
  ctx.on("session/event", (session, event) => {
    if (event.type === "turn/start") {
      turnStarts.set(session.id, event.time);
    } else if (event.type === "turn/end") {
      lastTurnEnd.set(session.id, event.data.turn);
    }
  });

  ctx.on("session/flush", async (session) => {
    try {
      const turnId = lastTurnEnd.get(session.id);
      if (turnId === undefined || capturedTurns.get(session.id) === turnId) return;
      capturedTurns.set(session.id, turnId);
      const namespace = namespaceFor(session.id);
      seenSessions.set(session.id, namespace);
      const startedAt = turnStarts.get(session.id) ?? Date.now();
      await captureTurn(session, startedAt, namespace);
      if (isOneShot) {
        // Run pending L1 extraction to completion before the process exits.
        const core = await cores.get(namespace);
        await core.handleSessionEnd(session.id).catch((error) => {
          ctx.logger.warn(`[tdai-memory] L1 flush failed for namespace ${namespace}: ${String(error)}`);
        });
      }
    } catch (error) {
      ctx.logger.warn(`[tdai-memory] capture failed: ${String(error)}`);
    }
  });

  async function captureTurn(session, startedAt, namespace) {
    if (!tdaiConfig?.capture.enabled) return;
    const derived = session.deriveMessages();
    // Start from the last REAL user message. DSH injects synthetic user-role
    // context (system reminders, runtime context, skill catalogs, goal
    // rounds, …) whose `source.kind` is not "user"; those must not pollute
    // L0 memory (issue #1).
    const lastUserIdx = derived.findLastIndex(isRealUserMessage);
    if (lastUserIdx < 0) return;
    const messages = derived
      .slice(lastUserIdx)
      .map((m) => {
        // Keep assistant replies and real user input only; drop synthetic
        // user-role messages (plugin context, tool results, …) injected
        // after the last real user message.
        if (m.role !== "assistant" && !isRealUserMessage(m)) return null;
        const text = extractText(m.content);
        if (!text) return null;
        return {
          id: m.id ?? `msg_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
          role: m.role === "assistant" ? "assistant" : "user",
          content: text,
          timestamp: Date.now(),
        };
      })
      .filter(Boolean);
    if (messages.length === 0) return;
    const lastUser = [...messages].reverse().find((m) => m.role === "user");
    // Capture into the caller's namespace only.
    const core = await cores.get(namespace);
    const result = await core.handleTurnCommitted({
      userText: lastUser?.content ?? "",
      assistantText: "",
      messages,
      sessionKey: session.id,
      startedAt,
    });
    ctx.logger.debug(`[tdai-memory] captured turn in namespace ${namespace}: l0=${result.l0RecordedCount} notified=${result.schedulerNotified} vectors=${result.l0VectorsWritten}`);
  }

  // ── recall injection ────────────────────────────────────────────────────
  // The prompt assembly runs inside the agent's own context (scope = agent),
  // so the waterfall listener must be registered on `agent.ctx` — root-level
  // listeners never see agent-scoped assemblies. Agents appear right after
  // their session is announced, so defer one tick and attach there.
  ctx.on("session/created", (session) => {
    setTimeout(() => {
      try {
        const agents = ctx.get("agents");
        const agent = agents?.get?.(session.id);
        if (!agent?.ctx) return;
        const namespace = namespaceFor(session.id);
        agent.ctx.on("system-prompt/assemble", async (assembly, context) => {
          try {
            if (!tdaiConfig?.recall.enabled) return assembly;
            const lastUser = [...session.deriveMessages()].reverse().find(isRealUserMessage);
            if (!lastUser) return assembly;
            const text = extractText(lastUser.content);
            if (!text) return assembly;
            const cached = recallCache.get(session.id, text);
            if (cached !== undefined) {
              return injectRecall(assembly, cached);
            }
            // Recall from the caller's namespace only.
            const recallCore = await cores.get(namespace);
            const result = await recallWithTimeout(
              () => recallCore.handleBeforeRecall(text, session.id), tdaiConfig.recall.timeoutMs + 1000,
            );
            // Do not cache a result computed against a core that a rebuild replaced.
            if (cores.peek(namespace) === recallCore) recallCache.set(session.id, text, result);
            return injectRecall(assembly, result ?? {});
          } catch (error) {
            ctx.logger.warn(`[tdai-memory] recall failed for namespace ${namespace}: ${String(error)}`);
            return assembly;
          }
        });
      } catch (error) {
        ctx.logger.warn(`[tdai-memory] recall attach failed: ${String(error)}`);
      }
    }, 0);
  });

  function injectRecall(assembly, result) {
    const extras = [];
    if (result.prependContext) extras.push({ name: "tdai:recall", order: 1000, text: result.prependContext });
    if (result.appendSystemContext) extras.push({ name: "tdai:profile", order: 1001, text: result.appendSystemContext });
    if (extras.length === 0) return assembly;
    return { ...assembly, contexts: [...assembly.contexts, ...extras] };
  }

  // ── tools ────────────────────────────────────────────────────────────────
  // `toolsEnabled` defaults to true (schema `.default(true)`), so only an
  // explicit `false` turns the two search tools off. Read through
  // `runtimeConfigOf` — the volatile row config has no plain properties (#3).
  let toolsRegistered = false;
  let toolsDeferred = false;
  let toolsDisposers = [];

  function registerTools(tools) {
    if (toolsRegistered) return;
    if (typeof tools?.register !== "function") {
      ctx.logger.warn("[tdai-memory] tools service does not expose register(); search tools stay unavailable");
      return;
    }
    toolsRegistered = true;
    toolsDisposers = [
      tools.register(defineTool({
        name: "tdai_memory_search",
        description:
          "Search structured long-term memories (facts, preferences, and experiences extracted from past conversations). " +
          "Use this to recall what the user told you or what happened in earlier sessions. " +
          "By default only this Session's own memory is searched; pass scope: \"all\" to search every agent's memory, only when the caller explicitly asks for the whole team's memory; " +
          "each result is then labelled with the namespace (agent) it came from.",
        parameters: {
          query: { type: "string", required: true, description: "The memory to search for." },
          limit: { type: "integer", description: "Maximum results (default 5)." },
          scope: {
            type: "string",
            enum: ["own", "all"],
            default: "own",
            description: "own (default): only this Session's store. all: every agent's store, merged by score and labelled with its namespace; use it only on an explicit request to search the whole team.",
          },
        },
        output: {
          schema: { type: "string" },
          render: (_args, value) => [{ type: "text", text: value }],
        },
        // The calling Session decides the namespace for `scope: "own"`: an
        // ordinary tool never searches another superagent's memory. Only an
        // explicit `scope: "all"` crosses store boundaries, read-only.
        async execute(args, exec) {
          const limit = args.limit ?? 5;
          if (scopeOf(args.scope) === "own") {
            const core = await requireCore(exec?.agent?.session?.id);
            const result = await core.searchMemories({ query: args.query, limit });
            return result.text;
          }
          return formatGlobalResults("memory", await searchAllStores({ kind: "memory", query: args.query, limit }));
        },
      })),
      tools.register(defineTool({
        name: "tdai_conversation_search",
        description:
          "Search raw past conversation logs (L0) by keyword. Use this to look up exact quotes or details " +
          "that structured memory search does not cover. " +
          "By default only this Session's own memory is searched; pass scope: \"all\" to search every agent's logs, only when the caller explicitly asks for the whole team's memory; " +
          "each result is then labelled with the namespace (agent) it came from.",
        parameters: {
          query: { type: "string", required: true, description: "Text to find in past conversations." },
          limit: { type: "integer", description: "Maximum results (default 5)." },
          scope: {
            type: "string",
            enum: ["own", "all"],
            default: "own",
            description: "own (default): only this Session's store. all: every agent's store, merged by score and labelled with its namespace; use it only on an explicit request to search the whole team.",
          },
        },
        output: {
          schema: { type: "string" },
          render: (_args, value) => [{ type: "text", text: value }],
        },
        async execute(args, exec) {
          const limit = args.limit ?? 5;
          if (scopeOf(args.scope) === "own") {
            const core = await requireCore(exec?.agent?.session?.id);
            const result = await core.searchConversations({ query: args.query, limit });
            return result.text;
          }
          return formatGlobalResults("conversation", await searchAllStores({ kind: "conversation", query: args.query, limit }));
        },
      })),
    ];
    ctx.logger.info("[tdai-memory] tools registered: tdai_memory_search, tdai_conversation_search");
  }

  function unregisterTools() {
    for (const dispose of toolsDisposers.splice(0)) {
      try {
        dispose();
      } catch (error) {
        ctx.logger.warn(`[tdai-memory] tool dispose failed: ${String(error)}`);
      }
    }
    toolsRegistered = false;
    ctx.logger.info("[tdai-memory] tools unregistered (toolsEnabled=false)");
  }

  /** Align tool registration with the live `toolsEnabled` value. */
  function syncTools() {
    if (runtimeConfigOf(config)?.toolsEnabled === false) {
      if (toolsRegistered) unregisterTools();
      return;
    }
    if (toolsRegistered || toolsDeferred) return;
    // `tools` is in this plugin's `inject`, so the service is normally live
    // here; `ctx.inject` is the fallback for hosts that mount it later. The old
    // one-shot `ctx.tools` property read registered nothing and said nothing.
    const tools = ctx.tools ?? ctx.get?.("tools");
    if (tools === undefined) {
      toolsDeferred = true;
      ctx.logger.warn("[tdai-memory] tools service not ready; deferring search-tool registration");
      ctx.inject(["tools"], (toolCtx) => {
        toolsDeferred = false;
        const deferred = toolCtx.tools ?? toolCtx.get?.("tools");
        if (deferred === undefined) {
          ctx.logger.warn("[tdai-memory] tools service still unavailable; search tools stay unavailable");
          return;
        }
        registerTools(deferred);
      });
      return;
    }
    registerTools(tools);
  }

  // `toolsEnabled` is a volatile config path, so flipping it (Plugins page)
  // updates the running fiber in place instead of remounting this plugin: the
  // loader reports that as `loader/volatile-update`, and this keeps the
  // registration in sync with the new value.
  ctx.on("loader/volatile-update", () => {
    try {
      syncTools();
    } catch (error) {
      ctx.logger.warn(`[tdai-memory] tool sync failed: ${String(error)}`);
    }
  });

  syncTools();

  // ── configuration changes ─────────────────────────────────────────────────
  // Configuration lives in the Plugins page (client.js → configForms), i.e. in
  // this row's own config. Because the row schema is `.volatile()`, an edit is
  // applied to the running fiber in place — the loader reports it as
  // `loader/volatile-update` (the tools above re-sync on it) — while the TDAI
  // configuration and the per-namespace cores are built at startup, so an edit
  // that must reach them needs a plugin reload. Legacy settings documents are
  // only reported here.
  ctx.on("settings/document-updated", (id) => {
    if (id === NS) ctx.logger.warn("[tdai-memory] settings updated; restart to apply (the TDAI configuration is built at startup)");
  });

  // Deferred first build (see the note at the top of apply).
  setTimeout(() => {
    if (!builtOnce) {
      builtOnce = true;
      void build(runtimeConfigOf(config)).catch((error) => {
        storeLog("error", `initialization failed: ${String(error)}`);
      });
    }
  }, 500);

  // ── lifecycle ────────────────────────────────────────────────────────────
  ctx.effect(() => {
    return async () => {
      ready = false;
      // Final flush: run pending L1 extraction for every session seen this
      // process and wait for it to finish (headless exits right after the
      // tree disposes, so this is what makes extraction complete in one-shot
      // runs). Unknown keys are tolerated as no-ops.
      for (const [sessionKey, namespace] of seenSessions) {
        await cores.peek(namespace)?.handleSessionEnd(sessionKey).catch((error) => {
          ctx.logger.warn(`[tdai-memory] final L1 flush failed for ${sessionKey} in namespace ${namespace}: ${String(error)}`);
        });
      }
      // Destroy every core: a plugin teardown must not leak a store.
      await cores.dispose();
    };
  }, "tdai-memory.cleanup()");
}

export { Config, apply, inject, name };
