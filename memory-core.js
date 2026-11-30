/**
 * Build one TdaiCore bound to a single store directory (fork addition).
 *
 * The core derives every store path (vectors.db, .metadata, conversations,
 * session-id, …) from its host adapter's data dir, so the directory *is* the
 * per-namespace boundary. index.js hands each namespace its own directory and
 * gets its own core; nothing else distinguishes one namespace's memory from
 * another's.
 */
import { TdaiCore } from "./vendor/tdai/core/tdai-core.js";
import { StandaloneHostAdapter } from "./vendor/tdai/adapters/standalone/host-adapter.js";
import { executeMemorySearch } from "./vendor/tdai/core/tools/memory-search.js";
import { executeConversationSearch } from "./vendor/tdai/core/tools/conversation-search.js";

/**
 * @param config  Parsed TDAI config (see `parseConfig` in vendor/tdai/config.js).
 * @param dataDir Store directory of the namespace.
 * @param logger  Logger handed to the adapter.
 * @returns the initialized core.
 */
export async function createTdaiCore({ config, dataDir, logger }) {
  const hostAdapter = new StandaloneHostAdapter({
    dataDir,
    llmConfig: {
      baseUrl: config.llm.baseUrl,
      apiKey: config.llm.apiKey,
      model: config.llm.model,
      maxTokens: config.llm.maxTokens,
      timeoutMs: config.llm.timeoutMs,
      sendSessionHeader: config.llm.sendSessionHeader,
      sessionHeaderName: config.llm.sessionHeaderName,
      sessionId: config.llm.sessionId,
      dataDir,
    },
    logger,
    defaultUserId: "dsh-user",
    platform: "dsh",
  });
  const core = new TdaiCore({ hostAdapter, config, instanceId: "dsh" });
  await core.initialize();
  return core;
}

/**
 * One core's L1 memory search, keeping the structured hits (fork addition).
 *
 * `core.searchMemories()` renders its text and drops the structured results, so
 * a cross-store merge could not compare scores. This runs the same vendored
 * search against the core's own store and returns the hits plus the strategy,
 * exactly what that method renders from.
 *
 * @param core     A core created by {@link createTdaiCore}.
 * @param params   `{ query, limit, type?, scene? }`, as the memory search tool takes them.
 */
export async function searchMemoriesIn(core, { query, limit, type, scene }) {
  // Stores initialize asynchronously; a search must not race that.
  await core.storeReady?.catch(() => {});
  return executeMemorySearch({
    query,
    limit,
    type,
    scene,
    vectorStore: core.vectorStore,
    embeddingService: core.embeddingService,
    logger: core.logger,
  });
}

/**
 * One core's L0 conversation search, keeping the structured hits (fork addition).
 * The counterpart of {@link searchMemoriesIn} for raw conversations.
 */
export async function searchConversationsIn(core, { query, limit, sessionKey }) {
  await core.storeReady?.catch(() => {});
  return executeConversationSearch({
    query,
    limit,
    sessionKey,
    vectorStore: core.vectorStore,
    embeddingService: core.embeddingService,
    logger: core.logger,
  });
}
