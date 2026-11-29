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
