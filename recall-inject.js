/**
 * tdai-recall-inject — agent-plane recall injection row for dsh-tdai-memory.
 *
 * Mounted INSIDE an agent preset (agent.cordis.yml), this row listens on the
 * `system-prompt/assemble` waterfall in the preset's scope, so it runs for
 * every assembly of every agent joined to that preset (agent -> preset scope
 * chain). It asks the `tdaiMemory` service (provided by the root-level
 * dsh-tdai-memory plugin) for relevant long-term memories and appends them
 * as dynamic context sections (user-role snapshots):
 *
 *   - tdai:recall  — relevant L1 memories for the current user message
 *   - tdai:profile — stable persona / scene navigation context
 *
 * Both are stabilized by the shared helper in `recall-runtime.js`: the profile
 * lives in `assembly.sections` (stable, cacheable) and recall items in
 * `assembly.contexts` are canonically sorted and deduplicated against the
 * surviving `runtime-context` snapshots so DSH does not append duplicate
 * full-context messages to the conversation.
 *
 * The recall call is bounded by this row's `timeoutMs`; failures degrade to no
 * new injection (sticky profile / previous recall text are preserved) and
 * never break the assembly.
 */
import z from "@deepseek-ai/schemastery";
import {
  createRecallCache, createRecallInjector, DEFAULT_RECALL_CACHE_TTL_MS,
  isRealUserMessage, recallWithTimeout,
} from "./recall-runtime.js";

/** Cordis plugin name. */
const name = "tdai-recall-inject";
/** Services consumed: the prompt registry and the memory core service. */
const inject = ["systemPrompt", "tdaiMemory"];

/** Runtime schema for the recall-inject row. */
const Config = z.object({
  /** Skip recall when the user message is shorter than this. */
  minUserTextChars: z.number().default(1),
  /** Per-session cache TTL for identical user text (ms). Default: 10 minutes. */
  cacheTtlMs: z.number().default(DEFAULT_RECALL_CACHE_TTL_MS),
  /** Assembly deadline even when the memory service does not settle. */
  timeoutMs: z.number().default(4000),
});

function apply(ctx, config) {
  const cache = createRecallCache(config.cacheTtlMs ?? DEFAULT_RECALL_CACHE_TTL_MS);
  const injector = createRecallInjector();

  ctx.on("system-prompt/assemble", async (assembly, context) => {
    // Hoisted so the catch path can still stabilize an existing session.
    const session = context?.agent?.session;
    try {
      const agent = context?.agent;
      if (!agent) return assembly;
      if (!session) return assembly;
      // Only real user input (human messages or dsh-superagent relays) triggers
      // recall. DSH injects synthetic user-role context (time/runtime context,
      // skill catalogs, tool jobs, dsh-superagent notices, …) that would
      // pollute the prompt with irrelevant memories (issue #1).
      const lastUser = [...session.deriveMessages()]
        .reverse()
        .find(isRealUserMessage);
      if (!lastUser) return assembly;
      const text = extractText(lastUser.content);
      if (!text || text.length < config.minUserTextChars) return assembly;

      const cached = cache.get(session.id, text);
      if (cached !== undefined) {
        return injector.inject(assembly, session, cached);
      }
      const result = await recallWithTimeout(
        () => ctx.tdaiMemory.handleBeforeRecall(text, session.id), config.timeoutMs,
      );
      cache.set(session.id, text, result);
      return injector.inject(assembly, session, result ?? {});
    } catch {
      // A thrown error must degrade exactly like a timeout/null result: keep
      // the sticky tdai:profile and last tdai:recall text so DSH's prompt and
      // runtime-context projections do not flap. Guard the secondary call so
      // a broken session can never break the assembly waterfall.
      try {
        return injector.inject(assembly, session, {});
      } catch {
        return assembly;
      }
    }
  });
}

function extractText(content) {
  if (typeof content === "string") return content.trim();
  if (!Array.isArray(content)) return "";
  return content
    .filter((b) => b && b.type === "text" && typeof b.text === "string")
    .map((b) => b.text)
    .join("\n")
    .trim();
}

export { Config, apply, inject, name };
