/**
 * Internal error-recovery and transient-retry prompts that `dsh-superagent`
 * delivers through `mode: "queue" | "steer"` (and therefore with
 * `source: { kind: "dsh-superagent", form: "relay" }`), but that are NOT real
 * user/team input and must never pollute L0/L1 memory or trigger auto-recall.
 */
const SUPERAGENT_INTERNAL_RELAY_PREFIXES = [
  "Your previous turn stopped because you attempted to call",
  "Your last turn failed for a passing reason",
];

/** Extract trimmed plain text from a DSH message content (string or text blocks). */
function extractPlainText(content) {
  if (typeof content === "string") return content.trim();
  if (!Array.isArray(content)) return "";
  return content
    .filter((b) => b && b.type === "text" && typeof b.text === "string")
    .map((b) => b.text)
    .join("\n")
    .trim();
}

/**
 * Whether a derived message is real user-initiated input (a human message or
 * a dsh-superagent team/group relay).
 *
 * A `"user"` role alone is not enough: DSH injects synthetic user-role
 * context (`time-context`, `runtime-context`, `skill-catalog`, `tool-jobs`,
 * `1agents-acp`, `compaction`, `system`, background notices, …) that must
 * never pollute L0 capture or trigger auto-recall (issue #1).
 *
 * Real input is accepted when `m?.role === "user"` and:
 * - `m.source == null` (older harnesses without `source` metadata), OR
 * - `m.source.kind === "user"` (direct human input; see dsh-llm Message types), OR
 * - `m.source.kind === "dsh-superagent" && m.source.form === "relay"` (strict
 *   whitelist for team/group relays waking a specialist, rejecting omitted or
 *   unknown forms and `form: "notice"` fail-closed), EXCEPT internal
 *   error-recovery / transient-retry prompts carried on the same relay channel.
 */
export function isRealUserMessage(m) {
  if (m?.role !== "user") return false;
  if (m.source == null) return true;
  if (m.source.kind === "user") return true;
  if (m.source.kind !== "dsh-superagent" || m.source.form !== "relay") return false;
  const text = extractPlainText(m.content);
  return !SUPERAGENT_INTERNAL_RELAY_PREFIXES.some((prefix) => text.startsWith(prefix));
}

/** Bound recall latency without leaving a timer behind after a fast result.
 * The underlying operation may continue; late failures remain handled. */
export async function recallWithTimeout(operation, timeoutMs = 4000) {
  const delay = Number.isFinite(timeoutMs) && timeoutMs > 0 ? timeoutMs : 4000;
  let timer;
  try {
    return await Promise.race([
      Promise.resolve().then(operation),
      new Promise(resolve => { timer = setTimeout(() => resolve(null), delay); }),
    ]);
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/** Expiring, capacity-limited per-session cache for long-running hosts. */
export function createRecallCache(ttlMs = 30_000, capacity = 128, now = Date.now) {
  const entries = new Map();
  function prune() {
    const time = now();
    for (const [key, entry] of entries) {
      if (time - entry.ts >= ttlMs) entries.delete(key);
    }
  }
  return {
    get(sessionId, text) {
      prune();
      const entry = entries.get(sessionId);
      return entry?.text === text ? entry.result : undefined;
    },
    set(sessionId, text, result) {
      prune();
      if (ttlMs <= 0 || capacity <= 0 || result == null) return;
      entries.delete(sessionId);
      entries.set(sessionId, { text, result, ts: now() });
      while (entries.size > capacity) entries.delete(entries.keys().next().value);
    },
    clear() { entries.clear(); },
  };
}
