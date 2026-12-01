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

/**
 * Default recall cache TTL: 10 minutes.
 *
 * A multi-step tool turn can take far longer than 30s; re-querying recall for
 * the same user message mid-turn produced non-deterministic orderings and
 * duplicate `runtime-context` snapshots. The value stays configurable both as
 * `createRecallCache(ttlMs)` and as the plugin's `cacheTtlMs` config.
 */
export const DEFAULT_RECALL_CACHE_TTL_MS = 10 * 60_000;

/** Expiring, capacity-limited per-session cache for long-running hosts. */
export function createRecallCache(ttlMs = DEFAULT_RECALL_CACHE_TTL_MS, capacity = 128, now = Date.now) {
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

// ── deterministic recall canonicalization ───────────────────────────────────
// `RuntimeContextProjection.project()` compares the full `assembly.contexts`
// array with `deepEqualJson`. Reordering the same four memories therefore
// appends another 4.5KB full snapshot into conversation history. Canonicalize
// the bullet items so an identical set of memories is always byte-identical.

const RELEVANT_MEMORIES_OPEN = "<relevant-memories>";
const RELEVANT_MEMORIES_CLOSE = "</relevant-memories>";
/** A bullet line: "- item" (leading/trailing whitespace tolerated). */
const BULLET_LINE = /^\s*-\s+(.*?)\s*$/;
/** Sentinel separating opaque (non-bullet) recall from real memory items. */
const OPAQUE_ITEM_PREFIX = "\u0000tdai:opaque\u0000";

/** Unicode code-point comparison — never `localeCompare` (LC_ALL sensitive). */
function compareCodePoints(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function dedupSort(items) {
  const unique = new Set();
  for (const item of items) {
    const trimmed = item.trim();
    if (trimmed) unique.add(trimmed);
  }
  return [...unique].sort(compareCodePoints);
}

function rebuildRelevantMemories(prefix, suffix, items) {
  return `${prefix}${items.map((item) => `- ${item}`).join("\n")}${suffix}`;
}

/**
 * Canonicalize a TDAI `prependContext` into a stable payload.
 *
 * Returns `null` for empty input. For `<relevant-memories>` blocks the header,
 * wrapper and any surrounding text are preserved verbatim while the bullet
 * items are trimmed, deduplicated and sorted by Unicode code point. Arbitrary
 * custom text (tests, other hosts) is kept cleanly as one "opaque" item and is
 * never wrapped or otherwise mutated.
 */
function canonicalizeRecall(prependContext) {
  if (typeof prependContext !== "string" || prependContext.trim() === "") return null;
  const open = prependContext.indexOf(RELEVANT_MEMORIES_OPEN);
  const close = open < 0 ? -1 : prependContext.indexOf(RELEVANT_MEMORIES_CLOSE, open + RELEVANT_MEMORIES_OPEN.length);
  if (open < 0 || close < 0) return opaquePayload(prependContext);

  const inner = prependContext.slice(open + RELEVANT_MEMORIES_OPEN.length, close);
  const lines = inner.split(/\r?\n/);
  const firstBullet = lines.findIndex((line) => BULLET_LINE.test(line));
  if (firstBullet < 0) return opaquePayload(prependContext);

  const items = [];
  let lastBullet = -1;
  for (let i = firstBullet; i < lines.length; i += 1) {
    const match = BULLET_LINE.exec(lines[i]);
    if (match) {
      items.push(match[1]);
      lastBullet = i;
    }
  }
  const uniqueItems = dedupSort(items);
  if (uniqueItems.length === 0) return opaquePayload(prependContext);

  // Slice the ORIGINAL text rather than re-joining lines: an empty header line
  // (the blank line TDAI puts before the bullets) must survive byte-for-byte.
  const rawBefore = (count) => lines.slice(0, count).reduce((n, line) => n + line.length + 1, 0);
  const headerRaw = inner.slice(0, rawBefore(firstBullet));
  // Start after the last bullet's whole LINE (including its own whitespace),
  // so the newline before `</relevant-memories>` stays part of the preserved
  // tail while varying indentation/spacing never changes the canonical text.
  const trailingRaw = inner.slice(rawBefore(lastBullet) + lines[lastBullet].length);
  const prefix = `${prependContext.slice(0, open)}${RELEVANT_MEMORIES_OPEN}${headerRaw}`;
  const suffix = `${trailingRaw}${RELEVANT_MEMORIES_CLOSE}${prependContext.slice(close + RELEVANT_MEMORIES_CLOSE.length)}`;
  return {
    opaque: false,
    items: uniqueItems,
    prefix,
    suffix,
    text: rebuildRelevantMemories(prefix, suffix, uniqueItems),
  };
}

function opaquePayload(text) {
  const trimmed = text.trim();
  return { opaque: true, items: [trimmed], prefix: "", suffix: "", text: trimmed };
}

function itemKey(opaque, item) {
  return opaque ? `${OPAQUE_ITEM_PREFIX}${item}` : item;
}

/** All item keys contained in an already-delivered recall section's text. */
function keysFromRecallText(text) {
  const payload = canonicalizeRecall(text);
  if (!payload) return new Set();
  return new Set(payload.items.map((item) => itemKey(payload.opaque, item)));
}

/**
 * Derive already-seen recall items and the last delivered recall text from the
 * surviving `runtime-context` snapshots on the current DSH message surface.
 *
 * This is the authoritative restart/compaction source: DSH itself removes old
 * snapshots during compaction, so the surface naturally resets the dedup set.
 */
function surfaceFromSession(session) {
  const messages = typeof session?.deriveMessages === "function" ? session.deriveMessages() : null;
  const result = { found: false, previousRecallText: "", seenItems: new Set() };
  if (!Array.isArray(messages)) return result;
  for (const message of messages) {
    if (message?.role !== "user" || message?.source?.kind !== "runtime-context") continue;
    const sections = message.source.sections;
    if (!Array.isArray(sections)) continue;
    for (const section of sections) {
      if (section?.name !== "tdai:recall" || typeof section.text !== "string" || section.text === "") continue;
      result.found = true;
      result.previousRecallText = section.text; // last surviving section wins
      for (const key of keysFromRecallText(section.text)) result.seenItems.add(key);
    }
  }
  return result;
}

/** Per-session stabilization state. */
function emptyState() {
  return {
    stickyProfile: "",
    seenItems: new Set(),
    previousRecallText: "",
    sawRuntimeContext: false,
  };
}

/**
 * Shared recall-injection / stabilization helper used by BOTH `index.js` and
 * `recall-inject.js` so the two assembly paths behave identically.
 *
 * - `tdai:profile` (stable persona + scene navigation + tools guide) goes to
 *   `assembly.sections` and is sticky per session across timeouts / nulls.
 * - `tdai:recall` goes to `assembly.contexts`, canonically sorted and deduped.
 * - When no genuinely new memory item exists, the EXACT previously delivered
 *   recall text is re-emitted so DSH's `deepEqualJson` check suppresses a new
 *   `runtime-context` snapshot.
 */
export function createRecallInjector() {
  const states = new Map();

  function stateFor(session) {
    const id = session?.id ?? "__no_session__";
    let state = states.get(id);
    if (!state) {
      state = emptyState();
      states.set(id, state);
    }
    return state;
  }

  function inject(assembly, session, result) {
    const state = stateFor(session);
    const base = assembly && typeof assembly === "object" ? assembly : {};

    // ── stable system-prompt section (tdai:profile) ────────────────────────
    const profileText = typeof result?.appendSystemContext === "string"
      ? result.appendSystemContext.trim()
      : "";
    if (profileText) state.stickyProfile = profileText;
    const sections = (Array.isArray(base.sections) ? base.sections : [])
      .filter((section) => section?.name !== "tdai:profile");
    if (state.stickyProfile) {
      sections.push({ name: "tdai:profile", text: state.stickyProfile, interpolate: false });
    }

    // ── reconcile the delivery surface (restart + compaction) ─────────────
    const surface = surfaceFromSession(session);
    if (surface.found) {
      state.sawRuntimeContext = true;
      state.seenItems = new Set(surface.seenItems);
      state.previousRecallText = surface.previousRecallText;
    } else if (state.sawRuntimeContext) {
      // Every surviving snapshot disappeared (DSH compaction): forget what was
      // already injected so freshly recalled memories reach the agent again.
      state.sawRuntimeContext = false;
      state.seenItems = new Set();
      state.previousRecallText = "";
    }

    // ── dynamic user-role context (tdai:recall) ────────────────────────────
    const payload = canonicalizeRecall(result?.prependContext);
    const newItems = payload
      ? payload.items.filter((item) => !state.seenItems.has(itemKey(payload.opaque, item)))
      : [];

    let recallText;
    if (newItems.length > 0) {
      recallText = payload.opaque
        ? payload.text
        : rebuildRelevantMemories(payload.prefix, payload.suffix, newItems);
      for (const item of newItems) state.seenItems.add(itemKey(payload.opaque, item));
      state.previousRecallText = recallText;
    } else {
      recallText = state.previousRecallText;
    }

    const contexts = (Array.isArray(base.contexts) ? base.contexts : [])
      .filter((context) => context?.name !== "tdai:recall");
    if (recallText) {
      contexts.push({ name: "tdai:recall", text: recallText, interpolate: false });
    }

    // Preserve assembly identity when nothing was actually added or replaced.
    const sectionsChanged = sections.length !== (Array.isArray(base.sections) ? base.sections.length : 0)
      || sections.some((section, i) => section !== base.sections?.[i]);
    const contextsChanged = contexts.length !== (Array.isArray(base.contexts) ? base.contexts.length : 0)
      || contexts.some((context, i) => context !== base.contexts?.[i]);
    if (!sectionsChanged && !contextsChanged) return base;

    return { ...base, sections, contexts };
  }

  function clear() {
    states.clear();
  }

  return { inject, clear };
}
