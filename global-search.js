/**
 * Cross-store ("global") memory search (fork addition).
 *
 * Memory is *written* per namespace, but it may be *read* across all of them:
 * `scope: "all"` on the two search tools. This module owns that path —
 * enumerating the stores that already exist, opening them four at a time,
 * merging the hits by score, and rendering the merge with the namespace each
 * hit came from. Writes, capture, recall and offload never come through here;
 * only the two explicit search tools cross a store boundary.
 *
 * Two invariants matter:
 *  - A store is only ever searched, never created: the namespace list comes
 *    from directories that already hold a `vectors.db` (see
 *    `existingNamespaces` in namespaces.js).
 *  - One broken store must not break the call: it is skipped, counted, and the
 *    remaining stores still answer.
 *
 * Every store embeds with the same model into the same space, so their scores
 * are comparable and a plain descending sort is the merge.
 */
import { existingNamespaces } from "./namespaces.js";

/** Stores opened at most four at a time in one cross-store search. */
export const GLOBAL_SEARCH_CONCURRENCY = 4;

/**
 * Normalize the `scope` a model passed: only an explicit `"all"` crosses
 * stores, so `own` stays the default for a missing or unknown value.
 */
export function scopeOf(value) {
  return value === "all" ? "all" : "own";
}

/** A hit's score, with a missing or non-finite score ranked last. */
function scoreOf(item) {
  return typeof item?.score === "number" && Number.isFinite(item.score) ? item.score : Number.NEGATIVE_INFINITY;
}

/**
 * Merge per-store rankings into one.
 *
 * `lists` is `[{ namespace, results }]` in enumeration order; each hit is given
 * its list's `namespace`. Hits are sorted by score descending (all stores share
 * one embedding space), ties keep the enumeration order, and the ranking is
 * capped at `limit` — the tool's normal result limit.
 */
export function mergeStoreResults(lists, limit) {
  const merged = [];
  for (const { namespace, results } of lists) {
    for (const item of results ?? []) merged.push({ ...item, namespace });
  }
  merged.sort((left, right) => {
    const a = scoreOf(left);
    const b = scoreOf(right);
    if (a === b) return 0;
    return b > a ? 1 : -1;
  });
  return merged.slice(0, Math.max(0, limit));
}

/**
 * Search every namespace and merge the rankings.
 *
 * `search(namespace)` resolves to that store's `{ results }`; it is called with
 * at most `concurrency` calls in flight. A rejecting store is skipped and
 * counted instead of failing the call. `storesSearched` counts the stores that
 * answered, `storesFailed` the ones skipped.
 *
 * @returns `{ results, storesSearched, storesFailed }`, empty and well formed
 *          when no store exists or every store failed.
 */
export async function searchStores({ namespaces, search, limit, concurrency = GLOBAL_SEARCH_CONCURRENCY, log = () => {} }) {
  const outcomes = new Array(namespaces.length);
  let next = 0;
  let failed = 0;
  const open = Math.max(1, Math.min(Number.isInteger(concurrency) && concurrency > 0 ? concurrency : GLOBAL_SEARCH_CONCURRENCY, namespaces.length));
  const worker = async () => {
    while (next < namespaces.length) {
      const at = next++;
      const namespace = namespaces[at];
      try {
        const found = await search(namespace);
        outcomes[at] = { namespace, results: found?.results ?? [] };
      } catch (error) {
        failed += 1;
        log("warn", `scope=all search skipped store ${namespace}: ${String(error)}`);
      }
    }
  };
  await Promise.all(Array.from({ length: open }, () => worker()));
  return {
    results: mergeStoreResults(outcomes.filter(Boolean), limit),
    storesSearched: namespaces.length - failed,
    storesFailed: failed,
  };
}

/** Render one merged L1 memory hit, naming the store it came from. */
function memoryLines(item) {
  const score = typeof item.score === "number" ? ` (score: ${item.score.toFixed(3)})` : "";
  const scene = item.scene_name ? ` [scene: ${item.scene_name}]` : "";
  const priority = typeof item.priority === "number" && item.priority >= 0
    ? ` (priority: ${item.priority})`
    : " (global instruction)";
  return [
    `- **[${item.type}]**${priority}${scene}${score} [namespace: ${item.namespace}]`,
    `  ${item.content}`,
    "",
  ];
}

/** Render one merged L0 conversation hit, naming the store it came from. */
function conversationLines(item) {
  const score = typeof item.score === "number" ? ` (score: ${item.score.toFixed(3)})` : "";
  const date = item.recorded_at ? ` [${item.recorded_at}]` : "";
  return [
    "---",
    `**[${item.role}]** Session: ${item.session_key}${date}${score} [namespace: ${item.namespace}]`,
    "",
    item.content,
    "",
  ];
}

/**
 * Render a merged cross-store ranking for a tool result.
 *
 * The counts are always present, including for an empty ranking, so a caller
 * can tell "no such memory anywhere" from "no store was searched".
 *
 * @param kind  `"memory"` (L1) or `"conversation"` (L0).
 */
export function formatGlobalResults(kind, { results, storesSearched, storesFailed }) {
  const counts = `stores_searched=${storesSearched}, stores_failed=${storesFailed}`;
  const empty = kind === "memory" ? "No matching memories found." : "No matching conversation messages found.";
  if (results.length === 0) return `${empty} (${counts})`;
  const noun = kind === "memory" ? "memories" : "conversation messages";
  const lines = [`Found ${results.length} matching ${noun} across ${storesSearched} store(s) (${counts}).`, ""];
  for (const item of results) {
    lines.push(...(kind === "memory" ? memoryLines(item) : conversationLines(item)));
  }
  return lines.join("\n");
}
