/**
 * Per-agent memory namespaces (fork addition).
 *
 * The vendored TDAI core has no user or tenant dimension: `defaultUserId` is a
 * constant and every store lives in one data directory. Isolation is therefore
 * expressed through the data directory: each namespace gets its own store
 * directory and its own TdaiCore (see index.js and core-registry.js).
 *
 * Session ids come from dsh-superagent:
 *  - `superagent-<id>`           a specialist's Session          -> `agent:<id>`
 *  - `superagent-companion-<id>` its companion, which advises it -> `agent:<id>`
 *  - everything else             master Session, `worker-…`, …   -> `_shared`
 */
import { existsSync, readdirSync } from "node:fs";
import { mkdir, rename } from "node:fs/promises";
import { join } from "node:path";

/** Namespace shared by every Session that is not a specialist. */
export const SHARED_NAMESPACE = "_shared";

/** Directory under the data dir that holds the per-namespace stores. */
const AGENTS_DIR = "agents";

/** Namespace prefix of a specialist's store. */
const AGENT_PREFIX = "agent:";

/** Session-id prefixes of a specialist and its companion; the companion wins. */
const SESSION_PREFIXES = ["superagent-companion-", "superagent-"];

/**
 * Files and directories of the pre-fork single store, moved into
 * `agents/_shared/` once so existing deployments keep their memories.
 * `vectors.db` is moved last: an interrupted migration then retries on the
 * next start instead of leaving a store without its metadata.
 */
const LEGACY_STORE_ENTRIES = [
  "vectors.db-wal",
  "vectors.db-shm",
  ".metadata",
  "session-id",
  "conversations",
  "records",
  "scene_blocks",
  "vectors.db",
];

/** Data dirs whose legacy/shared conflict was already reported (warn once). */
const warnedConflicts = new Set();

/**
 * Resolve the namespace of a Session id.
 *
 * A companion shares its specialist's memory because it advises that
 * specialist. Anything unresolvable (undefined, empty, an unknown shape) falls
 * back to `_shared` rather than throwing.
 */
export function namespaceOfSession(sessionId) {
  if (typeof sessionId !== "string") return SHARED_NAMESPACE;
  const id = sessionId.trim();
  for (const prefix of SESSION_PREFIXES) {
    if (!id.startsWith(prefix)) continue;
    const agentId = id.slice(prefix.length).trim();
    return agentId ? `${AGENT_PREFIX}${agentId}` : SHARED_NAMESPACE;
  }
  return SHARED_NAMESPACE;
}

/**
 * Directory name of a namespace: `agent:<id>` -> `<id>`, `_shared` -> `_shared`.
 *
 * Ids are percent-encoded so an id can never escape `agents/` or collide with
 * another id through a path separator. `.` and `..` survive encoding, so they
 * are escaped explicitly.
 */
export function namespaceSlug(namespace) {
  if (namespace === SHARED_NAMESPACE) return SHARED_NAMESPACE;
  const id = namespace.startsWith(AGENT_PREFIX) ? namespace.slice(AGENT_PREFIX.length) : namespace;
  const slug = encodeURIComponent(id);
  if (!slug) return "_unnamed";
  return slug === "." || slug === ".." ? slug.replace(/\./g, "%2E") : slug;
}

/** Root of the per-namespace stores: `<dataDir>/agents`. */
export function agentsRoot(dataDir) {
  return join(dataDir, AGENTS_DIR);
}

/** Store directory of a namespace: `<dataDir>/agents/<slug>`. */
export function storeDirForNamespace(dataDir, namespace) {
  return join(agentsRoot(dataDir), namespaceSlug(namespace));
}

/**
 * Namespaces whose store already exists: every directory under
 * `<dataDir>/agents/` that actually holds a `vectors.db`.
 *
 * Read-only by design. A cross-store search must never bring a namespace into
 * existence just by looking for it, so a store with no data never appears here
 * and is never created. The list is sorted, which keeps a merged ranking
 * deterministic when scores tie.
 *
 * @returns namespaces (`_shared`, `agent:<id>`, …), or an empty list when the
 *          agents directory does not exist yet.
 */
export function existingNamespaces(dataDir) {
  const root = agentsRoot(dataDir);
  let entries;
  try {
    entries = readdirSync(root, { withFileTypes: true });
  } catch {
    return [];
  }
  const namespaces = [];
  for (const entry of entries) {
    if (!entry.isDirectory()) continue;
    if (!existsSync(join(root, entry.name, "vectors.db"))) continue;
    let id;
    try {
      id = decodeURIComponent(entry.name);
    } catch {
      continue;
    }
    if (!id) continue;
    namespaces.push(id === SHARED_NAMESPACE ? SHARED_NAMESPACE : `${AGENT_PREFIX}${id}`);
  }
  return namespaces.sort();
}

/**
 * Move the pre-fork single store (`<dataDir>/vectors.db`, its sidecars, its
 * metadata and content directories) into `agents/_shared/`, once.
 *
 * Only called for `_shared`, so a specialist's store is never seeded from
 * legacy data. Existing data is moved, never deleted: if the destination entry
 * already exists it is skipped with a warning. When both a legacy store and a
 * `_shared` store exist, neither is touched and the conflict is logged once;
 * the operator decides which one to keep.
 *
 * @returns `{ status, migrated }` with status `migrated`, `none` or `conflict`.
 */
export async function migrateLegacyStore(dataDir, log = () => {}) {
  const target = storeDirForNamespace(dataDir, SHARED_NAMESPACE);
  if (!existsSync(join(dataDir, "vectors.db"))) return { status: "none", migrated: [] };
  if (existsSync(join(target, "vectors.db"))) {
    if (!warnedConflicts.has(dataDir)) {
      warnedConflicts.add(dataDir);
      log("warn", `legacy store at ${dataDir} and per-agent store at ${target} both exist; leaving both untouched (set isolatePerAgent: false to keep using the legacy store)`);
    }
    return { status: "conflict", migrated: [] };
  }
  await mkdir(target, { recursive: true });
  const migrated = [];
  for (const entry of LEGACY_STORE_ENTRIES) {
    const from = join(dataDir, entry);
    if (!existsSync(from)) continue;
    const to = join(target, entry);
    if (existsSync(to)) {
      log("warn", `both ${from} and ${to} exist; skipped ${entry}`);
      continue;
    }
    try {
      await rename(from, to);
      migrated.push(entry);
    } catch (error) {
      log("warn", `could not move ${from} to ${to}: ${String(error)}`);
    }
  }
  if (migrated.length > 0) {
    log("info", `migrated the legacy store ${dataDir} -> ${target}: ${migrated.join(", ")}`);
  }
  return { status: migrated.length > 0 ? "migrated" : "none", migrated };
}
