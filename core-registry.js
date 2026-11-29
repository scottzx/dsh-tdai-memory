/**
 * Lazy per-namespace registry of TdaiCore instances (fork addition).
 *
 * One TdaiCore per memory namespace. Creating a core is async (it opens a
 * store, an embedding client and a pipeline scheduler), so:
 *  - concurrent callers for the same namespace share one in-flight promise and
 *    therefore one core;
 *  - a failed creation is recorded, logged, and forgotten, so a later call
 *    retries instead of being poisoned forever;
 *  - a core whose creation finishes after a configuration change is destroyed
 *    instead of published;
 *  - `destroyAll()` / `dispose()` tear every core down, so no core leaks
 *    across a rebuild or plugin teardown.
 */

/**
 * @param create  Async `(namespace) => Promise<core>`; `core` needs `destroy()`.
 * @param log     `(level, message) => void` for warnings and failures.
 */
export function createCoreRegistry({ create, log = () => {} }) {
  /** namespace -> { status: "pending" | "ready" | "failed", promise?, core?, error? } */
  const entries = new Map();
  /** Bumped by every teardown; a creation from an older generation is discarded. */
  let generation = 0;
  let disposed = false;

  /**
   * The namespace's core, created on first use. Resolves to the same promise
   * for concurrent callers while a creation is in flight.
   */
  function get(namespace) {
    if (disposed) return Promise.reject(new Error("tdai-memory core registry is disposed"));
    const existing = entries.get(namespace);
    if (existing?.status === "ready") return Promise.resolve(existing.core);
    if (existing?.status === "pending") return existing.promise;

    const startedAt = generation;
    const entry = { status: "pending" };
    entry.promise = (async () => {
      let core;
      try {
        core = await create(namespace);
      } catch (error) {
        if (entries.get(namespace) === entry) entries.set(namespace, { status: "failed", error });
        log("warn", `core for namespace ${namespace} failed to initialize: ${String(error)}; the next use retries`);
        throw error;
      }
      if (generation !== startedAt || disposed) {
        await core.destroy().catch((error) => {
          log("warn", `core for namespace ${namespace} destroy failed after a configuration change: ${String(error)}`);
        });
        throw new Error(`core for namespace ${namespace} was superseded by a configuration change`);
      }
      entries.set(namespace, { status: "ready", core });
      return core;
    })();
    entries.set(namespace, entry);
    return entry.promise;
  }

  /** The namespace's core if it is already built; never creates one. */
  function peek(namespace) {
    const entry = entries.get(namespace);
    return entry?.status === "ready" ? entry.core : undefined;
  }

  /** Namespaces currently known to the registry (pending, ready or failed). */
  function namespaces() {
    return [...entries.keys()];
  }

  /** Destroy every core and drop the registry; later `get()` calls rebuild lazily. */
  async function destroyAll() {
    generation += 1;
    const drained = [...entries.entries()];
    entries.clear();
    await Promise.all(drained.map(async ([namespace, entry]) => {
      const core = entry.status === "pending"
        ? await entry.promise.catch(() => undefined)
        : entry.core;
      if (!core) return;
      await core.destroy().catch((error) => {
        log("warn", `core for namespace ${namespace} destroy failed: ${String(error)}`);
      });
    }));
  }

  /** Final teardown: destroy every core and refuse further creations. */
  async function dispose() {
    disposed = true;
    await destroyAll();
  }

  return {
    get,
    peek,
    namespaces,
    destroyAll,
    dispose,
    get size() {
      return entries.size;
    },
    get generation() {
      return generation;
    },
  };
}
