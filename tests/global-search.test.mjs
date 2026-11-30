/**
 * Cross-store ("global") memory search (fork feature).
 *
 * Memory is written per namespace but may be read across all of them through
 * `scope: "all"` on the two search tools. These tests cover the pieces that
 * path is built from: which stores are enumerated (existing ones only, never a
 * new one), the score merge and its namespace labels, bounded store opening,
 * and a failing store that is skipped instead of failing the call. The
 * real-store half needs the plugin's runtime dependencies and skips cleanly
 * without them, like the rest of the suite.
 */
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { existingNamespaces, namespaceOfSession, namespaceSlug, storeDirForNamespace } from '../namespaces.js';
import { GLOBAL_SEARCH_CONCURRENCY, formatGlobalResults, mergeStoreResults, scopeOf, searchStores } from '../global-search.js';
import { createCoreRegistry } from '../core-registry.js';

const silent = () => {};

async function tempDir(prefix) {
  return mkdtemp(join(tmpdir(), prefix));
}

// ── scope resolution ────────────────────────────────────────────────────────
test('only an explicit "all" crosses stores; everything else stays on the caller store', () => {
  assert.equal(scopeOf('all'), 'all');
  for (const value of [undefined, null, '', 'own', 'ALL', 'every', 1]) {
    assert.equal(scopeOf(value), 'own', `scope ${String(value)}`);
  }
});

// ── store enumeration ───────────────────────────────────────────────────────
test('only directories that already hold a vectors.db are enumerated, and looking never creates one', async (t) => {
  const root = await tempDir('tdai-global-enum-');
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, 'agents', '_shared'), { recursive: true });
  await writeFile(join(root, 'agents', '_shared', 'vectors.db'), '');
  await mkdir(join(root, 'agents', 'alice'), { recursive: true });
  await writeFile(join(root, 'agents', 'alice', 'vectors.db'), '');
  // A directory without a store: a specialist that never wrote anything.
  await mkdir(join(root, 'agents', 'bob'), { recursive: true });
  // A nested directory inside a store is not a store of its own.
  await mkdir(join(root, 'agents', 'alice', 'nested'), { recursive: true });
  // The pre-fork layout at the data dir root is not under agents/.
  await writeFile(join(root, 'vectors.db'), 'legacy');

  assert.deepEqual(existingNamespaces(root), ['_shared', 'agent:alice']);
  assert.equal(existsSync(join(root, 'agents', 'bob', 'vectors.db')), false,
    'enumerating must never create a store for a namespace without data');

  // A namespace whose slug had to be encoded stays addressable.
  const slug = namespaceSlug('agent:a/b');
  await mkdir(join(root, 'agents', slug), { recursive: true });
  await writeFile(join(root, 'agents', slug, 'vectors.db'), '');
  assert.deepEqual(existingNamespaces(root), ['_shared', 'agent:a/b', 'agent:alice']);

  const missing = join(root, 'no-such-data-dir');
  assert.deepEqual(existingNamespaces(missing), [], 'a missing data dir is empty, not an error');
  assert.equal(existsSync(missing), false);
});

// ── merging ─────────────────────────────────────────────────────────────────
test('merging sorts by score, labels every hit with its namespace, and caps at the limit', () => {
  const merged = mergeStoreResults([
    { namespace: '_shared', results: [{ id: 's1', score: 0.2, content: 'shared' }, { id: 's2', score: 0.05 }] },
    { namespace: 'agent:alice', results: [{ id: 'a1', score: 0.3, content: 'alice' }, { id: 'a2', score: 0.2 }] },
  ], 3);
  assert.deepEqual(merged.map((item) => item.id), ['a1', 's1', 'a2'], 'scores descending, ties in enumeration order');
  assert.deepEqual(merged.map((item) => item.namespace), ['agent:alice', '_shared', 'agent:alice']);
  assert.equal(merged[0].content, 'alice');
});

// ── searching every store ───────────────────────────────────────────────────
test('one failing store is skipped and counted, and stores are opened four at a time', async () => {
  const namespaces = ['_shared', 'agent:a', 'agent:b', 'agent:c', 'agent:d', 'agent:e'];
  const warnings = [];
  let inFlight = 0;
  let peak = 0;
  const found = await searchStores({
    namespaces,
    limit: 2,
    log: (level, message) => warnings.push(`${level}: ${message}`),
    search: async (namespace) => {
      inFlight += 1;
      peak = Math.max(peak, inFlight);
      try {
        await new Promise((resolve) => setTimeout(resolve, 5));
        if (namespace === 'agent:b') throw new Error('store unavailable');
        return { results: [{ id: namespace, score: namespace === 'agent:e' ? 0.9 : 0.1 }] };
      } finally {
        inFlight -= 1;
      }
    },
  });

  assert.equal(peak, GLOBAL_SEARCH_CONCURRENCY, 'at most four stores are open at once');
  assert.equal(found.storesSearched, 5, 'a failing store is not counted as searched');
  assert.equal(found.storesFailed, 1);
  assert.match(warnings[0], /scope=all search skipped store agent:b: .*store unavailable/);
  assert.equal(found.results.length, 2, 'the merge honours the tool limit');
  assert.equal(found.results[0].id, 'agent:e', 'the highest score leads');
  assert.equal(found.results[0].namespace, 'agent:e');
});

test('no store at all yields an empty, well-formed result instead of throwing', async () => {
  const found = await searchStores({ namespaces: [], search: async () => { throw new Error('must not be called') }, limit: 5 });
  assert.deepEqual(found.results, []);
  assert.equal(found.storesSearched, 0);
  assert.equal(found.storesFailed, 0);
  const text = formatGlobalResults('conversation', found);
  assert.match(text, /No matching conversation messages found/);
  assert.match(text, /stores_searched=0, stores_failed=0/);
});

test('a merged hit names the store it came from in the rendered result', () => {
  const text = formatGlobalResults('memory', {
    results: mergeStoreResults([{ namespace: 'agent:alice', results: [{ id: 'm1', score: 0.5, type: 'fact', priority: 0,
      content: 'the launch code word is periwinkle' }] }], 5),
    storesSearched: 1,
    storesFailed: 0,
  });
  assert.match(text, /\[namespace: agent:alice\]/);
  assert.match(text, /periwinkle/);
  assert.match(text, /stores_searched=1, stores_failed=0/);
});

// ── tool definitions (needs the plugin's runtime dependencies) ──────────────
let plugin = null;
let importError = null;
try {
  plugin = await import('../index.js');
} catch (error) {
  importError = error;
}

const toolTest = importError ? test.skip : test;
if (importError) {
  console.log(`# global-search tool definition tests skipped: ${importError.code ?? importError.message}`);
}

toolTest('both search tools take scope own|all, default own, and describe the cross-agent read', () => {
  const definitions = [];
  const ctx = {
    logger: { debug() {}, info() {}, warn() {}, error() {} },
    tools: { register: (definition) => { definitions.push(definition); return () => {}; } },
    on() {},
    effect() {},
    inject() {},
    get() { return undefined; },
  };
  // Never let the deferred build run: it would open (and migrate) the live data dir.
  const realSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = () => 0;
  try {
    plugin.apply(ctx, plugin.Config['~standard'].validate({}).value);
  } finally {
    globalThis.setTimeout = realSetTimeout;
  }

  assert.deepEqual(definitions.map((definition) => definition.name), ['tdai_memory_search', 'tdai_conversation_search']);
  for (const definition of definitions) {
    assert.deepEqual(definition.parameters.properties.scope, {
      type: 'string', enum: ['own', 'all'], default: 'own',
      description: 'own (default): only this Session\'s store. all: every agent\'s store, merged by score and labelled with its namespace; use it only on an explicit request to search the whole team.',
    }, `${definition.name} must offer scope own|all defaulting to own`);
    assert.match(definition.description, /scope: "all" to search every agent's/, `${definition.name} must describe the global read`);
    assert.match(definition.description, /only when the caller explicitly asks/, `${definition.name} must say the global read needs an explicit request`);
  }
});

// ── real stores (needs the plugin's runtime dependencies) ───────────────────
let createTdaiCore = null;
let searchConversationsIn = null;
let parseConfig = null;
let dependencyError = null;
try {
  ({ createTdaiCore, searchConversationsIn } = await import('../memory-core.js'));
  ({ parseConfig } = await import('../vendor/tdai/config.js'));
} catch (error) {
  dependencyError = error;
}

const storeTest = dependencyError ? test.skip : test;
if (dependencyError) {
  console.log(`# global-search real-store test skipped: ${dependencyError.code ?? dependencyError.message}`);
}

storeTest('scope all finds another namespace\'s record and labels it; the default scope does not', async (t) => {
  const root = await tempDir('tdai-global-store-');
  const logger = { debug() {}, info() {}, warn() {}, error() {} };
  const config = parseConfig({
    timezone: 'system',
    storeBackend: 'sqlite',
    capture: { enabled: true },
    extraction: { enabled: false },
    recall: { enabled: true },
    embedding: { enabled: false, provider: 'none' },
    llm: { enabled: false },
  });
  const cores = createCoreRegistry({
    log: silent,
    create: (namespace) => createTdaiCore({ config, dataDir: storeDirForNamespace(root, namespace), logger }),
  });
  t.after(async () => {
    await cores.dispose();
    await rm(root, { recursive: true, force: true });
  });

  // `_shared` (master and workers) and one specialist store.
  const shared = await cores.get(namespaceOfSession('worker-ticket-7'));
  const alice = await cores.get(namespaceOfSession('superagent-alice'));

  const secret = 'the launch code word is periwinkle';
  // The owning Session id, in one place so the capture and the search agree.
  const owner = ["superagent", "alice"].join("-");
  const captured = await alice.handleTurnCommitted({
    userText: secret,
    assistantText: '',
    messages: [{ id: 'm1', role: 'user', content: secret, timestamp: Date.now() }],
    sessionKey: owner,
    startedAt: Date.now(),
  });
  assert.equal(captured.l0RecordedCount, 1, 'the record lands in alice\'s store');

  // Default scope: the caller's core only. The other store is unreachable.
  assert.equal((await alice.searchConversations({ query: 'periwinkle', limit: 5 })).total, 1);
  assert.equal((await shared.searchConversations({ query: 'periwinkle', limit: 5 })).total, 0,
    'the default scope must not reach another namespace');

  // A specialist that wrote nothing: its directory has no vectors.db.
  await mkdir(join(root, 'agents', 'bob'), { recursive: true });

  const namespaces = existingNamespaces(root);
  assert.deepEqual(namespaces, ['_shared', 'agent:alice']);
  assert.equal(namespaces.length, 2, 'stores_searched must be the number of stores that had data');

  const found = await searchStores({
    namespaces,
    limit: 5,
    search: async (namespace) => searchConversationsIn(await cores.get(namespace), { query: 'periwinkle', limit: 5 }),
  });
  assert.equal(found.storesSearched, 2);
  assert.equal(found.storesFailed, 0);
  const hit = found.results.find((item) => item.content.includes('periwinkle'));
  assert.equal(hit?.namespace, 'agent:alice', 'the hit is labelled with the store it came from');
  const text = formatGlobalResults('conversation', found);
  assert.match(text, /\[namespace: agent:alice\]/);
  assert.match(text, /stores_searched=2, stores_failed=0/);

  // One broken store: skipped and counted, the answer still arrives.
  await mkdir(join(root, 'agents', 'broken'), { recursive: true });
  await writeFile(join(root, 'agents', 'broken', 'vectors.db'), 'not a database');
  const withBroken = await searchStores({
    namespaces: existingNamespaces(root),
    limit: 5,
    log: silent,
    search: async (namespace) => {
      if (namespace === 'agent:broken') throw new Error('store unavailable');
      return searchConversationsIn(await cores.get(namespace), { query: 'periwinkle', limit: 5 });
    },
  });
  assert.equal(withBroken.storesSearched, 2, 'the two healthy stores still answered');
  assert.equal(withBroken.storesFailed, 1);
  assert.ok(withBroken.results.some((item) => item.namespace === 'agent:alice' && item.content.includes('periwinkle')));
  assert.match(formatGlobalResults('conversation', withBroken), /stores_searched=2, stores_failed=1/);

  assert.equal(existsSync(join(root, 'agents', 'bob', 'vectors.db')), false,
    'a namespace without data must never be created by a search');
});
