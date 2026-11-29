/**
 * Per-agent memory isolation (fork feature).
 *
 * The vendored TDAI core has no tenant dimension, so isolation is expressed
 * through store directories: one directory and one TdaiCore per namespace.
 * These tests cover the namespace rule, the storage layout, the one-time
 * legacy migration, the per-namespace core registry, and — when the plugin's
 * runtime dependencies are installed — a real store proving that a record
 * written by one specialist is invisible to another.
 */
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  SHARED_NAMESPACE, namespaceOfSession, namespaceSlug, storeDirForNamespace, migrateLegacyStore,
} from '../namespaces.js';
import { createCoreRegistry } from '../core-registry.js';

const silent = () => {};

async function tempDir(prefix) {
  return mkdtemp(join(tmpdir(), prefix));
}

// ── namespace resolution ────────────────────────────────────────────────────
test('a specialist and its companion share one namespace; everything else is shared', () => {
  assert.equal(namespaceOfSession('superagent-pm-1acp'), 'agent:pm-1acp');
  assert.equal(namespaceOfSession('superagent-companion-pm-1acp'), 'agent:pm-1acp');
  assert.equal(namespaceOfSession('worker-ticket-7'), SHARED_NAMESPACE);
  assert.equal(namespaceOfSession('orchestrator-9d2f'), SHARED_NAMESPACE);
  assert.equal(namespaceOfSession('some-other-session'), SHARED_NAMESPACE);
});

test('an unresolvable Session id falls back to the shared namespace instead of throwing', () => {
  for (const id of [undefined, null, '', '   ', 'superagent-', 'superagent-companion-', 42, {}]) {
    assert.equal(namespaceOfSession(id), SHARED_NAMESPACE, `session id ${String(id)}`);
  }
});

test('two specialists get different store directories; workers and the master share one', () => {
  const root = join(tmpdir(), 'memory-root');
  const a = storeDirForNamespace(root, namespaceOfSession('superagent-a'));
  const b = storeDirForNamespace(root, namespaceOfSession('superagent-b'));
  const companionOfA = storeDirForNamespace(root, namespaceOfSession('superagent-companion-a'));
  const worker = storeDirForNamespace(root, namespaceOfSession('worker-ticket-1'));
  const master = storeDirForNamespace(root, namespaceOfSession('orchestrator-abc'));

  assert.notEqual(a, b, 'two specialists must never share a store directory');
  assert.equal(companionOfA, a, 'a companion advises its specialist, so it uses the same store');
  assert.equal(worker, master, 'a worker and the master Session share the common store');
  assert.equal(worker, join(root, 'agents', '_shared'));
  assert.equal(a, join(root, 'agents', 'a'));
});

test('a namespace can never escape the agents directory', () => {
  const root = join(tmpdir(), 'memory-root');
  for (const namespace of ['agent:../../etc', 'agent:..', 'agent:.', 'agent:a/b', 'agent:']) {
    const dir = storeDirForNamespace(root, namespace);
    assert.equal(dir.startsWith(join(root, 'agents') + '/'), true, `${namespace} -> ${dir}`);
    assert.equal(namespaceSlug(namespace).includes('/'), false);
  }
});

// ── legacy store migration ──────────────────────────────────────────────────
test('the legacy store moves into agents/_shared exactly once and keeps its contents', async (t) => {
  const root = await tempDir('tdai-migration-');
  t.after(() => rm(root, { recursive: true, force: true }));
  await writeFile(join(root, 'vectors.db'), 'legacy-db');
  await writeFile(join(root, 'vectors.db-wal'), 'wal');
  await writeFile(join(root, 'session-id'), 'persistent-id');
  await mkdir(join(root, '.metadata'), { recursive: true });
  await writeFile(join(root, '.metadata', 'scene_index.json'), '{}');
  await mkdir(join(root, 'conversations'), { recursive: true });
  await writeFile(join(root, 'conversations', 's1.jsonl'), '{"text":"kept"}\n');

  const shared = join(root, 'agents', '_shared');
  const first = await migrateLegacyStore(root, silent);
  assert.equal(first.status, 'migrated');
  assert.deepEqual(first.migrated.sort(), ['.metadata', 'conversations', 'session-id', 'vectors.db', 'vectors.db-wal'].sort());
  for (const entry of ['vectors.db', 'vectors.db-wal', 'session-id', '.metadata', 'conversations']) {
    assert.equal(existsSync(join(shared, entry)), true, `${entry} must move into the shared store`);
    assert.equal(existsSync(join(root, entry)), false, `${entry} must leave the legacy root`);
  }
  assert.equal(await readFile(join(shared, 'session-id'), 'utf8'), 'persistent-id');
  assert.equal(await readFile(join(shared, 'conversations', 's1.jsonl'), 'utf8'), '{"text":"kept"}\n');

  const second = await migrateLegacyStore(root, silent);
  assert.equal(second.status, 'none', 'a second run must not migrate anything again');
  assert.deepEqual(second.migrated, []);
  assert.equal(await readFile(join(shared, 'vectors.db'), 'utf8'), 'legacy-db');
});

test('a legacy and a shared store together are left alone with one warning', async (t) => {
  const root = await tempDir('tdai-conflict-');
  t.after(() => rm(root, { recursive: true, force: true }));
  await writeFile(join(root, 'vectors.db'), 'legacy-db');
  await mkdir(join(root, 'agents', '_shared'), { recursive: true });
  await writeFile(join(root, 'agents', '_shared', 'vectors.db'), 'shared-db');

  const warnings = [];
  const log = (level, message) => warnings.push(`${level}: ${message}`);
  assert.equal((await migrateLegacyStore(root, log)).status, 'conflict');
  assert.equal((await migrateLegacyStore(root, log)).status, 'conflict');
  assert.equal(warnings.length, 1, 'the conflict is reported once, not on every start');
  assert.equal(await readFile(join(root, 'vectors.db'), 'utf8'), 'legacy-db');
  assert.equal(await readFile(join(root, 'agents', '_shared', 'vectors.db'), 'utf8'), 'shared-db');
});

test('a specialist store is never seeded from the legacy store', async (t) => {
  const root = await tempDir('tdai-specialist-');
  t.after(() => rm(root, { recursive: true, force: true }));
  await writeFile(join(root, 'vectors.db'), 'legacy-db');
  await migrateLegacyStore(root, silent);
  assert.equal(existsSync(storeDirForNamespace(root, 'agent:pm')), false);
  assert.equal(existsSync(join(root, 'agents', '_shared', 'vectors.db')), true);
});

// ── per-namespace core registry ─────────────────────────────────────────────
test('concurrent calls share one in-flight creation per namespace', async () => {
  const created = [];
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const registry = createCoreRegistry({
    log: silent,
    create: async (namespace) => {
      created.push(namespace);
      await gate;
      return { namespace, destroyed: 0, async destroy() { this.destroyed += 1; } };
    },
  });

  const first = registry.get('agent:a');
  const second = registry.get('agent:a');
  release();
  const [a, b] = await Promise.all([first, second]);
  assert.equal(a, b, 'both callers must get the same core');
  assert.deepEqual(created, ['agent:a'], 'one creation per namespace, not one per caller');
  assert.equal(registry.peek('agent:a'), a);
  assert.equal(registry.peek('agent:b'), undefined, 'peek never creates a core');
});

test('a failed creation is recorded, logged, and retried by the next call', async () => {
  const attempts = [];
  const warnings = [];
  const registry = createCoreRegistry({
    log: (level, message) => warnings.push(`${level}: ${message}`),
    create: async (namespace) => {
      attempts.push(namespace);
      if (attempts.length === 1) throw new Error('store unavailable');
      return { namespace, async destroy() {} };
    },
  });

  await assert.rejects(registry.get('agent:a'), /store unavailable/);
  assert.equal(registry.size, 1, 'the failure is recorded instead of forgotten');
  assert.match(warnings[0], /namespace agent:a failed to initialize/);
  assert.equal(registry.peek('agent:a'), undefined);

  const core = await registry.get('agent:a');
  assert.equal(core.namespace, 'agent:a');
  assert.deepEqual(attempts, ['agent:a', 'agent:a'], 'the next use retries instead of staying poisoned');
});

test('a rebuild destroys every core, including one that resolves after the teardown', async () => {
  const destroyed = [];
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const registry = createCoreRegistry({
    log: silent,
    create: async (namespace) => {
      if (namespace === 'agent:slow') await gate;
      return {
        namespace,
        async destroy() {
          destroyed.push(namespace);
        },
      };
    },
  });

  await registry.get('agent:a');
  const slow = registry.get('agent:slow');
  const teardown = registry.destroyAll();
  release();
  await teardown;
  await assert.rejects(slow, /superseded by a configuration change/);
  assert.deepEqual(destroyed.sort(), ['agent:a', 'agent:slow'], 'no core survives a configuration change');
  assert.equal(registry.size, 0);

  const rebuilt = await registry.get('agent:a');
  assert.equal(rebuilt.namespace, 'agent:a', 'the namespace rebuilds lazily after a teardown');
  await registry.dispose();
  await assert.rejects(registry.get('agent:a'), /disposed/);
});

// ── real store isolation (needs the plugin's runtime dependencies) ──────────
let createTdaiCore = null;
let parseConfig = null;
let dependencyError = null;
try {
  ({ createTdaiCore } = await import('../memory-core.js'));
  ({ parseConfig } = await import('../vendor/tdai/config.js'));
} catch (error) {
  dependencyError = error;
}

const storeTest = dependencyError ? test.skip : test;
if (dependencyError) {
  console.log(`# per-agent store isolation test skipped: ${dependencyError.code ?? dependencyError.message}`);
}

storeTest('a record written in one namespace is invisible to another', async (t) => {
  const root = await tempDir('tdai-isolation-');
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

  const specialistA = await cores.get(namespaceOfSession('superagent-a'));
  const specialistB = await cores.get(namespaceOfSession('superagent-b'));
  const companionB = await cores.get(namespaceOfSession('superagent-companion-b'));

  const text = 'the launch code word is periwinkle';
  const captured = await specialistA.handleTurnCommitted({
    userText: text,
    assistantText: '',
    messages: [{ id: 'm1', role: 'user', content: text, timestamp: Date.now() }],
    sessionKey: 'superagent-a',
    startedAt: Date.now(),
  });
  assert.equal(captured.l0RecordedCount, 1, 'the turn is captured in the caller namespace');

  const found = await specialistA.searchConversations({ query: 'periwinkle', limit: 5 });
  assert.equal(found.total, 1, "the owner's search finds its own record");
  assert.match(found.text, /periwinkle/);

  const leaked = await specialistB.searchConversations({ query: 'periwinkle', limit: 5 });
  assert.equal(leaked.total, 0, "another specialist's search must not reach the record");
  assert.equal((await companionB.searchConversations({ query: 'periwinkle', limit: 5 })).total, 0,
    "another specialist's companion must not reach it either");

  assert.equal(existsSync(join(root, 'agents', 'a', 'vectors.db')), true);
  assert.equal(existsSync(join(root, 'agents', 'b', 'vectors.db')), true);
});
