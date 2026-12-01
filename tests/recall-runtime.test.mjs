import assert from 'node:assert/strict';
import { mkdtemp, rm } from 'node:fs/promises';
import { registerHooks } from 'node:module';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  createRecallCache, createRecallInjector, DEFAULT_RECALL_CACHE_TTL_MS,
  isRealUserMessage, recallWithTimeout,
} from '../recall-runtime.js';
import { apply, Config as InjectConfig } from '../recall-inject.js';

test('fast recall clears its deadline timer', async t => {
  const clear = t.mock.method(globalThis, 'clearTimeout');
  const result = { prependContext: 'memory' };
  assert.equal(await recallWithTimeout(() => result, 1000), result);
  assert.equal(clear.mock.callCount(), 1);
  assert.ok(clear.mock.calls[0].arguments[0]);
});

test('hung recall degrades to null, and late rejection is handled', async () => {
  let reject;
  assert.equal(await recallWithTimeout(() => new Promise((_resolve, fail) => { reject = fail; }), 10), null);
  reject(new Error('late failure'));
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(await recallWithTimeout(() => { throw new Error('sync failure'); }), null);
});

test('cache expires, separates sessions and text, and evicts oldest entries', () => {
  let now = 0;
  const cache = createRecallCache(30, 2, () => now);
  cache.set('a', 'hello', { prependContext: 'A' });
  cache.set('b', 'hello', { prependContext: 'B' });
  assert.equal(cache.get('a', 'hello').prependContext, 'A');
  assert.equal(cache.get('a', 'different'), undefined);
  cache.set('c', 'hello', {});
  assert.equal(cache.get('a', 'hello'), undefined);
  assert.equal(cache.get('b', 'hello').prependContext, 'B');
  now = 30;
  assert.equal(cache.get('b', 'hello'), undefined);
  cache.set('d', 'hello', {});
  cache.clear();
  assert.equal(cache.get('d', 'hello'), undefined);
});

function mount(handleBeforeRecall, config = {}) {
  let listener;
  apply({ tdaiMemory: { handleBeforeRecall }, on(_event, fn) { listener = fn; } },
    { minUserTextChars: 1, cacheTtlMs: 30000, timeoutMs: 10, ...config });
  const session = { id: 's', deriveMessages: () => [{ role: 'user', content: 'remember me' }] };
  return assembly => listener(assembly, { agent: { session } });
}

test('agent assembly survives timeout and retries instead of caching failure', async () => {
  let calls = 0;
  const assemble = mount(() => {
    calls += 1;
    return calls === 1 ? new Promise(() => {}) : { prependContext: 'recovered memory' };
  });
  const assembly = { contexts: [] };
  assert.equal(await assemble(assembly), assembly);
  assert.equal((await assemble(assembly)).contexts[0].text, 'recovered memory');
  assert.equal((await assemble(assembly)).contexts[0].text, 'recovered memory');
  assert.equal(calls, 2, 'successful recall is cached, failed recall is retried');
});

test('zero cache TTL disables reuse', async () => {
  let calls = 0;
  const assemble = mount(() => { calls += 1; return {}; }, { cacheTtlMs: 0 });
  await assemble({ contexts: [] });
  await assemble({ contexts: [] });
  assert.equal(calls, 2);
});

test('isRealUserMessage accepts human input and dsh-superagent relays while rejecting notices, internal recovery/retry relays, and synthetic sources', () => {
  // Accepted real user inputs
  assert.equal(isRealUserMessage({ role: 'user', content: 'legacy no source' }), true);
  assert.equal(isRealUserMessage({ role: 'user', source: null, content: 'null source' }), true);
  assert.equal(isRealUserMessage({ role: 'user', source: { kind: 'user' }, content: 'human' }), true);
  assert.equal(isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: 'relay' }), true);
  assert.equal(
    isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: [{ type: 'text', text: '[team_inbox] ship v2' }] }),
    true,
  );

  // Strict whitelist for dsh-superagent: omitted, unknown, and notice forms are rejected fail-closed
  assert.equal(isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent' }, content: 'missing form' }), false);
  assert.equal(isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent', form: 'notice' }, content: 'notice' }), false);
  assert.equal(isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent', form: 'internal' }, content: 'future internal form' }), false);

  // Internal dsh-superagent recovery / transient retry prompts on form: "relay" are rejected (string and block content)
  const recoveryText = 'Your previous turn stopped because you attempted to call a local tool (such as bash, grep, read). Continue handling the pending request now.';
  const retryText = 'Your last turn failed for a passing reason (ECONNRESET). Continue the assignment where it stopped.';
  assert.equal(isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: recoveryText }), false);
  assert.equal(
    isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: [{ type: 'text', text: `  ${recoveryText}` }] }),
    false,
  );
  assert.equal(isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: retryText }), false);
  assert.equal(
    isRealUserMessage({ role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: [{ type: 'text', text: retryText }] }),
    false,
  );

  // Rejected synthetic DSH / plugin sources
  for (const kind of ['time-context', 'runtime-context', 'skill-catalog', 'tool-jobs', '1agents-acp', 'compaction', 'system']) {
    assert.equal(
      isRealUserMessage({ role: 'user', source: { kind }, content: `synthetic ${kind}` }),
      false,
      `synthetic source kind "${kind}" must be rejected`,
    );
  }
  assert.equal(isRealUserMessage({ role: 'user', source: {}, content: 'empty source' }), false);

  // Rejected non-user roles and nullish messages
  assert.equal(isRealUserMessage(null), false);
  assert.equal(isRealUserMessage(undefined), false);
  assert.equal(isRealUserMessage({ role: 'assistant', content: 'reply' }), false);
  assert.equal(isRealUserMessage({ role: 'assistant', source: { kind: 'user' }, content: 'reply' }), false);
  assert.equal(isRealUserMessage({ role: 'assistant', source: { kind: 'dsh-superagent', form: 'relay' }, content: 'reply' }), false);
  assert.equal(isRealUserMessage({ role: 'system', content: 'sys' }), false);
  assert.equal(isRealUserMessage({ role: 'tool', content: 'result' }), false);
});

test('recall-inject triggers on dsh-superagent relay, user, and null source, and skips notice, internal recovery/retry relays, and synthetic sources', async () => {
  function mountWithMessages(messages) {
    let listener;
    const queries = [];
    apply(
      {
        tdaiMemory: {
          handleBeforeRecall: (text) => {
            queries.push(text);
            return { prependContext: `recalled:${text}` };
          },
        },
        on(_event, fn) { listener = fn; },
      },
      { minUserTextChars: 1, cacheTtlMs: 0, timeoutMs: 100 },
    );
    const session = { id: 'superagent-alice', deriveMessages: () => messages };
    return {
      queries,
      assemble: (assembly = { contexts: [] }) => listener(assembly, { agent: { session } }),
    };
  }

  // Relay followed by trailing synthetic notice, internal recovery/retry relays, and time-context recalls on the real relay text.
  const relayCase = mountWithMessages([
    { role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: [{ type: 'text', text: 'deploy release v2' }] },
    { role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: [{ type: 'text', text: 'Your previous turn stopped because you attempted to call a local tool.' }] },
    { role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: [{ type: 'text', text: 'Your last turn failed for a passing reason (timeout). Continue.' }] },
    { role: 'user', source: { kind: 'dsh-superagent', form: 'notice' }, content: 'background notice' },
    { role: 'user', source: { kind: 'time-context' }, content: '2026-11-30' },
  ]);
  const relayOut = await relayCase.assemble();
  assert.deepEqual(relayCase.queries, ['deploy release v2']);
  assert.equal(relayOut.contexts[0]?.text, 'recalled:deploy release v2');

  // Notice, omitted-form dsh-superagent, internal recovery/retry relays, and synthetic sources alone do NOT trigger recall.
  const syntheticOnly = mountWithMessages([
    { role: 'user', source: { kind: 'dsh-superagent' }, content: 'omitted form' },
    { role: 'user', source: { kind: 'dsh-superagent', form: 'notice' }, content: 'background notice' },
    { role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: 'Your previous turn stopped because you attempted to call an execution tool.' },
    { role: 'user', source: { kind: 'dsh-superagent', form: 'relay' }, content: [{ type: 'text', text: 'Your last turn failed for a passing reason (503). Continue.' }] },
    { role: 'user', source: { kind: 'time-context' }, content: 'now' },
    { role: 'user', source: { kind: 'runtime-context' }, content: 'env' },
    { role: 'user', source: { kind: 'skill-catalog' }, content: 'skills' },
    { role: 'user', source: { kind: 'tool-jobs' }, content: 'jobs' },
    { role: 'user', source: { kind: '1agents-acp' }, content: 'acp' },
    { role: 'user', source: { kind: 'compaction' }, content: 'compact' },
    { role: 'user', source: { kind: 'system' }, content: 'sys' },
  ]);
  const emptyAssembly = { contexts: [] };
  assert.equal(await syntheticOnly.assemble(emptyAssembly), emptyAssembly);
  assert.deepEqual(syntheticOnly.queries, []);

  // Legacy source == null and explicit source.kind === 'user' still trigger recall.
  const nullSource = mountWithMessages([{ role: 'user', source: null, content: 'legacy prompt' }]);
  assert.equal((await nullSource.assemble()).contexts[0]?.text, 'recalled:legacy prompt');
  const userSource = mountWithMessages([{ role: 'user', source: { kind: 'user' }, content: 'direct human prompt' }]);
  assert.equal((await userSource.assemble()).contexts[0]?.text, 'recalled:direct human prompt');
});

// ── profile decoupling + deterministic recall dedup ──────────────────────────

function relevantMemories(items, header = '以下是当前对话召回的相关记忆，不代表当前任务进程，仅作为参考：') {
  return `<relevant-memories>\n${header}\n\n${items.map((item) => `- ${item}`).join('\n')}\n</relevant-memories>`;
}

function runtimeContextMessage(text) {
  return {
    role: 'user',
    source: { kind: 'runtime-context', sections: [{ name: 'tdai:recall', text, interpolate: false }] },
    content: '',
  };
}

const recallSection = (assembly) => assembly.contexts?.find((c) => c.name === 'tdai:recall');
const profileSection = (assembly) => assembly.sections?.find((s) => s.name === 'tdai:profile');

/**
 * Mount the recall-inject.js path with a controllable result per turn and a
 * controllable deriveMessages() surface. cacheTtlMs: 0 forces a fresh recall
 * each turn so the tests exercise the dedup state rather than the cache.
 */
function mountInject(sessionOverrides = {}, resultFor = () => ({}), config = {}) {
  let listener;
  const calls = [];
  apply(
    {
      tdaiMemory: {
        handleBeforeRecall: (text, sessionId) => {
          calls.push({ text, sessionId });
          return resultFor(calls.length);
        },
      },
      on(_event, fn) { listener = fn; },
    },
    { minUserTextChars: 1, cacheTtlMs: 0, timeoutMs: 100, ...config },
  );
  const session = {
    id: 's',
    deriveMessages: () => [{ role: 'user', source: { kind: 'user' }, content: 'question' }],
    ...sessionOverrides,
  };
  return {
    calls,
    session,
    assemble: (assembly = { contexts: [], sections: [] }) => listener(assembly, { agent: { session } }),
  };
}

test('default cache TTL is 10 minutes in createRecallCache and recall-inject config', () => {
  assert.equal(DEFAULT_RECALL_CACHE_TTL_MS, 600_000);
  let now = 0;
  const cache = createRecallCache(DEFAULT_RECALL_CACHE_TTL_MS, 8, () => now);
  cache.set('s', 't', { prependContext: 'x' });
  now = 599_999;
  assert.equal(cache.get('s', 't')?.prependContext, 'x');
  now = 600_000;
  assert.equal(cache.get('s', 't'), undefined);
  const validated = InjectConfig['~standard'].validate({}).value;
  assert.equal(validated.cacheTtlMs, 600_000);
});

test('tdai:profile is placed in assembly.sections with interpolate:false, never in assembly.contexts', async () => {
  const h = mountInject({ id: 'profile' }, () => ({ appendSystemContext: 'PERSONA + SCENES + GUIDE' }));
  const out = await h.assemble({ contexts: [{ name: 'static' }], sections: [{ name: 'base' }] });
  assert.deepEqual(profileSection(out), {
    name: 'tdai:profile', text: 'PERSONA + SCENES + GUIDE', interpolate: false,
  });
  assert.equal((out.contexts ?? []).some((c) => c.name === 'tdai:profile'), false);
  assert.equal(out.contexts[0].name, 'static');
  assert.equal(out.sections[0].name, 'base');
});

test('a pre-existing tdai:profile section is not duplicated', async () => {
  const h = mountInject({ id: 'dup-profile' }, () => ({ appendSystemContext: 'NEW' }));
  const out = await h.assemble({
    contexts: [],
    sections: [{ name: 'tdai:profile', text: 'OLD', interpolate: false }],
  });
  assert.equal(out.sections.filter((s) => s.name === 'tdai:profile').length, 1);
  assert.equal(profileSection(out).text, 'NEW');
});

test('shuffled, duplicated and variably-spaced relevant-memories items are byte-identical', async () => {
  const a = '[fact] alpha';
  const b = '[fact] beta';
  const c = '[fact] gamma';
  const first = mountInject({ id: 'shuffle-1' }, () => ({ prependContext: relevantMemories([a, b, c]) }));
  const second = mountInject(
    { id: 'shuffle-2' },
    () => ({ prependContext: relevantMemories([`  ${c}  `, `  ${a}  `, b, a]) }),
  );
  const outA = await first.assemble();
  const outB = await second.assemble();
  assert.equal(recallSection(outA).text, recallSection(outB).text);
  assert.equal(recallSection(outA).text, relevantMemories([a, b, c]));
  assert.equal(recallSection(outA).interpolate, false);
});

test('recall ordering uses Unicode code points, not locale collation', async () => {
  const items = ['Zebra', 'apple', 'Álvaro'];
  const h = mountInject({ id: 'codepoints' }, () => ({ prependContext: relevantMemories([...items].reverse()) }));
  const out = await h.assemble();
  // 'Z'(90) < 'a'(97) < 'Á'(193); localeCompare could place Álvaro near apple.
  assert.equal(recallSection(out).text, relevantMemories(['Zebra', 'apple', 'Álvaro']));
});

test('repeated and subset recalls re-emit the exact previous recall text (zero RuntimeContextProjection diff)', async () => {
  const a = '[fact] alpha';
  const b = '[fact] beta';
  const c = '[fact] gamma';
  let current = relevantMemories([a, b, c]);
  const h = mountInject({ id: 'stable' }, () => ({ prependContext: current }));
  const firstText = recallSection(await h.assemble()).text;
  assert.equal(firstText, current);
  assert.equal(recallSection(await h.assemble()).text, firstText);
  current = relevantMemories([b, a]); // subset, reordered
  assert.equal(recallSection(await h.assemble()).text, firstText);
});

test('a later turn with new items emits only the newly discovered items', async () => {
  const a = '[fact] alpha';
  const b = '[fact] beta';
  const c = '[fact] gamma';
  const d = '[fact] delta';
  let current = relevantMemories([a, b, c]);
  const h = mountInject({ id: 'new-items' }, () => ({ prependContext: current }));
  await h.assemble();
  current = relevantMemories([a, b, c, d]);
  const text = recallSection(await h.assemble()).text;
  assert.equal(text, relevantMemories([d]));
  assert.doesNotMatch(text, /alpha|beta|gamma/);
});

test('compaction removes surviving runtime-context snapshots and resets the dedup set', async () => {
  const a = '[fact] alpha';
  const b = '[fact] beta';
  const surface = [
    { role: 'user', source: { kind: 'user' }, content: 'question' },
    runtimeContextMessage(relevantMemories([a, b])),
  ];
  let current = relevantMemories([a, b]);
  const h = mountInject(
    { id: 'compact', deriveMessages: () => surface },
    () => ({ prependContext: current }),
  );
  assert.equal(recallSection(await h.assemble()).text, relevantMemories([a, b]));

  surface.length = 1; // DSH compacted every runtime-context message away
  current = relevantMemories([a]); // previously seen item must be injected again
  const text = recallSection(await h.assemble()).text;
  assert.equal(text, relevantMemories([a]));
  assert.doesNotMatch(text, /beta/);
});

test('a fresh injector recovers seen items purely from surviving runtime-context', async () => {
  const a = '[fact] alpha';
  const b = '[fact] beta';
  const delivered = relevantMemories([a, b]);
  let current = {};
  const h = mountInject(
    {
      id: 'restart',
      deriveMessages: () => [
        { role: 'user', source: { kind: 'user' }, content: 'question' },
        runtimeContextMessage(delivered),
      ],
    },
    () => current,
  );
  assert.equal(recallSection(await h.assemble()).text, delivered);
  current = { prependContext: relevantMemories([b]) }; // subset of already-delivered items
  assert.equal(recallSection(await h.assemble()).text, delivered);
});

test('recall timeout/null preserves the sticky profile and previous recall text without flapping', async () => {
  const a = '[fact] alpha';
  let current = { prependContext: relevantMemories([a]), appendSystemContext: 'PERSONA' };
  const h = mountInject({ id: 'timeout-sticky' }, () => current);
  const first = await h.assemble();
  assert.equal(profileSection(first).text, 'PERSONA');
  assert.equal(recallSection(first).text, relevantMemories([a]));

  current = null; // recallWithTimeout degrades to null
  const second = await h.assemble();
  assert.deepEqual(profileSection(second), {
    name: 'tdai:profile', text: 'PERSONA', interpolate: false,
  });
  assert.equal(recallSection(second).text, relevantMemories([a]));
  assert.equal(recallSection(second).interpolate, false);
});

test('arbitrary prependContext text is preserved cleanly without wrapping or corruption', async () => {
  const h = mountInject({ id: 'arbitrary' }, () => ({ prependContext: '  custom recall text  ' }));
  assert.equal(recallSection(await h.assemble()).text, 'custom recall text');
  assert.equal(recallSection(await h.assemble()).text, 'custom recall text');
});

test('createRecallInjector.clear() discards sticky profile and dedup state', async () => {
  const injector = createRecallInjector();
  const session = { id: 'clear-me', deriveMessages: () => [] };
  const first = injector.inject({ contexts: [], sections: [] }, session, {
    prependContext: relevantMemories(['[fact] alpha']),
    appendSystemContext: 'PERSONA',
  });
  assert.ok(profileSection(first) && recallSection(first));
  injector.clear();
  const second = injector.inject({ contexts: [], sections: [] }, session, {});
  assert.equal(profileSection(second), undefined);
  assert.equal(recallSection(second), undefined);
});

// ── index.js path (stubbed core, so no runtime deps are needed) ──────────────

/**
 * `index.js` imports `memory-core.js`, which pulls in the vendored LLM runner
 * (`ai`) that is not installed in every test environment. Stub only that one
 * module with an ESM resolve/load hook so the real plugin wiring — including
 * its `system-prompt/assemble` listener — can be exercised here.
 */
const STUB_MEMORY_CORE = `
export async function createTdaiCore() {
  return {
    async handleBeforeRecall(_text, _sessionId) {
      const queue = globalThis.__TDAI_TEST_RECALL_QUEUE__ ?? [];
      const next = queue.shift();
      return next === undefined ? { appendSystemContext: 'PERSONA' } : next;
    },
    async handleTurnCommitted() { return { l0RecordedCount: 0 }; },
    async handleSessionEnd() {},
    async searchMemories() { return { text: '' }; },
    async searchConversations() { return { text: '' }; },
    async destroy() {},
  };
}
export async function searchMemoriesIn() { return { text: '' }; }
export async function searchConversationsIn() { return { text: '' }; }
`;

let indexPluginPromise;
function loadIndexPlugin() {
  if (!indexPluginPromise) {
    registerHooks({
      resolve(specifier, context, nextResolve) {
        if (specifier === './memory-core.js' && context.parentURL?.endsWith('/index.js')) {
          return { url: 'data:text/javascript,tdai-stub-memory-core', shortCircuit: true };
        }
        return nextResolve(specifier, context);
      },
      load(url, context, nextLoad) {
        if (url === 'data:text/javascript,tdai-stub-memory-core') {
          return { format: 'module', source: STUB_MEMORY_CORE, shortCircuit: true };
        }
        return nextLoad(url, context);
      },
    });
    indexPluginPromise = import('../index.js');
  }
  return indexPluginPromise;
}

test('index.js assembly path shares the stabilizer: profile in sections, recall deduped', async (t) => {
  const plugin = await loadIndexPlugin();
  const root = await mkdtemp(join(tmpdir(), 'tdai-index-recall-'));
  t.after(async () => {
    delete globalThis.__TDAI_TEST_RECALL_QUEUE__;
    await rm(root, { recursive: true, force: true });
  });

  const handlers = new Map();
  const agents = new Map();
  const cleanups = [];
  let markReady;
  const ready = new Promise((resolve) => { markReady = resolve; });
  const ctx = {
    logger: {
      debug() {},
      info(message) {
        if (typeof message === 'string' && message.includes('[tdai-memory] configured (')) markReady();
      },
      warn() {},
      error() {},
    },
    tools: { register() { return () => {}; } },
    on(event, fn) { handlers.set(event, [...(handlers.get(event) ?? []), fn]); },
    effect(fn) {
      const cleanup = fn();
      if (typeof cleanup === 'function') cleanups.push(cleanup);
    },
    inject() {},
    get(service) {
      if (service === 'tools') return this.tools;
      if (service === 'agents') return agents;
      return undefined;
    },
  };
  async function emit(event, ...args) {
    for (const fn of handlers.get(event) ?? []) await fn(...args);
  }

  const validated = plugin.Config['~standard'].validate({
    dataDir: root,
    captureEnabled: false,
    extraction: { enabled: false },
    recall: { enabled: true, timeoutMs: 1000 },
    toolsEnabled: false,
    isolatePerAgent: true,
  }).value;
  plugin.apply(ctx, validated);
  await ready;

  let messages = [];
  let assembleHandler;
  const session = { id: 'superagent-alice', deriveMessages: () => messages };
  const agent = {
    session,
    ctx: { on(event, fn) { if (event === 'system-prompt/assemble') assembleHandler = fn; } },
  };
  agents.set(session.id, agent);
  await emit('session/created', session);
  await new Promise((resolve) => setTimeout(resolve, 20));
  assert.equal(typeof assembleHandler, 'function');

  const a = '[fact] alpha';
  const b = '[fact] beta';
  const c = '[fact] gamma';

  globalThis.__TDAI_TEST_RECALL_QUEUE__ = [
    { prependContext: relevantMemories([a, b]), appendSystemContext: 'PERSONA + GUIDE' },
  ];
  messages = [{ role: 'user', source: { kind: 'user' }, content: 'turn one' }];
  const first = await assembleHandler({ contexts: [], sections: [] }, { agent });
  assert.deepEqual(profileSection(first), {
    name: 'tdai:profile', text: 'PERSONA + GUIDE', interpolate: false,
  });
  assert.equal((first.contexts ?? []).some((x) => x.name === 'tdai:profile'), false);
  assert.equal(recallSection(first).text, relevantMemories([a, b]));

  // New user text => fresh recall; same items reordered => zero recall diff and
  // a sticky profile even though this result has no appendSystemContext.
  globalThis.__TDAI_TEST_RECALL_QUEUE__ = [{ prependContext: relevantMemories([b, a]) }];
  messages = [{ role: 'user', source: { kind: 'user' }, content: 'turn two' }];
  const second = await assembleHandler({ contexts: [], sections: [] }, { agent });
  assert.equal(recallSection(second).text, relevantMemories([a, b]));
  assert.equal(profileSection(second).text, 'PERSONA + GUIDE');

  // One genuinely new item => only that item is emitted.
  globalThis.__TDAI_TEST_RECALL_QUEUE__ = [{ prependContext: relevantMemories([a, b, c]) }];
  messages = [{ role: 'user', source: { kind: 'user' }, content: 'turn three' }];
  const third = await assembleHandler({ contexts: [], sections: [] }, { agent });
  assert.equal(recallSection(third).text, relevantMemories([c]));

  for (const cleanup of cleanups) await cleanup();
});
