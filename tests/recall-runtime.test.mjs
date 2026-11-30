import assert from 'node:assert/strict';
import test from 'node:test';
import { createRecallCache, isRealUserMessage, recallWithTimeout } from '../recall-runtime.js';
import { apply } from '../recall-inject.js';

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
