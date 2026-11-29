import test from 'node:test';
import assert from 'node:assert/strict';
import { createSessionLoader, fetchJson } from './sessionLoader.js';

const ok = body => ({ ok: true, json: async () => body });
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };

test('new selection clears old report immediately; late old responses cannot replace it', async () => {
  const pending = [];
  let state = { diagnosis: { diagnosis_label: 'old severe report' } };
  const load = createSessionLoader(() => { const d = deferred(); pending.push(d); return d.promise; }, s => { state = { ...state, ...s }; });
  const first = load('old');
  const second = load('new');
  assert.equal(state.diagnosis, null);
  assert.equal(state.telemetry, null);
  assert.equal(state.loading, true);
  pending[2].resolve(ok({ data: ['new'] }));
  pending[3].resolve(ok({ session_id: 'new' }));
  await second;
  pending[0].resolve(ok({ data: ['old'] }));
  pending[1].resolve(ok({ session_id: 'old' }));
  await first;
  assert.equal(state.sessionId, 'new');
  assert.equal(state.diagnosis.session_id, 'new');
  assert.deepEqual(state.telemetry.data, ['new']);
  assert.equal(state.loading, false);
});

test('HTTP failure is an error, not a successful diagnosis', async () => {
  await assert.rejects(fetchJson(async () => ({ ok: false, status: 422, json: async () => ({ detail: 'Invalid CSV' }) }), '/api/upload'), /422.*Invalid CSV/);
  let state;
  const load = createSessionLoader(async () => ({ ok: false, status: 500, json: async () => { throw Error('not JSON'); } }), s => { state = s; });
  await load('broken');
  assert.equal(state.diagnosis, null);
  assert.equal(state.telemetry, null);
  assert.match(state.error, /500/);
  assert.equal(state.loading, false);
});
