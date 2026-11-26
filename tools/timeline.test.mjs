import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const script = readFileSync(new URL('./timeline.html', import.meta.url), 'utf8')
  .match(/<script>([\s\S]*?)<\/script>/)[1];

function setup(fail = false) {
  const elements = new Map();
  function element() {
    return {
      value: '', children: [], dataset: {}, textContent: '', disabled: false,
      setAttribute() {}, append(...items) { this.children.push(...items); },
      appendChild(item) { this.children.push(item); },
      set innerHTML(value) { this.children = []; },
    };
  }
  const get = (id) => {
    if (!elements.has(id)) elements.set(id, element());
    return elements.get(id);
  };
  const calls = [];
  const context = vm.createContext({
    document: { getElementById: get, createElement: element },
    window: { addEventListener() {} },
    URLSearchParams, Date,
    fetch: async (url, opts) => {
      calls.push({ url, body: JSON.parse(opts.body) });
      return fail
        ? { ok: false, status: 500, text: async () => 'unavailable' }
        : { ok: true, json: async () => ({ speakerId: 7 }) };
    },
  });
  vm.runInContext(script, context);
  vm.runInContext(`state.items = [{id: 3, text: '测试', absoluteStartDateTime: '2026-11-23T01:00:00Z', speakerId: null}]; state.speakers = [{id: 7, name: '测试说话人'}]; render();`, context);
  const row = get('groups').children.find((child) => child.className === 'row');
  return { select: row.children[2], calls, get, context };
}

test('speaker selection persists the transcript assignment without starting playback', async () => {
  const { select, calls, get, context } = setup();
  let stopped = false;
  select.onclick({ stopPropagation() { stopped = true; } });
  assert.equal(stopped, true);
  select.value = '7';
  await select.onchange();
  assert.equal(calls[0].url, 'http://127.0.0.1:8000/v1/transcripts/3');
  assert.deepEqual(calls[0].body, { speakerId: 7 });
  assert.equal(vm.runInContext('state.items[0].speakerId', context), 7);
  assert.match(get('status').textContent, /已保存/);
  assert.equal(select.disabled, false);
});

test('failed speaker save restores the previous selection and exposes the error', async () => {
  const { select, get, context } = setup(true);
  select.value = '7';
  await select.onchange();
  assert.equal(select.value, '');
  assert.equal(vm.runInContext('state.items[0].speakerId', context), null);
  assert.match(get('status').textContent, /保存失败.*500/);
  assert.equal(select.disabled, false);
});
