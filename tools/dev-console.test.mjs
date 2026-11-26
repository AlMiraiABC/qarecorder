import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const html = readFileSync(new URL('./dev-console.html', import.meta.url), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)?.[1];
assert.ok(script);

function makeConsole(transcripts) {
  const elements = new Map();
  function element(id = '') {
    if (!elements.has(id)) {
      elements.set(id, {
        value: '', textContent: '', files: [], disabled: false, children: [],
        set innerHTML(value) { this.children = []; },
        appendChild(child) { this.children.push(child); },
        append(...children) { this.children.push(...children); },
      });
    }
    return elements.get(id);
  }
  const data = Uint8Array.from([1, 2, 3, 4, 5]);
  element('base').value = 'http://127.0.0.1:8000';
  element('token').value = 'dev-token';
  element('file').files = [{
    name: 'test.wav', size: data.length, lastModified: 1_700_000_000_000,
    slice: (start, end) => data.slice(start, end),
    arrayBuffer: async () => data.buffer,
  }];
  const uploadedParts = [];
  let transcriptCalls = 0;
  let createdBody;
  const jsonResponse = (body) => ({ ok: true, json: async () => body });
  const fetch = async (url, opts = {}) => {
    const path = new URL(url).pathname;
    if (path === '/v1/audio-sources') {
      createdBody = JSON.parse(opts.body);
      return jsonResponse({ id: 2, partSize: 4 });
    }
    if (path.startsWith('/v1/audio-sources/2/parts/')) {
      uploadedParts.push(opts.body.length);
      return jsonResponse({});
    }
    if (path === '/v1/audio-sources/2/complete') return jsonResponse({ jobId: 7 });
    if (path === '/v1/transcripts') {
      transcriptCalls += 1;
      return jsonResponse(transcripts(new URL(url), transcriptCalls));
    }
    throw new Error(`Unexpected request: ${url}`);
  };
  const context = {
    document: { getElementById: element, createElement: () => element(Symbol()) },
    fetch,
    crypto: { subtle: { digest: async () => new Uint8Array(32).buffer } },
    setTimeout: (callback) => callback(),
    URL,
    URLSearchParams,
    Date,
  };
  vm.runInNewContext(script, context);
  return {
    element, uploadedParts,
    getTranscriptCalls: () => transcriptCalls,
    getCreatedBody: () => createdBody,
  };
}

test('waits for the uploaded audio even when older transcripts exist', async () => {
  const old = { id: 1, audioSourceId: 1, text: 'old', absoluteStartDateTime: '2026-01-01T00:00:00Z' };
  const oldOnNextPage = { ...old, id: 3 };
  const own = { id: 2, audioSourceId: 2, text: 'new', absoluteStartDateTime: '2026-01-01T00:00:01Z' };
  const ui = makeConsole((url, call) => {
    if (!url.searchParams.has('cursor')) return { items: [old], nextCursor: 1 };
    return { items: call >= 4 ? [own] : [oldOnNextPage], nextCursor: null };
  });

  await ui.element('upload').onclick();

  assert.ok(ui.getTranscriptCalls() >= 4);
  assert.match(ui.element('log').textContent, /已发现本次音频的转写：1 条/);
  assert.equal(ui.element('count').textContent, 1);
  assert.deepEqual(ui.uploadedParts, [4, 1]);
  assert.equal(ui.getCreatedBody().metadata.fileName, 'test.wav');
  assert.equal(ui.element('pageInfo').textContent, '本次音频的转写');
  assert.equal(ui.element('previous').disabled, true);
  assert.equal(ui.element('next').disabled, true);
});

test('reports an unresolved upload rather than declaring old transcripts successful', async () => {
  const old = { id: 1, audioSourceId: 1, text: 'old', absoluteStartDateTime: '2026-01-01T00:00:00Z' };
  const ui = makeConsole(() => ({ items: [old], nextCursor: null }));

  await ui.element('upload').onclick();

  assert.equal(ui.getTranscriptCalls(), 60);
  assert.match(ui.element('log').textContent, /尚未发现本次音频的转写/);
  assert.doesNotMatch(ui.element('log').textContent, /转写完成|已发现本次音频的转写/);
});

test('reports transcript lookup errors and re-enables upload', async () => {
  const ui = makeConsole(() => { throw new Error('lookup unavailable'); });

  await ui.element('upload').onclick();

  assert.match(ui.element('log').textContent, /失败：lookup unavailable/);
  assert.equal(ui.element('upload').disabled, false);
});

test('reports a repeated pagination cursor', async () => {
  const ui = makeConsole(() => ({ items: [], nextCursor: 1 }));

  await ui.element('upload').onclick();

  assert.equal(ui.getTranscriptCalls(), 2);
  assert.match(ui.element('log').textContent, /失败：转写列表分页未推进/);
});

test('navigates transcript pages and refreshes from the first page', async () => {
  const first = { id: 1, text: 'first', absoluteStartDateTime: '2026-01-01T00:00:00Z' };
  const second = { id: 2, text: 'second', absoluteStartDateTime: '2026-01-01T00:00:01Z' };
  const cursors = [];
  const ui = makeConsole((url) => {
    const cursor = url.searchParams.get('cursor');
    cursors.push(cursor);
    return cursor === null
      ? { items: [first], nextCursor: 1 }
      : { items: [second], nextCursor: null };
  });
  const displayedText = () => ui.element('list').children[0].children[1].textContent;

  await ui.element('refresh').onclick();
  assert.equal(displayedText(), 'first');
  assert.equal(ui.element('pageInfo').textContent, '第 1 页（每页最多 200 条）');
  assert.equal(ui.element('previous').disabled, true);
  assert.equal(ui.element('next').disabled, false);

  await ui.element('next').onclick();
  assert.equal(displayedText(), 'second');
  assert.equal(ui.element('pageInfo').textContent, '第 2 页（每页最多 200 条）');
  assert.equal(ui.element('previous').disabled, false);
  assert.equal(ui.element('next').disabled, true);

  await ui.element('previous').onclick();
  assert.equal(displayedText(), 'first');
  await ui.element('next').onclick();
  await ui.element('refresh').onclick();
  assert.equal(displayedText(), 'first');
  assert.deepEqual(cursors, [null, '1', null, '1', null]);
});

test('preserves the current page when loading the next page fails', async () => {
  const first = { id: 1, text: 'first', absoluteStartDateTime: '2026-01-01T00:00:00Z' };
  const ui = makeConsole((url) => {
    if (url.searchParams.has('cursor')) throw new Error('network error');
    return { items: [first], nextCursor: 1 };
  });

  await ui.element('refresh').onclick();
  await ui.element('next').onclick();

  assert.match(ui.element('log').textContent, /加载转写失败：network error/);
  assert.equal(ui.element('list').children[0].children[1].textContent, 'first');
  assert.equal(ui.element('pageInfo').textContent, '第 1 页（每页最多 200 条）');
  assert.equal(ui.element('next').disabled, false);
});

test('reports a repeated cursor without advancing the displayed page', async () => {
  const first = { id: 1, text: 'first', absoluteStartDateTime: '2026-01-01T00:00:00Z' };
  const ui = makeConsole(() => ({ items: [first], nextCursor: 1 }));

  await ui.element('refresh').onclick();
  await ui.element('next').onclick();

  assert.match(ui.element('log').textContent, /加载转写失败：转写列表分页未推进/);
  assert.equal(ui.element('pageInfo').textContent, '第 1 页（每页最多 200 条）');
  assert.equal(ui.element('next').disabled, false);
});

test('a late page response does not overwrite new upload results', async () => {
  let resolveFirstPage;
  const firstPage = new Promise((resolve) => { resolveFirstPage = resolve; });
  const old = { id: 1, audioSourceId: 1, text: 'old', absoluteStartDateTime: '2026-01-01T00:00:00Z' };
  const own = { id: 2, audioSourceId: 2, text: 'new', absoluteStartDateTime: '2026-01-01T00:00:01Z' };
  const ui = makeConsole((url, call) => call === 1 ? firstPage : { items: [own], nextCursor: null });

  const refresh = ui.element('refresh').onclick();
  await ui.element('upload').onclick();
  resolveFirstPage({ items: [old], nextCursor: null });
  await refresh;

  assert.equal(ui.element('list').children[0].children[1].textContent, 'new');
  assert.equal(ui.element('pageInfo').textContent, '本次音频的转写');
  assert.equal(ui.element('refresh').disabled, false);
});
