import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const html = readFileSync(new URL('./dev-console.html', import.meta.url), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)?.[1];
assert.ok(script);

function makeConsole(
  transcripts,
  jobs = () => ({ id: 7, audioSourceId: 2, status: 'done' }),
  delay = (callback) => callback(),
  audioDuration = 2.5,
) {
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
  let jobCalls = 0;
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
    if (path.startsWith('/v1/transcription-jobs/')) {
      jobCalls += 1;
      return jsonResponse(jobs(new URL(url), jobCalls));
    }
    if (path === '/v1/transcripts') {
      transcriptCalls += 1;
      return jsonResponse(transcripts(new URL(url), transcriptCalls));
    }
    throw new Error(`Unexpected request: ${url}`);
  };
  class MockURL extends URL {
    static createObjectURL() { return 'blob:test'; }
    static revokeObjectURL() {}
  }
  const context = {
    document: {
      getElementById: element,
      createElement: (tag) => {
        const result = element(Symbol());
        if (tag === 'audio') {
          result.duration = audioDuration;
          Object.defineProperty(result, 'src', {
            set() {
              if (audioDuration === null) result.onerror();
              else if (audioDuration !== 'timeout') result.onloadedmetadata();
            },
          });
        }
        return result;
      },
    },
    fetch,
    crypto: { subtle: { digest: async () => new Uint8Array(32).buffer } },
    setTimeout: (callback, ms) => {
      if (ms < 30000) return delay(callback, ms);
      if (audioDuration === 'timeout') queueMicrotask(callback);
      return 0;
    },
    clearTimeout() {},
    URL: MockURL,
    URLSearchParams,
    Date,
  };
  vm.runInNewContext(script, context);
  return {
    element, uploadedParts,
    getTranscriptCalls: () => transcriptCalls,
    getJobCalls: () => jobCalls,
    getCreatedBody: () => createdBody,
  };
}

async function waitFor(predicate) {
  for (let i = 0; i < 50; i++) {
    if (predicate()) return;
    await new Promise((resolve) => setImmediate(resolve));
  }
  assert.fail('Timed out waiting for console state');
}

test('waits for job completion and finds the uploaded audio across transcript pages', async () => {
  const old = { id: 1, audioSourceId: 1, text: 'old', absoluteStartDateTime: '2026-01-01T00:00:00Z' };
  const oldOnNextPage = { ...old, id: 3 };
  const own = { id: 2, audioSourceId: 2, text: 'new', absoluteStartDateTime: '2026-01-01T00:00:01Z' };
  const ui = makeConsole((url) => {
    if (!url.searchParams.has('cursor')) return { items: [old], nextCursor: 1 };
    return { items: [oldOnNextPage, own], nextCursor: null };
  }, (url, call) => {
    const status = call === 1 ? 'pending' : call === 2 ? 'running' : 'done';
    return { id: 7, audioSourceId: 2, status, attempts: 1, lastError: null };
  });

  await ui.element('upload').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('转写完成：'));

  assert.equal(ui.getJobCalls(), 3);
  assert.equal(ui.getTranscriptCalls(), 2);
  assert.match(ui.element('jobStatus').textContent, /转写完成：1 条/);
  assert.equal(ui.element('count').textContent, 1);
  assert.deepEqual(ui.uploadedParts, [4, 1]);
  assert.equal(ui.getCreatedBody().metadata.fileName, 'test.wav');
  assert.equal(ui.element('pageInfo').textContent, '本次音频的转写');
  assert.equal(ui.element('previous').disabled, true);
  assert.equal(ui.element('next').disabled, true);
});

test('uses the audio metadata duration rather than estimating from file size', async () => {
  const ui = makeConsole(() => ({ items: [], nextCursor: null }));

  await ui.element('upload').onclick();

  const body = ui.getCreatedBody();
  assert.equal(new Date(body.absoluteStartDateTime).getTime(), 1_700_000_000_000);
  assert.equal(new Date(body.absoluteEndDateTime) - new Date(body.absoluteStartDateTime), 2500);
});

test('uses an explicit recording start and manual duration', async () => {
  const ui = makeConsole(() => ({ items: [], nextCursor: null }), undefined, undefined, null);
  ui.element('recordingStart').value = '2026-01-01T10:30:00';
  ui.element('durationSeconds').value = '7.25';

  await ui.element('upload').onclick();

  const body = ui.getCreatedBody();
  assert.equal(body.absoluteStartDateTime, new Date('2026-01-01T10:30:00').toISOString());
  assert.equal(new Date(body.absoluteEndDateTime) - new Date(body.absoluteStartDateTime), 7250);
});

test('does not create an audio source when duration metadata is unavailable', async () => {
  const ui = makeConsole(() => ({ items: [], nextCursor: null }), undefined, undefined, null);

  await ui.element('upload').onclick();

  assert.equal(ui.getCreatedBody(), undefined);
  assert.match(ui.element('log').textContent, /无法读取音频时长.*手动/);
  assert.equal(ui.element('upload').disabled, false);
});

test('requires a manual duration for invalid or timed-out metadata', async () => {
  for (const duration of [Infinity, 'timeout']) {
    const ui = makeConsole(() => ({ items: [], nextCursor: null }), undefined, undefined, duration);

    await ui.element('upload').onclick();

    assert.equal(ui.getCreatedBody(), undefined);
    assert.match(ui.element('log').textContent, /无法读取音频时长.*手动/);
  }
});

test('rejects invalid manual durations before creating an audio source', async () => {
  const ui = makeConsole(() => ({ items: [], nextCursor: null }));
  ui.element('durationSeconds').value = '0';

  await ui.element('upload').onclick();

  assert.equal(ui.getCreatedBody(), undefined);
  assert.match(ui.element('log').textContent, /音频时长.*大于零/);
});

test('reports job failure rather than treating older transcripts as success', async () => {
  const ui = makeConsole(
    () => { throw new Error('transcripts must not be queried'); },
    () => ({ id: 7, audioSourceId: 2, status: 'failed', attempts: 3, lastError: 'model failed' }),
  );

  await ui.element('upload').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('转写失败'));

  assert.equal(ui.getTranscriptCalls(), 0);
  assert.match(ui.element('jobStatus').textContent, /转写失败：model failed/);
  assert.equal(ui.element('upload').disabled, false);
});

test('reports a completed job with no recognized text', async () => {
  const ui = makeConsole(() => ({ items: [], nextCursor: null }));

  await ui.element('upload').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('未识别到文字'));

  assert.equal(ui.element('count').textContent, 0);
});

test('reports transcript lookup errors without misreporting job status', async () => {
  const ui = makeConsole(() => { throw new Error('lookup unavailable'); });

  await ui.element('upload').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('加载结果失败'));

  assert.match(ui.element('jobStatus').textContent, /转写完成，但加载结果失败：lookup unavailable/);
  assert.equal(ui.element('upload').disabled, false);
});

test('reports a repeated pagination cursor', async () => {
  const ui = makeConsole(() => ({ items: [], nextCursor: 1 }));

  await ui.element('upload').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('加载结果失败'));

  assert.equal(ui.getTranscriptCalls(), 2);
  assert.match(ui.element('jobStatus').textContent, /加载结果失败：转写列表分页未推进/);
});

test('allows an existing job to be queried again by ID', async () => {
  const paths = [];
  const ui = makeConsole(
    () => ({ items: [], nextCursor: null }),
    (url) => {
      paths.push(url.pathname);
      return { id: 9, audioSourceId: 2, status: 'done' };
    },
  );

  ui.element('jobId').value = '9';
  ui.element('watchJob').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('未识别到文字'));

  assert.deepEqual(paths, ['/v1/transcription-jobs/9']);
});

test('keeps a running job visible without blocking uploads', async () => {
  const timers = [];
  const ui = makeConsole(
    () => { throw new Error('transcripts must not be queried'); },
    (url, call) => call === 1
      ? { id: 7, audioSourceId: 2, status: 'running', attempts: 2, lastError: 'retrying' }
      : { id: 7, audioSourceId: 2, status: 'failed', attempts: 3, lastError: 'failed' },
    (callback) => timers.push(callback),
  );

  await ui.element('upload').onclick();
  await waitFor(() => timers.length === 1);
  assert.match(ui.element('jobStatus').textContent, /转写中（已尝试 2 次）.*retrying/);
  assert.equal(ui.element('upload').disabled, false);
  assert.equal(ui.getTranscriptCalls(), 0);

  timers.shift()();
  await waitFor(() => ui.element('jobStatus').textContent.includes('转写失败'));
  assert.match(ui.element('jobStatus').textContent, /转写失败：failed/);
});

test('reports job status lookup failures and permits retry', async () => {
  const ui = makeConsole(
    () => ({ items: [], nextCursor: null }),
    (url, call) => {
      if (call === 1) throw new Error('connection lost');
      return { id: 7, audioSourceId: 2, status: 'done' };
    },
  );

  await ui.element('upload').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('状态查询失败'));
  assert.match(ui.element('jobStatus').textContent, /connection lost/);

  ui.element('watchJob').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('未识别到文字'));
});

test('switching tasks prevents an older poll from overwriting the selected task', async () => {
  const timers = [];
  const ui = makeConsole(
    () => ({ items: [], nextCursor: null }),
    (url) => url.pathname.endsWith('/7')
      ? { id: 7, audioSourceId: 2, status: 'running', attempts: 1, lastError: null }
      : { id: 9, audioSourceId: 2, status: 'done' },
    (callback) => timers.push(callback),
  );

  await ui.element('upload').onclick();
  await waitFor(() => timers.length === 1);
  ui.element('jobId').value = '9';
  ui.element('watchJob').onclick();
  await waitFor(() => ui.element('jobStatus').textContent.includes('任务 #9 转写完成'));
  timers.shift()();
  await new Promise((resolve) => setImmediate(resolve));

  assert.equal(ui.getJobCalls(), 2);
  assert.match(ui.element('jobStatus').textContent, /任务 #9 转写完成/);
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
  await waitFor(() => ui.element('jobStatus').textContent.includes('转写完成：'));
  resolveFirstPage({ items: [old], nextCursor: null });
  await refresh;

  assert.equal(ui.element('list').children[0].children[1].textContent, 'new');
  assert.equal(ui.element('pageInfo').textContent, '本次音频的转写');
  assert.equal(ui.element('refresh').disabled, false);
});
