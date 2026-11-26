import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const context = vm.createContext({});
vm.runInContext(readFileSync(new URL('./review.js', import.meta.url), 'utf8'), context);
const row = { id: 'xf-1', audio: 'clip.wav', originalAudio: 'full.wav', clipStartOffsetMs: 2400000, clipEndOffsetMs: 2700000, localStartMs: 1000, localEndMs: 2500, teacherText: '参考', correctedText: '校对', reviewed: true };
const plain = (value) => JSON.parse(JSON.stringify(value));

test('final export preserves original offsets, corrected text, and source ID', () => {
  const result = plain(context.exportReviewed([row]))[0];
  assert.equal(result.id, 'xf-1');
  assert.equal(result.audio, 'full.wav');
  assert.equal(result.startMs, 2401000);
  assert.equal(result.endMs, 2402500);
  assert.equal(result.text, '校对');
});

test('unreviewed and empty corrections never silently become human truth', () => {
  assert.throws(() => context.exportReviewed([{ ...row, reviewed: false }]), /未完成/);
  assert.throws(() => context.exportReviewed([{ ...row, correctedText: '' }]), /为空/);
  const result = context.exportReviewed([{ ...row, correctedText: '', exclude: true }]);
  assert.equal(result[0].excluded, true);
  assert.equal(result[0].text, '');
});

test('imports reject duplicate IDs and invalid or out-of-clip offsets', () => {
  assert.throws(() => context.validateRows([row, row]), /唯一/);
  assert.throws(() => context.validateRows([{ ...row, localEndMs: 300001 }]), /摘录范围/);
  assert.throws(() => context.validateRows([{ ...row, localStartMs: -1 }]), /时间/);
  assert.throws(() => context.validateRows([{ ...row, localEndMs: 1000 }]), /结束/);
});

test('playback uses clip offsets or full recording offsets explicitly', () => {
  assert.deepEqual(plain(context.playbackTarget(row, 'clip')), { name: 'clip.wav', startMs: 1000, endMs: 2500 });
  assert.deepEqual(plain(context.playbackTarget(row, 'original')), { name: 'full.wav', startMs: 2401000, endMs: 2402500 });
});
