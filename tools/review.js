function validateRows(rows) {
  if (!Array.isArray(rows) || !rows.length) throw new Error('校验数据不能为空');
  const ids = new Set();
  return rows.map((row) => {
    if (!row || typeof row.id !== 'string' || !row.id || ids.has(row.id)) throw new Error('ID 必须非空且唯一');
    ids.add(row.id);
    for (const key of ['audio', 'originalAudio', 'teacherText']) {
      if (typeof row[key] !== 'string' || (key !== 'teacherText' && !row[key])) throw new Error(`无效字段 ${key}`);
    }
    for (const key of ['clipStartOffsetMs', 'localStartMs', 'localEndMs']) {
      if (!Number.isSafeInteger(row[key]) || row[key] < 0) throw new Error(`无效毫秒时间 ${key}`);
    }
    if (row.localEndMs <= row.localStartMs) throw new Error('结束必须晚于开始');
    if (!Number.isSafeInteger(row.clipStartOffsetMs + row.localEndMs)) throw new Error('原录音时间超出安全范围');
    if (row.exclude != null && typeof row.exclude !== 'boolean') throw new Error('排除状态必须为布尔值');
    if (row.clipEndOffsetMs != null && (!Number.isSafeInteger(row.clipEndOffsetMs) || row.clipEndOffsetMs < row.clipStartOffsetMs + row.localEndMs)) throw new Error('时间超出摘录范围');
    if (row.correctedText != null && typeof row.correctedText !== 'string') throw new Error('校对文字必须为文本');
    if (row.notes != null && typeof row.notes !== 'string') throw new Error('备注必须为文本');
    if (row.correctedSpeaker != null && typeof row.correctedSpeaker !== 'string') throw new Error('说话人必须为文本');
    if (![undefined, false, true, '', 'yes'].includes(row.reviewed)) throw new Error('校验完成状态无效');
    return { ...row, correctedText: row.correctedText ?? '', correctedSpeaker: row.correctedSpeaker ?? '', notes: row.notes ?? '', reviewed: row.reviewed === true || row.reviewed === 'yes' };
  });
}

function exportReviewed(rows) {
  const checked = validateRows(rows);
  if (checked.some((r) => !r.reviewed)) throw new Error('仍有未完成记录，请先逐条确认（草稿可随时导出）');
  return checked.map((r) => {
    if (!r.correctedText.trim() && !r.exclude) throw new Error(`${r.id} 校对文字为空；非语音请明确勾选排除`);
    return {
      id: r.id, audio: r.originalAudio,
      startMs: r.clipStartOffsetMs + r.localStartMs,
      endMs: r.clipStartOffsetMs + r.localEndMs,
      text: r.exclude ? '' : r.correctedText.trim(),
      speakerLabel: r.correctedSpeaker.trim() || null,
      reviewed: true, excluded: Boolean(r.exclude), notes: r.notes,
      clipAudio: r.audio, clipStartOffsetMs: r.clipStartOffsetMs,
      teacherText: r.teacherText, crossesClipBoundary: Boolean(r.crossesClipBoundary),
    };
  });
}

function playbackTarget(row, mode) {
  return mode === 'original'
    ? { name: row.originalAudio, startMs: row.clipStartOffsetMs + row.localStartMs, endMs: row.clipStartOffsetMs + row.localEndMs }
    : { name: row.audio, startMs: row.localStartMs, endMs: row.localEndMs };
}

if (typeof document !== 'undefined') {
  const $ = (id) => document.getElementById(id);
  const key = 'qarecorder-human-review-v1';
  let rows = [];
  let urls = new Map();
  let activeUrl = null;
  let stopAt = null;
  let playVersion = 0;
  const status = (message) => { $('status').textContent = message; };
  const summary = () => `${rows.filter((r) => r.reviewed).length}/${rows.length} 条已确认`;

  function save() {
    try {
      localStorage.setItem(key, JSON.stringify({ version: 1, rows, savedAt: new Date().toISOString() }));
      status(`已暂存：${summary()}。音频需重新选择；建议导出草稿备份。`);
    } catch (e) { status(`暂存失败，请立即导出草稿：${e.message}`); }
  }
  function download(name, text, type) {
    const url = URL.createObjectURL(new Blob([text], { type }));
    const a = document.createElement('a');
    a.href = url; a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function field(label, input) {
    const el = document.createElement('label');
    el.append(document.createTextNode(label + ' '), input);
    return el;
  }
  function input(type, value) {
    const el = document.createElement('input');
    el.type = type;
    if (type === 'checkbox') el.checked = Boolean(value); else el.value = value;
    return el;
  }
  async function play(row) {
    const version = ++playVersion;
    const target = playbackTarget(row, $('mode').value);
    const url = urls.get(target.name);
    if (!url) { status(`请先选择音频：${target.name}`); return; }
    const player = $('player');
    player.pause(); stopAt = null;
    try {
      if (activeUrl !== url) {
        await new Promise((resolve, reject) => {
          const cleanup = () => { clearTimeout(timer); player.removeEventListener('loadedmetadata', ready); player.removeEventListener('error', error); };
          const ready = () => { cleanup(); resolve(); };
          const error = () => { cleanup(); reject(new Error('音频加载失败')); };
          const timer = setTimeout(() => { cleanup(); reject(new Error('音频加载超时')); }, 15000);
          player.addEventListener('loadedmetadata', ready);
          player.addEventListener('error', error);
          player.src = url;
        });
        if (version !== playVersion) return;
        activeUrl = url;
      }
      if (version !== playVersion) return;
      if (target.startMs >= player.duration * 1000 || target.endMs > player.duration * 1000 + 100) throw new Error('offset 超出音频时长，请检查文件与时间');
      player.currentTime = target.startMs / 1000;
      stopAt = target.endMs / 1000;
      await player.play();
      status(`${row.id}：${target.name} @ ${target.startMs}ms（原录音 ${row.clipStartOffsetMs + row.localStartMs}ms）`);
    } catch (e) { if (version === playVersion) status('播放失败：' + e.message); }
  }
  $('player').ontimeupdate = () => {
    if (stopAt != null && $('player').currentTime >= stopAt) { $('player').pause(); stopAt = null; }
  };
  function render() {
    $('rows').replaceChildren();
    for (const row of rows) {
      const card = document.createElement('article');
      const button = document.createElement('button');
      button.textContent = `${row.id} ▶ 原录音 ${row.clipStartOffsetMs + row.localStartMs}–${row.clipStartOffsetMs + row.localEndMs} ms`;
      button.onclick = () => play(row);
      const info = document.createElement('div');
      info.textContent = `${row.audio} ｜摘录内 ${row.localStartMs}–${row.localEndMs} ms`;
      const teacher = document.createElement('p');
      teacher.className = 'teacher'; teacher.textContent = '教师参考：' + row.teacherText;
      card.append(button, info, teacher);
      if (row.crossesClipBoundary) {
        const warning = document.createElement('p'); warning.className = 'warning';
        warning.textContent = '跨摘录边界：参考文字含摘录外内容。只校对摘录内可听到的文字，并检查时间。';
        card.append(warning);
      }
      const times = document.createElement('div'); times.className = 'times';
      for (const [name, label] of [['localStartMs', '摘录内开始 ms'], ['localEndMs', '摘录内结束 ms']]) {
        const el = input('number', row[name]); el.min = '0'; el.step = '1';
        el.onchange = () => {
          const candidate = { ...row, [name]: Number(el.value), reviewed: false };
          try { validateRows([candidate]); Object.assign(row, candidate); save(); render(); }
          catch (e) { el.value = row[name]; status(e.message); }
        };
        times.append(field(label, el));
      }
      const corrected = document.createElement('textarea'); corrected.value = row.correctedText;
      const speaker = input('text', row.correctedSpeaker);
      const notes = input('text', row.notes);
      const reviewed = input('checkbox', row.reviewed);
      const excluded = input('checkbox', row.exclude);
      const changed = () => { row.reviewed = false; reviewed.checked = false; save(); };
      corrected.oninput = () => { row.correctedText = corrected.value; changed(); };
      speaker.oninput = () => { row.correctedSpeaker = speaker.value; changed(); };
      notes.oninput = () => { row.notes = notes.value; save(); };
      excluded.onchange = () => { row.exclude = excluded.checked; changed(); };
      reviewed.onchange = () => {
        if (reviewed.checked && !row.exclude && !row.correctedText.trim()) { reviewed.checked = false; status('请先填写校对文字；非语音需明确排除'); return; }
        row.reviewed = reviewed.checked; save();
      };
      const copy = document.createElement('button'); copy.textContent = '复制教师文字到校对框（仍需听音确认）';
      copy.onclick = () => { corrected.value = row.teacherText; row.correctedText = row.teacherText; changed(); };
      card.append(times, copy, field('人工校对文字', corrected), field('人工说话人（可空）', speaker), field('备注／听不清说明', notes), field('非语音／教师误检，明确排除', excluded), field('已听音校对并确认', reviewed));
      $('rows').append(card);
    }
  }
  $('data').onchange = async () => {
    const file = $('data').files[0]; if (!file) return;
    try {
      const text = (await file.text()).replace(/^\uFEFF/, '');
      let parsed;
      try { const value = JSON.parse(text); parsed = Array.isArray(value) ? value : value.rows; }
      catch { parsed = text.split(/\r?\n/).filter((s) => s.trim()).map((s) => JSON.parse(s)); }
      const next = validateRows(parsed);
      if (rows.length && !confirm('替换当前校验记录？请先导出草稿备份。')) return;
      rows = next; render(); save();
    } catch (e) { status('导入失败，原数据保留：' + e.message); }
    finally { $('data').value = ''; }
  };
  $('audio').onchange = () => {
    ++playVersion; $('player').pause(); $('player').removeAttribute('src'); $('player').load(); activeUrl = null; stopAt = null;
    for (const url of urls.values()) URL.revokeObjectURL(url);
    urls = new Map();
    for (const file of $('audio').files) {
      if (urls.has(file.name)) URL.revokeObjectURL(urls.get(file.name));
      urls.set(file.name, URL.createObjectURL(file));
    }
    status(`已选择 ${urls.size} 个音频；${summary()}`);
  };
  $('save').onclick = save;
  $('draft').onclick = () => download('human-review-draft.json', JSON.stringify({ version: 1, rows }, null, 2), 'application/json');
  $('export').onclick = () => {
    try {
      const result = exportReviewed(rows);
      download('human-reviewed.jsonl', result.map((r) => JSON.stringify(r)).join('\n') + '\n', 'application/x-ndjson');
      status(`已导出 ${result.length} 条人工记录（含明确排除项），offset 为原录音毫秒。`);
    } catch (e) { status('不能导出最终结果：' + e.message); }
  };
  $('add').onclick = () => {
    if (!rows.length) { status('请先导入校验数据'); return; }
    const id = prompt('输入漏句所属摘录中的任意现有 ID（继承音频和摘录起点）');
    const parent = rows.find((r) => r.id === id); if (!parent) { status('未找到 ID，未添加'); return; }
    let suffix = 1; while (rows.some((r) => r.id === `manual-${suffix}`)) suffix++;
    rows.push({ ...parent, id: `manual-${suffix}`, teacherText: '', correctedText: '', correctedSpeaker: '', notes: '人工补充漏句，请设置起止时间', reviewed: false, exclude: false, crossesClipBoundary: false });
    render(); save();
  };
  window.addEventListener('beforeunload', (event) => {
    if (rows.length) { event.preventDefault(); event.returnValue = ''; }
  });
  try {
    const text = localStorage.getItem(key);
    if (text) { rows = validateRows(JSON.parse(text).rows); render(); status(`已恢复暂存：${summary()}。请重新选择音频。`); }
  } catch (e) { status('暂存恢复失败；请导入备份草稿：' + e.message); }
}
