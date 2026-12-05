// 回归：后端整份替换剧本后，撤销栈里的旧副本必须作废。
// 否则合成完成后按一次撤销就会把「无配音引用」的旧剧本标脏并保存回磁盘。
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const frontend = fileURLToPath(new URL('../frontend/', import.meta.url));
const require = createRequire(path.join(frontend, 'package.json'));
const ts = require('typescript');
const clone = (v) => JSON.parse(JSON.stringify(v));

function makeStore(initializer) {
  let state;
  const get = () => state;
  const set = (value) => {
    const partial = typeof value === 'function' ? value(state) : value;
    state = { ...state, ...partial };
  };
  const store = (selector) => selector(state);
  store.getState = get;
  store.setState = set;
  state = initializer(set, get);
  return store;
}

function loadTs(file, mocks) {
  const source = fs.readFileSync(file, 'utf8');
  const js = ts.transpileModule(source, {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const module = { exports: {} };
  const localRequire = (id) => {
    if (id in mocks) return mocks[id];
    if (id === 'zustand') return { create: makeStore };
    if (id.startsWith('.')) {
      const base = path.resolve(path.dirname(file), id);
      for (const ext of ['.ts', '.tsx', '/index.ts']) {
        if (fs.existsSync(base + ext)) return loadTs(base + ext, mocks);
      }
    }
    throw new Error(`Unexpected import ${id} from ${file}`);
  };
  vm.runInNewContext(
    js,
    {
      module, exports: module.exports, require: localRequire, console, Date, Math, Set, Map,
      Promise, setTimeout, clearTimeout, crypto: globalThis.crypto,
      window: { setInterval, clearInterval, setTimeout, clearTimeout },
    },
    { filename: file },
  );
  return module.exports;
}

function segment(overrides = {}) {
  return {
    id: 0, start: 0, end: 2, speaker: 'A', orig_text: 'どうしたんです？',
    target_text: '怎么了？', target_lang: 'zh', words: [], emotion: 'neutral',
    alignment_needs_review: true, speaker_needs_review: true, segment_timing_needs_review: true,
    keep_original: false, speed_factor: 1, status: 'pending', tts_wav: null,
    actual_duration: null, applied_speed_factor: null, ...overrides,
  };
}

function script(ready = false) {
  return {
    project_id: 'mock-project', mode: 'video_dubbing', source_lang: 'ja', glossary: {},
    characters: { A: { display_name: 'A', emotion_refs: {} } },
    media: { duration: 5, source_video: '/workspace/mock/input.mp4', vocals_wav: '/workspace/mock/dialogue.wav' },
    segments: [segment(ready ? {
      status: 'ready', tts_wav: '/workspace/mock/tts/seg_0000.wav', actual_duration: 1.8,
      applied_speed_factor: 0.97, target_text: '到底怎么了？',
    } : {})],
  };
}

function boot(apiOverrides = {}) {
  const api = new Proxy({
    saveProjectScript: async (s) => clone(s),
    synthesizeSegments: async (id, ids) => ({
      script: script(true), synthesized_ids: ids, overflow_segments: [], errors: [],
    }),
    translateProject: async () => ({
      script: script(true), translated_ids: [0], skipped_count: 0, errors: [],
    }),
    ...apiOverrides,
  }, { get: (target, key) => (key in target ? target[key] : async () => ({})) });

  const { useProjectStore } = loadTs(path.join(frontend, 'src/store/useProjectStore.ts'), {
    '../services/api': api,
  });
  useProjectStore.setState({
    script: script(), mode: 'video_dubbing', backendStatus: 'online', isDirty: false,
    isLoading: false, isSynthesizing: false, isExporting: false, error: null,
    pastScripts: [], futureScripts: [], lastUndoMergeKey: null,
    selectedSegmentId: 0, selectedSegmentIds: [0],
  });
  return useProjectStore;
}

// 本地编辑必须仍然可撤销，清空只针对后端整份替换。
{
  const store = boot();
  store.getState().confirmAllPendingReviews();
  assert.equal(store.getState().pastScripts.length, 1);
  assert.equal(store.getState().undo(), true);
  assert.equal(store.getState().script.segments[0].speaker_needs_review, true);
}

// setScript：工作流管线在合成/翻译/导出后走的入口。
{
  const store = boot();
  store.getState().confirmAllPendingReviews();
  assert.equal(store.getState().pastScripts.length, 1);
  store.getState().setScript(script(true));
  assert.equal(store.getState().pastScripts.length, 0);
  assert.equal(store.getState().futureScripts.length, 0);
  assert.equal(store.getState().undo(), false);
  assert.equal(store.getState().script.segments[0].tts_wav, '/workspace/mock/tts/seg_0000.wav');
}

// synthesizeSegment：项目页自己的合成入口。
{
  const store = boot();
  store.getState().confirmAllPendingReviews();
  const res = await store.getState().synthesizeSegment([0]);
  assert.equal(res.simulated, false);
  assert.equal(store.getState().pastScripts.length, 0);
  assert.equal(store.getState().undo(), false);
  assert.equal(store.getState().script.segments[0].status, 'ready');
}

// retranslate：后端重写译文后同样不能让撤销退回旧剧本。
{
  const store = boot();
  store.getState().confirmAllPendingReviews();
  await store.getState().retranslate();
  assert.equal(store.getState().pastScripts.length, 0);
  assert.equal(store.getState().undo(), false);
  assert.equal(store.getState().script.segments[0].target_text, '到底怎么了？');
}

console.log('verify_project_store_history: 4 checks passed');