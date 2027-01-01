// ChromeOS IME Service Worker (Manifest V3)
// Bridges chrome.input.ime events to SpanExpandEngineWasm + sql.js + Romaji + UserDictStore.

import initWasm, { SpanExpandEngineWasm } from "./pkg/japanese_ime_wasm.js";
import { romajiToHiragana } from "./romaji.js";
import { SqlJsDictAdapter } from "./sql_adapter.js";
import { UserDictStore } from "./user_dict.js";

const ENGINE_ID = "japanese_ime_wasm";
const userDict = new UserDictStore();

let engine = null;
let contextId = null;
let rawBuffer = ""; // Raw romaji/input buffer
let composingKana = "";
let candidates = [];
let selectedIndex = 0;
let lastCommitted = "";

async function ensureEngineInitialized() {
  if (engine) return engine;

  await initWasm();
  await userDict.open().catch(() => {});

  // Assumes sql-wasm.js is bundled in chromeos-ext/vendor/
  if (typeof initSqlJs !== "function") {
    throw new Error("initSqlJs is not loaded. Place sql.js in chromeos-ext/vendor/.");
  }
  const SQL = await initSqlJs({
    locateFile: (file) => chrome.runtime.getURL(`vendor/${file}`),
  });

  const [modelBuf, spanDbBuf, rerankerDbBuf] = await Promise.all([
    fetch(chrome.runtime.getURL("assets/kana_seg_v3_conv1d.bin")).then((r) => r.arrayBuffer()),
    fetch(chrome.runtime.getURL("assets/span_dict.db")).then((r) => r.arrayBuffer()),
    fetch(chrome.runtime.getURL("assets/reranker_dict.db")).then((r) => r.arrayBuffer()),
  ]);

  const spanDb = new SQL.Database(new Uint8Array(spanDbBuf));
  const rerankerDb = new SQL.Database(new Uint8Array(rerankerDbBuf));
  const adapter = new SqlJsDictAdapter(spanDb, rerankerDb);

  engine = new SpanExpandEngineWasm(
    new Uint8Array(modelBuf),
    ...adapter.toWasmCallbacks()
  );
  return engine;
}

function promoteUserLearned(reading, list) {
  const preferred = userDict.getPreferred(reading);
  if (preferred.length === 0) return list;
  const preferredSet = new Set(preferred);
  const promoted = preferred.map((text) => ({
    text,
    total_cost: 0,
    segments: [{ reading, surface: text, priority: 10001, role_flag: 128, is_unk: false }],
  }));
  const rest = list.filter((c) => !preferredSet.has(c.text));
  return [...promoted, ...rest].slice(0, 8);
}

function renderCandidates() {
  if (contextId === null) return;
  chrome.input.ime.setCandidateWindowProperties({
    engineID: ENGINE_ID,
    properties: {
      visible: candidates.length > 0,
      cursorVisible: true,
      vertical: false,
      pageSize: 8,
    },
  });
  chrome.input.ime.setCandidates({
    contextID: contextId,
    candidates: candidates.map((c, idx) => ({
      candidate: c.text,
      id: idx,
      label: String(idx + 1),
    })),
  });
  if (candidates.length > 0) {
    chrome.input.ime.setCursorPosition({
      contextID: contextId,
      candidateID: selectedIndex,
    });
  }
}

const CONVERSION_DEBOUNCE_MS = 25;
let activeConversionId = 0;
let conversionTimer = null;

function cancelPendingConversion() {
  activeConversionId += 1;
  if (conversionTimer !== null) {
    clearTimeout(conversionTimer);
    conversionTimer = null;
  }
}

function updateCompositionAndCandidates() {
  if (contextId === null) return;

  cancelPendingConversion();
  const conversionId = activeConversionId;
  const { kana, pending } = romajiToHiragana(rawBuffer);
  composingKana = kana + pending;
  selectedIndex = 0;

  if (!composingKana) {
    chrome.input.ime.clearComposition({ contextID: contextId });
    candidates = [];
    renderCandidates();
    return;
  }

  // 未確定文字（composition）はキー打鍵ごとに即時更新
  chrome.input.ime.setComposition({
    contextID: contextId,
    text: composingKana,
    cursor: composingKana.length,
  });

  if (!engine || kana.length === 0) {
    candidates = promoteUserLearned(composingKana, [
      { text: composingKana, total_cost: 0, segments: [] },
    ]);
    renderCandidates();
    return;
  }

  // 候補変換はデバウンスして連続キー入力中の不要な WASM 実行を抑止
  conversionTimer = setTimeout(() => {
    conversionTimer = null;
    if (conversionId !== activeConversionId || contextId === null) return;
    try {
      const json = engine.convert_json(kana, lastCommitted || undefined, 8);
      if (conversionId !== activeConversionId) return;
      candidates = promoteUserLearned(kana, JSON.parse(json));
    } catch (err) {
      if (conversionId !== activeConversionId) return;
      console.error("WASM convert_json failed:", err);
      candidates = [{ text: composingKana, total_cost: 0, segments: [] }];
    }

    if (conversionId !== activeConversionId) return;
    renderCandidates();
  }, CONVERSION_DEBOUNCE_MS);
}

function flushTrailingN(raw) {
  if (raw.endsWith("n") && !raw.endsWith("nn")) {
    return raw + "n";
  }
  return raw;
}

function commitCandidate(text) {
  if (contextId === null) return;
  const { kana } = romajiToHiragana(flushTrailingN(rawBuffer));
  const reading = kana || composingKana;
  chrome.input.ime.commitText({
    contextID: contextId,
    text,
  });
  if (reading && text) {
    userDict.record(reading, text);
  }
  lastCommitted = text;
  rawBuffer = "";
  composingKana = "";
  candidates = [];
  selectedIndex = 0;
  updateCompositionAndCandidates();
}

chrome.input.ime.onActivate.addListener((_engineID) => {
  ensureEngineInitialized().catch((err) => {
    console.error("Failed to initialize IME engine:", err);
  });
});

chrome.input.ime.onFocus.addListener((context) => {
  contextId = context.contextID;
});

chrome.input.ime.onBlur.addListener((_ctxId) => {
  contextId = null;
  rawBuffer = "";
  composingKana = "";
  candidates = [];
  selectedIndex = 0;
});

chrome.input.ime.onReset.addListener(() => {
  rawBuffer = "";
  composingKana = "";
  candidates = [];
  selectedIndex = 0;
  updateCompositionAndCandidates();
});

chrome.input.ime.onCandidateClicked.addListener((_engineID, candidateID, _button) => {
  const chosen = candidates[candidateID];
  if (chosen) {
    commitCandidate(chosen.text);
  }
});

chrome.input.ime.onKeyEvent.addListener((_engineID, keyData) => {
  if (keyData.type !== "keydown") return false;
  if (contextId === null) return false;

  if (keyData.key === "Backspace" && rawBuffer.length > 0) {
    rawBuffer = rawBuffer.slice(0, -1);
    updateCompositionAndCandidates();
    return true;
  }

  if ((keyData.key === "ArrowDown" || keyData.key === "Tab" || keyData.key === " ") && candidates.length > 0) {
    selectedIndex = (selectedIndex + 1) % candidates.length;
    renderCandidates();
    return true;
  }

  if (keyData.key === "ArrowUp" && candidates.length > 0) {
    selectedIndex = (selectedIndex - 1 + candidates.length) % candidates.length;
    renderCandidates();
    return true;
  }

  if (keyData.key === "Enter" && composingKana.length > 0) {
    // 確定前に末尾の単独 'n' を 'ん' として再変換する
    const flushed = flushTrailingN(rawBuffer);
    if (flushed !== rawBuffer) {
      rawBuffer = flushed;
      updateCompositionAndCandidates();
    }
    const chosen = candidates[selectedIndex] || candidates[0];
    commitCandidate(chosen ? chosen.text : composingKana);
    return true;
  }

  // 候補表示中の数字キー (1..8) で直接確定
  if (
    candidates.length > 0 &&
    !keyData.ctrlKey &&
    !keyData.altKey &&
    keyData.key >= "1" &&
    keyData.key <= "8"
  ) {
    const idx = Number(keyData.key) - 1;
    if (idx < candidates.length && rawBuffer.length > 0) {
      commitCandidate(candidates[idx].text);
      return true;
    }
  }

  if (keyData.key === "Escape" && rawBuffer.length > 0) {
    rawBuffer = "";
    composingKana = "";
    candidates = [];
    selectedIndex = 0;
    updateCompositionAndCandidates();
    return true;
  }

  if (keyData.key.length === 1 && !keyData.ctrlKey && !keyData.altKey) {
    rawBuffer += keyData.key;
    updateCompositionAndCandidates();
    return true;
  }

  return false;
});
