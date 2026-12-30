const DEFAULT_SETTINGS = {
  pageSize: 8,
  vertical: false,
  userLearningEnabled: true,
};

const pageSizeEl = document.getElementById("page-size");
const verticalEl = document.getElementById("vertical");
const userLearningEl = document.getElementById("user-learning");
const saveBtn = document.getElementById("save-btn");
const saveStatus = document.getElementById("save-status");
const clearDictBtn = document.getElementById("clear-dict-btn");
const clearStatus = document.getElementById("clear-status");

async function loadSettings() {
  const data = await chrome.storage.local.get(DEFAULT_SETTINGS);
  pageSizeEl.value = String(data.pageSize);
  verticalEl.value = String(Boolean(data.vertical));
  userLearningEl.checked = Boolean(data.userLearningEnabled);
}

saveBtn.addEventListener("click", async () => {
  const pageSize = Math.min(10, Math.max(4, Number(pageSizeEl.value) || 8));
  const vertical = verticalEl.value === "true";
  const userLearningEnabled = userLearningEl.checked;
  await chrome.storage.local.set({ pageSize, vertical, userLearningEnabled });
  pageSizeEl.value = String(pageSize);
  saveStatus.textContent = "保存しました";
  setTimeout(() => { saveStatus.textContent = ""; }, 2000);
});

clearDictBtn.addEventListener("click", () => {
  const req = indexedDB.deleteDatabase("japanese_ime_user_dict");
  req.onsuccess = () => {
    clearStatus.textContent = "消去しました";
    setTimeout(() => { clearStatus.textContent = ""; }, 2000);
  };
  req.onerror = () => {
    clearStatus.textContent = "消去に失敗しました";
  };
});

loadSettings();
