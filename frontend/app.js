const API_URL = window.API_URL || "http://localhost:8000";

// ---------- DOM refs ----------
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const previewImg = document.getElementById("previewImg");
const dropzoneInner = document.getElementById("dropzoneInner");
const scanOverlay = document.getElementById("scanOverlay");
const analyzeBtn = document.getElementById("analyzeBtn");
const fileHint = document.getElementById("fileHint");
const sampleChips = document.getElementById("sampleChips");

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const errorState = document.getElementById("errorState");
const resultContent = document.getElementById("resultContent");

const gaugeFill = document.getElementById("gaugeFill");
const gaugeScore = document.getElementById("gaugeScore");
const labelBadge = document.getElementById("labelBadge");
const metaFilename = document.getElementById("metaFilename");
const metaDims = document.getElementById("metaDims");
const issuesList = document.getElementById("issuesList");
const featuresGrid = document.getElementById("featuresGrid");

const historyList = document.getElementById("historyList");
const statusDot = document.getElementById("statusDot");
const statusLabel = document.getElementById("statusLabel");

let selectedFile = null;
const GAUGE_CIRC = 2 * Math.PI * 50; // r=50

// ---------- health check ----------
async function checkHealth() {
  try {
    const res = await fetch(`${API_URL}/api/health`);
    const data = await res.json();
    if (data.status === "ok") {
      statusDot.className = "status-dot ok";
      statusLabel.textContent = "API online";
    } else {
      statusDot.className = "status-dot bad";
      statusLabel.textContent = "API degraded";
    }
  } catch (e) {
    statusDot.className = "status-dot bad";
    statusLabel.textContent = "API unreachable";
  }
}

// ---------- file intake ----------
function setFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    fileHint.textContent = "Please choose an image file.";
    return;
  }
  if (file.size > 15 * 1024 * 1024) {
    fileHint.textContent = "File exceeds 15MB limit.";
    return;
  }
  fileHint.textContent = "";
  selectedFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.hidden = false;
  dropzoneInner.hidden = true;
  analyzeBtn.disabled = false;
}

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});
fileInput.addEventListener("change", (e) => setFile(e.target.files[0]));

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  setFile(file);
});

// ---------- sample condition chips ----------
const SAMPLES = [
  { label: "clean", file: "clean.jpg" },
  { label: "blurry", file: "blurry.jpg" },
  { label: "underexposed", file: "underexposed.jpg" },
  { label: "overexposed", file: "overexposed.jpg" },
  { label: "noisy", file: "noisy.jpg" },
  { label: "corrupted", file: "corrupted.jpg" },
  { label: "defective", file: "defective.jpg" },
];
SAMPLES.forEach((s) => {
  const chip = document.createElement("button");
  chip.className = "chip";
  chip.type = "button";
  chip.textContent = s.label;
  chip.addEventListener("click", async () => {
    const res = await fetch(`sample_images/${s.file}`);
    const blob = await res.blob();
    const file = new File([blob], s.file, { type: blob.type || "image/jpeg" });
    setFile(file);
  });
  sampleChips.appendChild(chip);
});

// ---------- analyze ----------
analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  showLoading();
  scanOverlay.hidden = false;

  const form = new FormData();
  form.append("file", selectedFile);

  try {
    const res = await fetch(`${API_URL}/api/analyze`, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      showError(data.detail || `Request failed (${res.status})`);
    } else {
      showResult(data);
      prependHistory(data);
    }
  } catch (e) {
    showError("Could not reach the API. Is the backend running?");
  } finally {
    scanOverlay.hidden = true;
  }
});

function showLoading() {
  emptyState.hidden = true;
  errorState.hidden = true;
  resultContent.hidden = true;
  loadingState.hidden = false;
}

function showError(msg) {
  loadingState.hidden = true;
  resultContent.hidden = true;
  emptyState.hidden = true;
  errorState.hidden = false;
  errorState.textContent = `⚠ ${msg}`;
}

function scoreColor(score) {
  if (score >= 75) return "#57e6c1";
  if (score >= 40) return "#f0b429";
  return "#ef5b5b";
}

function showResult(data) {
  loadingState.hidden = true;
  errorState.hidden = true;
  emptyState.hidden = true;
  resultContent.hidden = false;

  const offset = GAUGE_CIRC - (data.quality_score / 100) * GAUGE_CIRC;
  gaugeFill.style.stroke = scoreColor(data.quality_score);
  requestAnimationFrame(() => {
    gaugeFill.style.strokeDashoffset = offset;
  });
  gaugeScore.textContent = data.quality_score.toFixed(1);

  labelBadge.textContent = data.quality_label;
  labelBadge.className = `label-badge ${data.quality_label}`;
  metaFilename.textContent = data.original_filename;
  metaDims.textContent = `${data.width}×${data.height}px · ${(data.file_size_bytes / 1024).toFixed(0)}KB`;

  issuesList.innerHTML = "";
  if (!data.issues.length) {
    issuesList.innerHTML = `<div class="no-issues">✓ No quality issues detected</div>`;
  } else {
    data.issues.forEach((issue) => {
      const card = document.createElement("div");
      card.className = "issue-card";
      card.innerHTML = `
        <div class="issue-head">
          <span class="issue-type">${issue.type}</span>
          <span class="issue-badges">
            <span class="sev-pill sev-${issue.severity}">${issue.severity}</span>
            <span class="conf-text">${(issue.confidence * 100).toFixed(0)}% conf.</span>
          </span>
        </div>
        <ul class="issue-explain">
          ${issue.explanation.map((e) => `<li>${e}</li>`).join("")}
        </ul>
      `;
      issuesList.appendChild(card);
    });
  }

  featuresGrid.innerHTML = "";
  Object.entries(data.features).forEach(([k, v]) => {
    const cell = document.createElement("div");
    cell.className = "feature-cell";
    cell.innerHTML = `<div class="feature-name">${k.replace(/_/g, " ")}</div><div class="feature-val">${v}</div>`;
    featuresGrid.appendChild(cell);
  });
}

// ---------- history ----------
function prependHistory(data) {
  if (historyList.querySelector(".history-empty")) historyList.innerHTML = "";
  const item = document.createElement("div");
  item.className = "history-item";
  item.innerHTML = `
    <img class="history-thumb" src="${API_URL}${data.image_url}" alt="" />
    <div class="history-meta">
      <div class="history-name">${data.original_filename}</div>
      <div class="history-sub">${data.quality_label}</div>
    </div>
    <div class="history-score" style="color:${scoreColor(data.quality_score)}">${data.quality_score.toFixed(0)}</div>
  `;
  item.addEventListener("click", () => showResult(data));
  historyList.prepend(item);
}

async function loadHistory() {
  try {
    const res = await fetch(`${API_URL}/api/analyses?limit=20`);
    if (!res.ok) return;
    const rows = await res.json();
    if (!rows.length) return;
    historyList.innerHTML = "";
    rows.forEach((r) => {
      const item = document.createElement("div");
      item.className = "history-item";
      item.innerHTML = `
        <img class="history-thumb" src="${API_URL}${r.image_url}" alt="" />
        <div class="history-meta">
          <div class="history-name">${r.original_filename}</div>
          <div class="history-sub">${r.quality_label} · ${r.issue_count} issue(s)</div>
        </div>
        <div class="history-score" style="color:${scoreColor(r.quality_score)}">${r.quality_score.toFixed(0)}</div>
      `;
      item.addEventListener("click", async () => {
        const full = await fetch(`${API_URL}/api/analyses/${r.id}`).then((x) => x.json());
        showResult(full);
      });
      historyList.appendChild(item);
    });
  } catch (e) {
    /* history is best-effort */
  }
}

checkHealth();
loadHistory();
setInterval(checkHealth, 15000);
