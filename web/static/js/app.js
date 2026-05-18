/**
 * app.js — DocMind client logic.
 *
 * Handles:
 *  - PDF drag-and-drop upload
 *  - Document list management
 *  - Multi-turn chat with the RAG API
 *  - Source passage side-panel
 *  - Auto-growing textarea
 */

"use strict";

// ── State ─────────────────────────────────────
const state = {
  documents: {},           // document_id → metadata
  activeDocId: null,
  conversationId: null,
  sending: false,
};

// ── DOM ───────────────────────────────────────
const $  = (id) => document.getElementById(id);
const uploadZone   = $("upload-zone");
const fileInput    = $("file-input");
const uploadProg   = $("upload-progress");
const progressFill = $("progress-fill");
const progressLbl  = $("progress-label");
const docSection   = $("doc-section");
const docList      = $("doc-list");
const messages     = $("messages");
const emptyState   = $("empty-state");
const chatTitle    = $("chat-title");
const docMeta      = $("doc-meta");
const metaPages    = $("meta-pages");
const metaChunks   = $("meta-chunks");
const metaType     = $("meta-type");
const modelBadge   = $("model-badge");
const modelName    = $("model-name");
const msgInput     = $("message-input");
const sendBtn      = $("send-btn");
const sourcePanel  = $("source-panel");
const sourceList   = $("source-list");
const sourceBD     = $("source-backdrop");
const sourceClose  = $("source-close");

// ── Init ──────────────────────────────────────
(async () => {
  await loadHealth();
  await loadDocuments();
  setupUpload();
  setupChat();
  setupSources();
})();

async function loadHealth() {
  try {
    const h = await api("/health");
    if (h.has_api_key) {
      modelBadge.removeAttribute("hidden");
      modelName.textContent = h.llm_provider === "openai"
        ? "GPT-4o-mini" : "Claude";
    }
  } catch (_) {}
}

async function loadDocuments() {
  try {
    const { documents } = await api("/documents");
    documents.forEach(d => {
      state.documents[d.document_id] = d;
    });
    renderDocList();
  } catch (_) {}
}

// ── Upload ────────────────────────────────────

function setupUpload() {
  uploadZone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files[0]) uploadFile(fileInput.files[0]);
  });
  uploadZone.addEventListener("dragover", e => { e.preventDefault(); uploadZone.classList.add("drag-over"); });
  uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("drag-over"));
  uploadZone.addEventListener("drop", e => {
    e.preventDefault();
    uploadZone.classList.remove("drag-over");
    const f = e.dataTransfer.files[0];
    if (f) uploadFile(f);
  });
}

async function uploadFile(file) {
  const allowed = [".pdf", ".txt", ".md", ".docx"];
  const ext = "." + file.name.split(".").pop().toLowerCase();
  if (!allowed.includes(ext)) {
    alert(`Unsupported file type. Allowed: ${allowed.join(", ")}`);
    return;
  }

  uploadZone.hidden = true;
  uploadProg.removeAttribute("hidden");

  // Animate progress bar
  let pct = 0;
  const steps = [
    [20, "Parsing document…"],
    [50, "Chunking text…"],
    [75, "Embedding chunks…"],
    [92, "Storing vectors…"],
  ];
  let stepIdx = 0;
  const tick = setInterval(() => {
    if (stepIdx < steps.length) {
      [pct, progressLbl.textContent] = steps[stepIdx++];
      progressFill.style.width = pct + "%";
    }
  }, 600);

  const form = new FormData();
  form.append("file", file);

  try {
    const doc = await api("/documents/upload", { method: "POST", body: form });
    clearInterval(tick);
    progressFill.style.width = "100%";
    progressLbl.textContent = "Done!";

    state.documents[doc.document_id] = doc;
    renderDocList();

    setTimeout(() => {
      uploadProg.hidden = true;
      uploadZone.removeAttribute("hidden");
      progressFill.style.width = "0%";
    }, 800);

    selectDocument(doc.document_id);
  } catch (e) {
    clearInterval(tick);
    alert("Upload failed: " + (e.message || "Unknown error"));
    uploadProg.hidden = true;
    uploadZone.removeAttribute("hidden");
  }

  fileInput.value = "";
}

// ── Document list ─────────────────────────────

function renderDocList() {
  const docs = Object.values(state.documents);
  if (docs.length === 0) {
    docSection.hidden = true;
    return;
  }
  docSection.removeAttribute("hidden");
  docList.innerHTML = "";
  docs.forEach(d => {
    const el = document.createElement("div");
    el.className = "doc-item" + (d.document_id === state.activeDocId ? " active" : "");
    el.dataset.id = d.document_id;
    const icon = d.file_type === "pdf" ? "📄" : d.file_type === "docx" ? "📝" : "📃";
    el.innerHTML = `
      <span class="doc-icon">${icon}</span>
      <div class="doc-info">
        <div class="doc-name" title="${escHtml(d.filename)}">${escHtml(d.filename)}</div>
        <div class="doc-detail">${d.chunk_count} chunks · ${d.page_count} pages</div>
      </div>
      <button class="doc-delete" data-id="${d.document_id}" title="Delete">✕</button>
    `;
    el.addEventListener("click", (e) => {
      if (e.target.classList.contains("doc-delete")) return;
      selectDocument(d.document_id);
    });
    el.querySelector(".doc-delete").addEventListener("click", (e) => {
      e.stopPropagation();
      deleteDocument(d.document_id);
    });
    docList.appendChild(el);
  });
}

async function deleteDocument(id) {
  if (!confirm("Delete this document and all its data?")) return;
  try {
    await api(`/documents/${id}`, { method: "DELETE" });
    delete state.documents[id];
    if (state.activeDocId === id) {
      state.activeDocId = null;
      state.conversationId = null;
      chatTitle.textContent = "Select a document to begin";
      docMeta.hidden = true;
      modelBadge.hidden = true;
      messages.innerHTML = "";
      messages.appendChild(emptyState);
      emptyState.removeAttribute("hidden");
      msgInput.disabled = true;
      sendBtn.disabled = true;
    }
    renderDocList();
  } catch (_) {}
}

function selectDocument(id) {
  state.activeDocId = id;
  state.conversationId = null;
  renderDocList();

  const doc = state.documents[id];
  chatTitle.textContent = doc.filename;
  metaPages.textContent = doc.page_count + " pages";
  metaChunks.textContent = doc.chunk_count + " chunks";
  metaType.textContent = doc.file_type.toUpperCase();
  docMeta.removeAttribute("hidden");
  modelBadge.removeAttribute("hidden");

  // Clear messages
  messages.innerHTML = "";
  emptyState.removeAttribute("hidden");
  messages.appendChild(emptyState);
  emptyState.hidden = true;

  // Add welcome message
  appendMessage("assistant", `I've loaded **${doc.filename}**. Ask me anything about it!`, [], null);

  msgInput.disabled = false;
  sendBtn.disabled = false;
  msgInput.focus();
}

// ── Chat ──────────────────────────────────────

function setupChat() {
  sendBtn.addEventListener("click", sendMessage);
  msgInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
  // Auto-grow textarea
  msgInput.addEventListener("input", () => {
    msgInput.style.height = "auto";
    msgInput.style.height = Math.min(msgInput.scrollHeight, 140) + "px";
  });
}

async function sendMessage() {
  const text = msgInput.value.trim();
  if (!text || state.sending || !state.activeDocId) return;

  state.sending = true;
  sendBtn.disabled = true;
  msgInput.disabled = true;
  msgInput.value = "";
  msgInput.style.height = "auto";

  appendMessage("user", text, [], null);
  const typingEl = appendTyping();

  try {
    const data = await api("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        document_id: state.activeDocId,
        conversation_id: state.conversationId,
      }),
    });

    state.conversationId = data.conversation_id;
    typingEl.remove();
    appendMessage("assistant", data.answer, data.sources, data);
  } catch (e) {
    typingEl.remove();
    appendMessage("assistant", `⚠️ Error: ${e.message || "Something went wrong."}`, [], null);
  } finally {
    state.sending = false;
    sendBtn.disabled = false;
    msgInput.disabled = false;
    msgInput.focus();
  }
}

function appendMessage(role, text, sources, meta) {
  // Hide empty state on first message
  emptyState.hidden = true;

  const el = document.createElement("div");
  el.className = `msg ${role}`;

  const avatar = role === "user" ? "U" : "◎";
  const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });

  // Render **bold** markdown
  const rendered = renderMarkdown(text);

  let footer = `<span class="msg-time">${time}</span>`;
  if (sources && sources.length > 0) {
    footer += `<button class="btn-sources">View ${sources.length} sources</button>`;
  }
  if (meta && !meta.demo_mode) {
    footer += `<span class="msg-timing">⚡ ${meta.retrieval_time_ms}ms retrieval · ${meta.generation_time_ms}ms gen</span>`;
  }

  el.innerHTML = `
    <div class="msg-avatar">${avatar}</div>
    <div class="msg-body">
      <div class="msg-text">${rendered}</div>
      <div class="msg-footer">${footer}</div>
    </div>
  `;

  // Source button
  if (sources && sources.length > 0) {
    el.querySelector(".btn-sources").addEventListener("click", () => openSources(sources));
  }

  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;
  return el;
}

function appendTyping() {
  const el = document.createElement("div");
  el.className = "msg assistant";
  el.innerHTML = `
    <div class="msg-avatar">◎</div>
    <div class="msg-body">
      <div class="msg-text typing-dots">
        <span></span><span></span><span></span>
      </div>
    </div>
  `;
  messages.appendChild(el);
  messages.scrollTop = messages.scrollHeight;
  return el;
}

// ── Source panel ─────────────────────────────

function setupSources() {
  sourceClose.addEventListener("click", closeSources);
  sourceBD.addEventListener("click", closeSources);
}

function openSources(sources) {
  sourceList.innerHTML = "";
  sources.forEach((s, i) => {
    const el = document.createElement("div");
    el.className = "source-item";
    el.innerHTML = `
      <div class="source-item-header">
        <span class="source-chunk-id">Chunk ${s.chunk_index + 1}</span>
        <span class="source-score">${(s.score * 100).toFixed(0)}% match</span>
      </div>
      <div class="source-text">${escHtml(s.text_snippet)}</div>
    `;
    sourceList.appendChild(el);
  });
  sourcePanel.removeAttribute("hidden");
  sourceBD.removeAttribute("hidden");
}

function closeSources() {
  sourcePanel.hidden = true;
  sourceBD.hidden = true;
}

// ── Utilities ─────────────────────────────────

async function api(path, opts = {}) {
  const res = await fetch(`/api${path}`, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function escHtml(str) {
  return String(str).replace(/[&<>"']/g, c =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
  );
}

function renderMarkdown(text) {
  // Bold **text**
  let html = escHtml(text)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    .replace(/`(.+?)`/g, `<code style="background:#f3f0e8;padding:1px 5px;border-radius:3px;font-family:var(--font-mono);font-size:13px">$1</code>`)
    .replace(/\[Chunk (\d+)\]/g, `<span style="background:var(--teal-l);color:var(--teal);padding:1px 6px;border-radius:4px;font-size:12px;font-family:var(--font-mono)">[Chunk $1]</span>`);
  return html;
}
