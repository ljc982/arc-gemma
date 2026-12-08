"use strict";

const $ = (id) => document.getElementById(id);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
const state = {
  view: "overview",
  status: null,
  stats: null,
  xray: null,
  xrayBuilt: false,
  streaming: false,
  abort: null,
  messages: [],
  lastError: 0,
};

const fmt = (v, d = 1) => (v === null || v === undefined || Number.isNaN(Number(v)))
  ? "—" : Number(v).toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
const int = (v) => (v === null || v === undefined) ? "—" : Math.round(Number(v)).toLocaleString();
const pct = (v) => `${Math.round((Number(v) || 0) * 100)}%`;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function toast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove("show"), 4200);
}

async function fetchJSON(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json();
}

function setView(view) {
  state.view = view;
  $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  $("view-title").textContent = view;
  if (view === "xray") buildXray();
}

function tickClock() {
  const d = new Date();
  $("clock").textContent = d.toLocaleTimeString([], { hour12: false });
}

// ------------------------------------------------------------------ chart
function drawSpark(canvas, values, color) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 200, h = canvas.clientHeight || 44;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  c.clearRect(0, 0, w, h);
  if (!values || values.length < 2) return;
  const max = Math.max(1, ...values) * 1.15;
  c.beginPath();
  values.forEach((v, i) => {
    const x = (i / (values.length - 1)) * w;
    const y = h - (v / max) * (h - 4) - 2;
    i ? c.lineTo(x, y) : c.moveTo(x, y);
  });
  c.strokeStyle = color;
  c.lineWidth = 1.4;
  c.stroke();
  c.lineTo(w, h); c.lineTo(0, h); c.closePath();
  const g = c.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, color + "33"); g.addColorStop(1, color + "00");
  c.fillStyle = g; c.fill();
}

function drawChart() {
  const canvas = $("chart");
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 600, h = canvas.clientHeight || 206;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const c = canvas.getContext("2d");
  c.scale(dpr, dpr);
  c.clearRect(0, 0, w, h);
  const hist = (state.stats?.history || []).slice(-180);
  const decode = hist.map((p) => p.decode_tps || 0);
  const prefill = hist.map((p) => p.prefill_tps || 0);
  const maxD = Math.max(10, ...decode) * 1.18;
  const maxP = Math.max(100, ...prefill) * 1.18;
  $("chart-left").textContent = `decode ${fmt(maxD, 0)} tok/s`;
  $("chart-right").textContent = `prefill ${fmt(maxP, 0)} tok/s`;

  // grid
  c.strokeStyle = "rgba(255,255,255,.055)";
  c.lineWidth = 1;
  for (let i = 1; i < 5; i++) {
    const y = (h / 5) * i;
    c.beginPath(); c.moveTo(0, y); c.lineTo(w, y); c.stroke();
  }
  for (let i = 1; i < 6; i++) {
    const x = (w / 6) * i;
    c.beginPath(); c.moveTo(x, 0); c.lineTo(x, h); c.stroke();
  }
  if (hist.length < 2) {
    c.fillStyle = "rgba(255,255,255,.25)";
    c.font = "11px ui-monospace, monospace";
    c.fillText("waiting for the first token window…", 12, h / 2);
    return;
  }

  const plot = (values, max, stroke, fill) => {
    const pts = values.map((v, i) => [ (i / (values.length - 1)) * w, h - (v / max) * (h - 8) - 4 ]);
    c.beginPath();
    pts.forEach(([x, y], i) => i ? c.lineTo(x, y) : c.moveTo(x, y));
    c.strokeStyle = stroke; c.lineWidth = 1.8; c.stroke();
    c.lineTo(w, h); c.lineTo(0, h); c.closePath();
    const g = c.createLinearGradient(0, 0, 0, h);
    g.addColorStop(0, fill); g.addColorStop(1, "rgba(0,0,0,0)");
    c.fillStyle = g; c.fill();
    // last point
    const [lx, ly] = pts[pts.length - 1];
    c.beginPath(); c.arc(lx, ly, 2.6, 0, Math.PI * 2);
    c.fillStyle = stroke; c.fill();
  };
  plot(prefill, maxP, "rgba(95,231,255,.72)", "rgba(95,231,255,.10)");
  plot(decode, maxD, "#b6ff6a", "rgba(182,255,106,.18)");
}

// ------------------------------------------------------------------ status
function applyStatus(s) {
  state.status = s;
  const gpu = s.gpu || {};
  const name = (gpu.name || "unknown").replace(/\(R\)/g, "").replace("Intel", "").trim();
  $("gpu-name").textContent = name || "—";
  $("pack-name").textContent = (s.model?.path || "").split(/[\\/]/).pop() || "—";
  const plan = s.engine?.plan || {};
  const alive = s.engine?.alive;
  const pill = $("engine-pill");
  pill.classList.toggle("ok", !!alive);
  pill.classList.toggle("bad", alive === false);
  $("engine-text").textContent = alive ? `engine · ${s.engine?.pid || ""}` : "engine down";
  const chip = $("residency-chip");
  const fits = plan.fits !== false;
  chip.className = "status-chip" + (fits ? "" : " warn");
  chip.querySelector("span").textContent = fits
    ? `all resident · ${fmt(plan.headroom_gib, 2)} GiB headroom`
    : `${(plan.verdict || "spill")} · rebuild pack`;
  const guard = $("guard");
  guard.classList.toggle("bad", !fits);
  $("guard-text").textContent = fits
    ? `Pack ${fmt(plan.model_mib / 1024, 2)} GiB + KV ${fmt(plan.kv_mib, 0)} MiB + scratch ${fmt(plan.scratch_mib, 0)} MiB${plan.mtp_mib ? ` + MTP ${fmt(plan.mtp_mib, 0)} MiB` : ""} fits under the ${fmt(plan.budget_mib / 1024, 2)} GiB dedicated budget.`
    : `Pack exceeds the dedicated budget by ${fmt(Math.abs(plan.headroom_gib || 0), 2)} GiB. Decode would spill; use a smaller profile.`;
  $("verdict-badge").textContent = fits ? "resident" : (plan.verdict || "spill");
  $("verdict-badge").className = "badge" + (fits ? "" : " warn");
  $("vram-model").textContent = `${fmt(plan.model_mib / 1024, 2)} GiB`;
  $("vram-kv").textContent = `${fmt(plan.kv_mib, 0)} MiB`;
  $("vram-scratch").textContent = `${fmt(plan.scratch_mib, 0)} MiB`;
  $("vram-mtp").textContent = plan.mtp_mib ? `${fmt(plan.mtp_mib, 0)} MiB` : "off";
  $("vram-headroom").textContent = `${fmt(plan.headroom_gib, 2)} GiB`;
  $("api-link").textContent = `:${location.port || 8080}`;
  $("residency-chip").title = s.upstream || "";
}

// ------------------------------------------------------------------ stats
function applyStats(s) {
  state.stats = s;
  const online = s.online;
  if (!online) {
    $("decode-note").textContent = "engine offline";
    return;
  }
  $("decode").textContent = fmt(s.decode_tps, 1);
  $("prefill").textContent = fmt(s.prefill_tps, 0);
  $("decode-total").textContent = `${int(s.predicted_tokens_total)} tokens`;
  $("prefill-total").textContent = `${int(s.prompt_tokens_total)} tokens`;
  $("accept").textContent = fmt((s.draft_accept || 0) * 100, 0);
  $("accept-meter").style.width = `${Math.min(100, (s.draft_accept || 0) * 100)}%`;
  $("draft-ratio").textContent = `${int(s.draft_accepted)} / ${int(s.draft_n)}`;
  $("acc-len").textContent = fmt(s.mean_accepted_len || 1, 2);
  $("spec-steps").textContent = `${int(s.verif_steps)} rounds`;
  $("spec-draft").textContent = int(s.draft_n);
  $("spec-accepted").textContent = int(s.draft_accepted);
  $("spec-mean").textContent = fmt(s.mean_accepted_len || 1, 2);
  $("slots-count").textContent = `${(s.slots || []).length} slot${(s.slots || []).length === 1 ? "" : "s"}`;
  $("decode-note").textContent = s.requests_processing
    ? `${s.requests_processing} request${s.requests_processing === 1 ? "" : "s"} decoding`
    : "live engine throughput";

  // sparks / chart
  const hist = s.history || [];
  drawSpark($("spark-decode"), hist.map((p) => p.decode_tps || 0), "#b6ff6a");
  drawSpark($("spark-prefill"), hist.map((p) => p.prefill_tps || 0), "#5fe7ff");
  drawChart();

  // positional chips + bars
  const pos = s.per_pos || [];
  const chips = $("pos-chips");
  chips.innerHTML = pos.slice(0, 4).map((v, i) => `<span class="chip">P${i + 1} <b>${fmt(v * 100, 0)}%</b></span>`).join("") || `<span class="chip">waiting</span>`;
  const bars = $("spec-bars");
  bars.innerHTML = Array.from({ length: Math.max(4, pos.length) }, (_, i) => {
    const v = pos[i] || 0;
    return `<div class="spec-row"><span>P${i + 1}</span><div class="bar"><i style="width:${Math.min(100, v * 100)}%"></i></div><b>${fmt(v * 100, 0)}%</b></div>`;
  }).join("");

  // vram
  const plan = state.status?.engine?.plan || {};
  const budget = s.vram?.budget_mib || plan.budget_mib || 10240;
  const used = s.vram?.engine_mib || s.vram?.dedicated_mib || 0;
  const shared = s.vram?.shared_mib || 0;
  $("vram-used").textContent = int(used);
  $("vram-adapter").textContent = s.vram?.adapter_dedicated_mib ? `${int(s.vram.adapter_dedicated_mib)} MiB` : "—";
  $("vram-fill").style.width = `${Math.min(100, (used / budget) * 100)}%`;
  $("vram-shared").style.width = `${Math.min(100, (shared / budget) * 100)}%`;

  // slots
  const slots = s.slots || [];
  $("slots").innerHTML = slots.length ? slots.map((sl) => `
    <div class="slot ${sl.is_processing ? "busy" : ""}">
      <div class="slot-top"><b>SLOT ${sl.id}</b><span>${sl.speculative ? "MTP" : "plain"}</span><span class="state">${sl.is_processing ? "decoding" : "idle"}</span></div>
      <div class="slot-meta">
        <span>ctx <b>${int(sl.n_ctx)}</b></span>
        <span>prompt <b>${int(sl.n_prompt_tokens)}</b></span>
        <span>cache <b>${int(sl.n_prompt_tokens_cache)}</b></span>
        <span>decoded <b>${int(sl.n_decoded)}</b></span>
      </div>
    </div>`).join("") : `<div class="empty">idle · one slot opens on the first request</div>`;

  renderRequests();
}

function requestRow(r, full = false) {
  const t = r.t ? new Date(r.t * 1000).toLocaleTimeString([], { hour12: false }) : "—";
  const draft = r.draft_n ? `${int(r.draft_n_accepted)}/${int(r.draft_n)}` : "—";
  const acc = r.draft_n ? `<span class="good">${fmt((r.draft_n_accepted || 0) / r.draft_n * 100, 0)}%</span>` : "—";
  const prompt = r.prompt_n ? int(r.prompt_n) : (r.prompt_tokens ? int(r.prompt_tokens) : "—");
  const prefill = r.prompt_per_second ? `${fmt(r.prompt_per_second, 0)} t/s` : "—";
  const decode = r.predicted_per_second ? `${fmt(r.predicted_per_second, 1)} t/s` : "—";
  const wall = r.wall_ms ? `${fmt(r.wall_ms / 1000, 2)}s` : "—";
  if (!full) {
    return `<tr><td>${t}</td><td>${prompt}</td><td>${prefill}</td><td class="good">${decode}</td><td>${draft}</td><td>${wall}</td></tr>`;
  }
  return `<tr><td>${t}</td><td>${esc(r.path || "")}</td><td>${prompt}</td><td>${prefill}</td><td class="good">${decode}</td><td>${draft}</td><td>${acc}</td><td>${wall}</td></tr>`;
}

function renderRequests() {
  const reqs = state.stats?.requests || [];
  const recent = reqs.slice(-8).reverse();
  const body = $("req-table")?.querySelector("tbody");
  if (body) body.innerHTML = recent.length
    ? recent.map((r) => requestRow(r, false)).join("")
    : `<tr><td colspan="6" class="empty">no requests yet</td></tr>`;
  const fullBody = $("req-table-full")?.querySelector("tbody");
  if (fullBody) fullBody.innerHTML = reqs.length
    ? reqs.slice().reverse().map((r) => requestRow(r, true)).join("")
    : `<tr><td colspan="8" class="empty">no requests yet</td></tr>`;
  $("req-count").textContent = `${reqs.length} recorded`;
}

// ------------------------------------------------------------------ xray
function buildXray() {
  const x = state.xray;
  if (!x) return;
  const grid = $("xray-grid");
  if (!grid) return;
  if (!state.xrayBuilt) {
    const frag = document.createDocumentFragment();
    for (let layer = 0; layer < x.layers; layer++) {
      const row = document.createElement("div");
      row.className = "xray-row";
      const full = layer % 6 === 5;
      row.innerHTML = `<div class="xray-row-label"><b>${layer}</b> ${full ? "F" : "S"}</div>`;
      const cells = document.createElement("div");
      cells.className = "xray-cells";
      for (let e = 0; e < x.experts; e++) {
        const cell = document.createElement("div");
        cell.className = "xray-cell" + (x.verdict === "resident" ? "" : " warn");
        cell.title = `Layer ${layer} · expert ${e} · ${x.verdict === "resident" ? "VRAM resident" : "spill risk"}`;
        cells.appendChild(cell);
      }
      row.appendChild(cells);
      frag.appendChild(row);
    }
    grid.innerHTML = "";
    grid.appendChild(frag);
    state.xrayBuilt = true;
  }
  const total = x.layers * x.experts;
  $("xray-total").textContent = int(total);
  $("xray-active").textContent = int(x.experts_used);
  const resident = x.verdict === "resident";
  $("xray-resident").textContent = resident ? "100%" : "0%";
  $("xray-pcie").textContent = resident ? "0" : "on demand";
  $("xray-badge").textContent = resident ? "all resident" : "spill risk";
  $("xray-badge").className = "badge" + (resident ? "" : " warn");
  const comp = $("comp-bars");
  if (comp && x.categories) {
    const entries = Object.entries(x.categories).sort((a, b) => b[1] - a[1]);
    const max = Math.max(1, ...entries.map(([, v]) => v));
    comp.innerHTML = entries.map(([k, v]) => `
      <div class="comp-row"><span>${esc(k)}</span><div class="bar"><i style="width:${(v / max) * 100}%"></i></div><b>${fmt(v, 2)} GiB</b></div>`).join("");
  }
}

// ------------------------------------------------------------------ chat
function renderMessages() {
  const box = $("messages");
  if (!box) return;
  if (!state.messages.length) {
    box.innerHTML = `<div class="welcome">
      <div class="welcome-mark">A</div>
      <h3>Gemma 4 · 26B-A4B</h3>
      <p>Fully resident on the Arc B580. Ask anything; the reply streams token by token, and the right panel shows what the engine is doing.</p>
      <div class="suggest" id="suggest">
        <button>Explain MoE inference in three short paragraphs.</button>
        <button>Write a fast Vulkan compute kernel for a Q4 GEMV.</button>
        <button>Draft a release note for arc-gemma 0.1.</button>
      </div></div>`;
    $$("#suggest button").forEach((b) => b.onclick = () => {
      $("prompt").value = b.textContent;
      $("prompt").focus();
    });
    return;
  }
  box.innerHTML = state.messages.map((m, i) => `
    <div class="msg ${m.role}">
      <div class="avatar">${m.role === "user" ? "U" : "A"}</div>
      <div class="msg-body">
        <div class="msg-role">${m.role === "user" ? "you" : "gemma 4"}</div>
        <div class="msg-text">${m.reasoning ? `<span class="reason">${esc(m.reasoning)}</span>` : ""}${esc(m.content)}${m.streaming ? '<span class="caret"></span>' : ""}</div>
        ${m.meta ? `<div class="msg-meta">${m.meta}</div>` : ""}
      </div>
    </div>`).join("");
  box.scrollTop = box.scrollHeight;
}

function chatPayload() {
  const thinking = $("thinking")?.checked ?? true;
  const msgs = state.messages
    .filter((m) => !m.streaming && (m.content || m.reasoning))
    .map((m) => ({ role: m.role, content: m.content }));
  return {
    model: "gemma-4-26b-a4b",
    messages: msgs,
    stream: true,
    temperature: 0.7,
    top_p: 0.95,
    max_tokens: 2048,
    reasoning_effort: thinking ? "medium" : "none",
    chat_template_kwargs: { thinking },
  };
}

async function sendChat(text) {
  if (!text.trim() || state.streaming) return;
  state.messages.push({ role: "user", content: text.trim() });
  const assistant = { role: "assistant", content: "", reasoning: "", streaming: true, t0: performance.now() };
  state.messages.push(assistant);
  renderMessages();
  state.streaming = true;
  $("send").disabled = true;
  const ctrl = new AbortController();
  state.abort = ctrl;
  try {
    const resp = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(chatPayload()),
      signal: ctrl.signal,
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}: ${await resp.text()}`);
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    let firstToken = 0;
    let timings = null;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop();
      for (const part of parts) {
        for (const line of part.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const data = line.slice(5).trim();
          if (data === "[DONE]") continue;
          let obj;
          try { obj = JSON.parse(data); } catch { continue; }
          if (obj.timings) timings = obj.timings;
          const delta = obj.choices?.[0]?.delta || {};
          const content = delta.content || "";
          const reasoning = delta.reasoning_content || delta.reasoning || "";
          if (content || reasoning) {
            if (!firstToken) firstToken = performance.now();
            assistant.content += content;
            assistant.reasoning += reasoning;
            renderMessages();
          }
        }
      }
    }
    const ttft = firstToken ? (firstToken - assistant.t0) / 1000 : null;
    let meta = "";
    if (timings) {
      meta = `<span>ttft <b>${fmt(timings.prompt_ms / 1000, 2)}s</b></span>` +
             `<span>prefill <b>${fmt(timings.prompt_per_second, 0)} t/s</b></span>` +
             `<span>decode <b>${fmt(timings.predicted_per_second, 1)} t/s</b></span>` +
             (timings.draft_n ? `<span>draft <b>${timings.draft_n_accepted}/${timings.draft_n}</b></span>` : "");
      $("side-ttft").textContent = `${fmt(timings.prompt_ms / 1000, 2)} s`;
      $("side-prefill").textContent = `${fmt(timings.prompt_per_second, 0)} t/s`;
      $("side-decode").textContent = `${fmt(timings.predicted_per_second, 1)} t/s`;
      $("side-accept").textContent = timings.draft_n ? `${fmt(timings.draft_n_accepted / timings.draft_n * 100, 0)}%` : "—";
      $("side-context").textContent = `${int(timings.prompt_n)} + ${int(timings.predicted_n)}`;
    } else if (ttft) {
      meta = `<span>ttft <b>${fmt(ttft, 2)}s</b></span>`;
    }
    assistant.meta = meta;
  } catch (e) {
    if (e.name !== "AbortError") {
      assistant.content += `\n[error: ${e.message}]`;
      toast(e.message);
    }
  } finally {
    assistant.streaming = false;
    state.streaming = false;
    state.abort = null;
    $("send").disabled = false;
    renderMessages();
    refreshStats();
  }
}

// ------------------------------------------------------------------ polling
let refreshBusy = false;
async function refreshStats() {
  if (refreshBusy) return;
  refreshBusy = true;
  try {
    const s = await fetchJSON("/api/stats");
    applyStats(s);
  } catch { /* engine may still be loading */ }
  refreshBusy = false;
}

async function refreshStatus() {
  try {
    const s = await fetchJSON("/api/status");
    applyStatus(s);
    if (!state.xray) {
      state.xray = await fetchJSON("/api/xray");
      buildXray();
    }
  } catch (e) {
    $("engine-pill").classList.add("bad");
    $("engine-text").textContent = "offline";
  }
}

async function boot() {
  tickClock();
  setInterval(tickClock, 1000);
  await refreshStatus();
  await refreshStats();
  setInterval(refreshStatus, 4000);
  setInterval(refreshStats, 1000);

  $$(".nav-item").forEach((b) => b.onclick = () => setView(b.dataset.view));
  $$("[data-view-link]").forEach((a) => a.onclick = (e) => { e.preventDefault(); setView(a.dataset.viewLink); });
  $("composer").onsubmit = (e) => {
    e.preventDefault();
    const text = $("prompt").value;
    $("prompt").value = "";
    $("prompt").style.height = "auto";
    sendChat(text);
  };
  $("prompt").addEventListener("input", () => {
    const el = $("prompt");
    el.style.height = "auto";
    el.style.height = Math.min(140, el.scrollHeight) + "px";
  });
  $("prompt").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("composer").requestSubmit();
    }
  });
  $("clear-chat").onclick = () => {
    if (state.streaming) return;
    state.messages = [];
    renderMessages();
  };
  $$("button", $("suggest") || document).forEach((b) => b.onclick = () => {
    if (b.id) return;
    $("prompt").value = b.textContent;
    $("prompt").focus();
  });
  renderMessages();
  window.addEventListener("resize", () => { drawChart(); });
}

boot();
