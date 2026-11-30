import { initReplay, openReplay, refreshReplaySources } from "./replay.js";
import { SUITS, esc, fmtClock, handLine, money, renderTable, resultHtml, suitSpan } from "./table.js";

const $ = (id) => document.getElementById(id);
let AGENTS = [];
const DEFAULT_LINEUP = ["bayes", "long_suit", "market_maker", "sniper", "random"];

// ---------------- 标签页 ----------------
const tabs = document.querySelectorAll(".tab");
tabs.forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(name) {
  tabs.forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  for (const t of ["play", "stats", "replay"]) $(`tab-${t}`).hidden = t !== name;
  if (name === "stats") refreshLists();
  if (name === "replay") refreshReplaySources();
}

// ---------------- agent 下拉框 ----------------
function agentSelect(value) {
  const opts = AGENTS.map((a) => {
    const tag = !a.available ? " (unavailable)" : a.slow ? " (slow)" : "";
    return `<option value="${esc(a.name)}" ${a.name === value ? "selected" : ""} ${a.available ? "" : "disabled"}>${esc(a.name)}${tag}</option>`;
  }).join("");
  return `<select>${opts}</select>`;
}
function fillLineup(container, count) {
  const old = [...container.querySelectorAll("select")].map((s) => s.value);
  const avail = DEFAULT_LINEUP.filter((n) => AGENTS.some((a) => a.name === n && a.available));
  let html = "";
  for (let i = 0; i < count; i++) html += agentSelect(old[i] || avail[i % avail.length]);
  container.innerHTML = html;
}
const lineup = (container) => [...container.querySelectorAll("select")].map((s) => s.value);

function playOpponentCount() {
  return Number($("play-players").value) - ($("play-mode").value === "human" ? 1 : 0);
}
function refreshPlaySetup() {
  fillLineup($("play-opponents"), playOpponentCount());
  $("reveal-wrap").hidden = $("play-mode").value === "human";
}
function refreshStatsSetup() {
  fillLineup($("stats-lineup"), Number($("stats-players").value));
  updateSlowWarning();
}
function updateSlowWarning() {
  const slow = lineup($("stats-lineup")).some((n) => AGENTS.find((a) => a.name === n)?.slow);
  $("stats-warn").hidden = !slow;
}
$("play-mode").addEventListener("change", refreshPlaySetup);
$("play-players").addEventListener("change", refreshPlaySetup);
$("stats-players").addEventListener("change", refreshStatsSetup);
$("stats-lineup").addEventListener("change", updateSlowWarning);

// ---------------- 实时对局 ----------------
let ws = null;
let mySeat = null;
let lastState = null;
let msgTimer = null;

function connect() {
  return new Promise((resolve) => {
    if (ws && ws.readyState === WebSocket.OPEN) return resolve(ws);
    ws = new WebSocket(`ws://${location.host}/ws/live`);
    ws.onopen = () => resolve(ws);
    ws.onmessage = (ev) => onMessage(JSON.parse(ev.data));
    ws.onclose = () => { ws = null; };
  });
}
const send = (msg) => ws && ws.readyState === WebSocket.OPEN && ws.send(JSON.stringify(msg));

$("btn-start").addEventListener("click", async () => {
  await connect();
  const human = $("play-mode").value === "human";
  mySeat = human ? 0 : null;
  $("play-reveal").checked = false;
  buildActionPanel();
  $("action-panel").hidden = !human;
  $("btn-pause").hidden = false;
  $("btn-pause").textContent = "Pause";
  $("btn-stop").hidden = false;
  closeModal();
  send({ type: "start", opponents: lineup($("play-opponents")), human, speed: $("play-speed").value });
});
$("btn-pause").addEventListener("click", () => {
  const paused = lastState?.paused;
  send({ type: paused ? "resume" : "pause" });
});
$("btn-stop").addEventListener("click", () => {
  send({ type: "stop" });
  $("clock").textContent = "";
  endLiveUi();
});
$("play-reveal").addEventListener("change", (e) => send({ type: "reveal", on: e.target.checked }));

function endLiveUi() {
  $("btn-pause").hidden = true;
  $("btn-stop").hidden = true;
  $("action-panel").hidden = true;
}

function onMessage(m) {
  if (m.type === "state") {
    lastState = m;
    const left = renderTable($("live-table"), m, { mySeat });
    $("clock").textContent = fmtClock(left);
    $("btn-pause").textContent = m.paused ? "Resume" : "Pause";
    if (mySeat !== null) updateActionPanel(m);
  } else if (m.type === "rejected") {
    flash(m.message);
  } else if (m.type === "error") {
    if (m.message.includes("another tab") || m.message.includes("internal error")) {
      endLiveUi();
      $("clock").textContent = "";
      alert(m.message);
      return;
    }
    flash(m.message);
  } else if (m.type === "end") {
    endLiveUi();
    openModal(resultHtml(m.result, m.human_seat));
  }
}

function flash(text) {
  const el = $("action-panel").querySelector(".msg") ;
  if (!el || $("action-panel").hidden) { alert(text); return; }
  el.textContent = text;
  clearTimeout(msgTimer);
  msgTimer = setTimeout(() => { el.textContent = ""; }, 3000);
}

// 操作区只建一次，之后每拍只更新按钮文字和可用状态（输入框不会被清空）
function buildActionPanel() {
  const rows = SUITS.map((c) => `<div class="arow" data-suit="${c}">
      <span class="suit">${suitSpan(c)}</span><span class="held num"></span>
      <button data-act="buy"></button><button data-act="sell"></button>
      <input type="number" min="1" placeholder="Price">
      <button data-act="bid">Bid</button><button data-act="offer">Offer</button><button data-act="cancel">Cancel</button>
    </div>`).join("");
  $("action-panel").innerHTML = `<div class="msg"></div><div class="hand-line"></div>${rows}
    <div class="arow"><span class="suit"></span><span class="held"></span><button data-act="cancel_all">Cancel all</button></div>`;
}

function updateActionPanel(s) {
  const panel = $("action-panel");
  panel.querySelector(".hand-line").innerHTML = `My hand&emsp;${handLine(s.hands[mySeat])}&emsp;Cash ${money(s.chips[mySeat])}`;
  for (const row of panel.querySelectorAll(".arow[data-suit]")) {
    const c = row.dataset.suit;
    const i = SUITS.indexOf(c);
    const { bid, offer } = s.book[c];
    const held = s.hands[mySeat][i];
    row.querySelector(".held").textContent = `${held} cards`;
    const buy = row.querySelector('[data-act="buy"]');
    const sell = row.querySelector('[data-act="sell"]');
    buy.textContent = offer ? `Buy @${offer.price}` : "Buy";
    buy.disabled = !offer || offer.player === mySeat;
    sell.textContent = bid ? `Sell @${bid.price}` : "Sell";
    sell.disabled = !bid || bid.player === mySeat || held === 0;
    row.querySelector('[data-act="offer"]').disabled = held === 0;
    const mine = (bid && bid.player === mySeat) || (offer && offer.player === mySeat);
    row.querySelector('[data-act="cancel"]').disabled = !mine;
  }
}

$("action-panel").addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-act]");
  if (!btn || !lastState) return;
  const act = btn.dataset.act;
  if (act === "cancel_all") return send({ type: "action", action: { kind: "cancel_all" } });
  const row = btn.closest(".arow");
  const suit = row.dataset.suit;
  const { bid, offer } = lastState.book[suit];
  if (act === "buy" && offer) return send({ type: "action", action: { kind: "buy", suit, price: offer.price } });
  if (act === "sell" && bid) return send({ type: "action", action: { kind: "sell", suit, price: bid.price } });
  if (act === "cancel") {
    if (bid && bid.player === mySeat) send({ type: "action", action: { kind: "cancel", suit, side: "bid" } });
    if (offer && offer.player === mySeat) send({ type: "action", action: { kind: "cancel", suit, side: "offer" } });
    return;
  }
  const price = Number(row.querySelector("input").value);
  if (!Number.isInteger(price) || price < 1) return flash("Enter a whole-number price ≥ 1");
  send({ type: "action", action: { kind: act, suit, price } });
});

// ---------------- 弹层 ----------------
function openModal(html) {
  $("modal").querySelector(".modal-box").innerHTML = `${html}<div class="foot"><button class="ghost" id="modal-close">Close</button></div>`;
  $("modal").hidden = false;
  $("modal-close").addEventListener("click", closeModal);
}
function closeModal() { $("modal").hidden = true; }

// ---------------- 统计 ----------------
$("btn-batch").addEventListener("click", async () => {
  const body = { agents: lineup($("stats-lineup")), deals: Number($("stats-deals").value) };
  const r = await fetch("/api/batch", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json();
  if (!r.ok) return showStatsError(data.detail);
  $("btn-batch").disabled = true;
  $("stats-progress").hidden = false;
  pollJob(data.job_id);
});

function showStatsError(msg) {
  $("stats-result").innerHTML = `<p class="neg">${esc(msg)}</p>`;
}

async function pollJob(id) {
  const st = await (await fetch(`/api/batch/${id}`)).json();
  const pct = st.total ? (100 * st.done) / st.total : 0;
  $("stats-progress").querySelector(".bar").style.width = `${pct}%`;
  $("stats-progress").querySelector(".label").textContent = `${st.done} / ${st.total} games`;
  if (st.status === "running") return setTimeout(() => pollJob(id), 500);
  $("btn-batch").disabled = false;
  $("stats-progress").hidden = true;
  if (st.status === "error") return showStatsError(`Batch failed: ${st.error}`);
  renderStats(st.stats, `${st.total} games (${st.total / st.agents.length} deals × ${st.agents.length} rotations)`);
  refreshLists();
}

const signed = (x, d = 2) => `${x >= 0 ? "+" : ""}${x.toFixed(d)}`;
const pct = (x) => (x === null || x === undefined ? "—" : `${Math.round(x * 100)}%`);

function renderStats(stats, caption) {
  const rows = stats.map((s) => `<tr>
    <td>${esc(s.label)}</td>
    <td class="${s.mean_pnl >= 0 ? "pos" : "neg"}">${signed(s.mean_pnl)}</td>
    <td>${s.ci_low === null ? "n/a (need ≥ 2 deals)" : `[${signed(s.ci_low, 1)}, ${signed(s.ci_high, 1)}]`}</td>
    <td>${pct(s.win_rate)}</td><td>${s.trades_per_game.toFixed(1)}</td>
    <td>${pct(s.goal_share)}</td><td>${pct(s.goal_guess_acc)}</td></tr>`).join("");
  $("stats-result").innerHTML = `<p class="hint">${esc(caption)}</p>
    <table class="stats"><tr><th>Agent</th><th>P&amp;L / game</th><th>95% CI</th><th>Win rate</th><th>Trades / game</th><th>Goal-card share</th><th>Goal guessed</th></tr>${rows}</table>
    ${notes(stats)}${pnlChart(stats)}`;
}

// 有异常或是 LLM 时，在表格下面给一行说明（LLM 非法率在这里可见）
function notes(stats) {
  const lines = stats.map((s) => {
    const c = s.counters || {};
    const parts = [];
    if (c.calls) parts.push(`${c.calls.toFixed(0)} LLM calls/game, parse failures ${pct((c.parse_failures || 0) / c.calls)}`);
    if (c.errors) parts.push(`${c.errors.toFixed(1)} errors/game`);
    if (parts.length) parts.push(`${(c.rejections || 0).toFixed(1)} rejected actions/game`);
    return parts.length ? `<li><b>${esc(s.label)}</b>: ${parts.join("; ")}</li>` : "";
  }).join("");
  return lines ? `<ul class="hint">${lines}</ul>` : "";
}

// 横向条形图：平均盈亏 ± 95% 区间，零线居中，盈利蓝、亏损红（方向本身也表达正负）
function pnlChart(stats) {
  const W = 720, rowH = 30, left = 130, right = 70, top = 10;
  const H = top + stats.length * rowH + 24;
  const ext = Math.max(10, ...stats.map((s) => Math.max(Math.abs(s.ci_low ?? s.mean_pnl), Math.abs(s.ci_high ?? s.mean_pnl))));
  const x = (v) => left + ((v + ext) / (2 * ext)) * (W - left - right);
  const bars = stats.map((s, i) => {
    const y = top + i * rowH + 6, h = rowH - 12;
    const x0 = x(0), x1 = x(s.mean_pnl);
    const color = s.mean_pnl >= 0 ? "var(--gain)" : "var(--loss)";
    const hasCi = s.ci_low !== null;
    const tip = `${s.label}: ${signed(s.mean_pnl)}` + (hasCi ? `, 95% CI [${signed(s.ci_low, 1)}, ${signed(s.ci_high, 1)}]` : "");
    return `<g><title>${esc(tip)}</title>
      <rect x="0" y="${y - 4}" width="${W}" height="${rowH}" fill="transparent"/>
      <text x="${left - 10}" y="${y + h / 2 + 4}" text-anchor="end">${esc(s.label)}</text>
      <rect x="${Math.min(x0, x1)}" y="${y}" width="${Math.max(1, Math.abs(x1 - x0))}" height="${h}" rx="3" fill="${color}"/>
      ${hasCi ? `<line x1="${x(s.ci_low)}" x2="${x(s.ci_high)}" y1="${y + h / 2}" y2="${y + h / 2}" stroke="var(--ink-2)" stroke-width="1.5"/>
      <line x1="${x(s.ci_low)}" x2="${x(s.ci_low)}" y1="${y + 3}" y2="${y + h - 3}" stroke="var(--ink-2)" stroke-width="1.5"/>
      <line x1="${x(s.ci_high)}" x2="${x(s.ci_high)}" y1="${y + 3}" y2="${y + h - 3}" stroke="var(--ink-2)" stroke-width="1.5"/>` : ""}
      <text x="${W - right + 8}" y="${y + h / 2 + 4}">${signed(s.mean_pnl, 1)}</text></g>`;
  }).join("");
  const axisY = top + stats.length * rowH;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" width="100%" role="img" aria-label="Mean P&amp;L per game with 95% confidence interval">
    <line x1="${x(0)}" x2="${x(0)}" y1="${top}" y2="${axisY}" stroke="#c3c2b7"/>
    ${bars}
    <text x="${x(-ext)}" y="${axisY + 16}">${-ext.toFixed(0)}</text>
    <text x="${x(0)}" y="${axisY + 16}" text-anchor="middle">0</text>
    <text x="${x(ext)}" y="${axisY + 16}" text-anchor="end">+${ext.toFixed(0)}</text>
  </svg>`;
}

async function refreshLists() {
  const [hist, runs] = await Promise.all([
    fetch("/api/live/history").then((r) => r.json()),
    fetch("/api/runs").then((r) => r.json()),
  ]);
  const items = hist.items.slice(0, 20).map((g) => `<div class="item">
      <span class="num">${esc(g.time.replace("T", " "))}</span>
      <span class="grow">${esc(g.names.slice(1).join(" / "))}</span>
      <span class="num ${g.pnl >= 0 ? "pos" : "neg"}">${signed(g.pnl)}</span>
      <button class="link" data-live="${esc(g.id)}">Replay</button></div>`).join("");
  $("my-history").innerHTML = hist.games
    ? `<p class="hint">${hist.games} games, average <span class="${hist.mean_pnl >= 0 ? "pos" : "neg"}">${signed(hist.mean_pnl)}</span> per game</p><div class="list">${items}</div>`
    : `<p class="hint">No games played yet.</p>`;
  $("run-list").innerHTML = runs.length
    ? `<div class="list">${runs.slice(0, 30).map((r) => `<div class="item">
        <span class="num">${esc(r.time.replace("T", " "))}</span>
        <span class="grow">${esc(r.agents.join(" / "))}</span>
        <span class="num">${r.games} games</span>
        <button class="link" data-run="${esc(r.run_id)}">View</button></div>`).join("")}</div>`
    : `<p class="hint">No batch runs yet.</p>`;
}

$("my-history").addEventListener("click", (e) => {
  const id = e.target.closest("[data-live]")?.dataset.live;
  if (!id) return;
  showTab("replay");
  openReplay("live", id);
});

$("run-list").addEventListener("click", async (e) => {
  const id = e.target.closest("[data-run]")?.dataset.run;
  if (!id) return;
  const s = await (await fetch(`/api/runs/${encodeURIComponent(id)}`)).json();
  renderStats(s.stats, `${s.time.replace("T", " ")} · ${s.games} games (${s.deals} deals)`);
  window.scrollTo({ top: 0, behavior: "smooth" });
});

// ---------------- 启动 ----------------
(async function init() {
  AGENTS = await (await fetch("/api/agents")).json();
  refreshPlaySetup();
  refreshStatsSetup();
  initReplay();
})();
