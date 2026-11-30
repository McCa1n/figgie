// 回放页：选择对局 → 拉取帧 → 按倍速播放（与对局页共用桌面组件）
import { esc, fmtClock, renderTable, resultHtml } from "./table.js";

const $ = (id) => document.getElementById(id);
let frames = [];
let seat = null;
let vt = 0;          // 虚拟时钟（拍）
let speed = 1;
let timer = null;
let runs = [];
let history = [];

const signed = (x) => `${x >= 0 ? "+" : ""}${x.toFixed(2)}`;

export async function refreshReplaySources() {
  [runs, history] = await Promise.all([
    fetch("/api/runs").then((r) => r.json()),
    fetch("/api/live/history").then((r) => r.json()).then((h) => h.items),
  ]);
  const cur = $("rp-source").value;
  $("rp-source").innerHTML = `<option value="live">My games (${history.length})</option>` +
    runs.map((r) => `<option value="${esc(r.run_id)}">${esc(r.time.replace("T", " "))} · ${esc(r.agents.join(" / "))}</option>`).join("");
  if (cur && [...$("rp-source").options].some((o) => o.value === cur)) $("rp-source").value = cur;
  fillGames();
}

function fillGames() {
  const src = $("rp-source").value;
  let opts = "";
  if (src === "live") {
    opts = history.map((g) => `<option value="${esc(g.id)}">${esc(g.time.replace("T", " "))} · P&L ${signed(g.pnl)}</option>`).join("");
  } else {
    const run = runs.find((r) => r.run_id === src);
    if (run) {
      const n = run.agents.length;
      for (let i = 0; i < (run.saved_games ?? 0); i++) {
        opts += `<option value="${i}">Game ${i + 1} (deal ${Math.floor(i / n) + 1}, rotation ${(i % n) + 1})</option>`;
      }
    }
  }
  $("rp-game").innerHTML = opts || `<option value="">No games</option>`;
  $("rp-load").disabled = !opts;
}

async function load() {
  const src = $("rp-source").value;
  const game = $("rp-game").value;
  if (game === "") return;
  const url = src === "live"
    ? `/api/live/games/${encodeURIComponent(game)}/frames`
    : `/api/runs/${encodeURIComponent(src)}/games/${game}/frames`;
  const r = await fetch(url);
  if (!r.ok) {
    $("rp-table").innerHTML = `<p class="neg">Could not load this game.</p>`;
    return;
  }
  const data = await r.json();
  frames = data.frames;
  seat = data.human_seat;
  stop();
  vt = 0;
  $("rp-seek").max = frames[0].num_ticks;
  $("rp-seek").disabled = false;
  $("rp-play").disabled = false;
  show();
}

function frameAt(t) {
  let f = frames[0];
  for (const x of frames) {
    if (x.tick > t) break;
    f = x;
  }
  return f;
}

function show() {
  if (!frames.length) return;
  const total = frames[0].num_ticks;
  const f = frameAt(vt);
  renderTable($("rp-table"), f, { mySeat: seat });
  $("rp-seek").value = Math.floor(vt);
  $("rp-time").textContent = fmtClock(((total - vt) * f.tick_ms) / 1000);
  const end = vt >= total;
  $("rp-result").innerHTML = end && frames.at(-1).result ? resultHtml(frames.at(-1).result, seat) : "";
}

function play() {
  if (vt >= frames[0].num_ticks) vt = 0;
  $("rp-play").textContent = "Pause";
  const tickMs = frames[0].tick_ms;
  timer = setInterval(() => {
    vt = Math.min(frames[0].num_ticks, vt + (speed * 100) / tickMs);
    show();
    if (vt >= frames[0].num_ticks) stop();
  }, 100);
}

function stop() {
  clearInterval(timer);
  timer = null;
  $("rp-play").textContent = "Play";
}

export function initReplay() {
  $("rp-source").addEventListener("change", fillGames);
  $("rp-load").addEventListener("click", load);
  $("rp-play").addEventListener("click", () => (timer ? stop() : play()));
  $("rp-seek").addEventListener("input", (e) => {
    vt = Number(e.target.value);
    show();
  });
  $("rp-speeds").addEventListener("click", (e) => {
    const b = e.target.closest("[data-speed]");
    if (!b) return;
    speed = Number(b.dataset.speed);
    for (const x of $("rp-speeds").querySelectorAll("button")) x.classList.toggle("on", x === b);
  });
}

export async function openReplay(source, id) {
  await refreshReplaySources();
  $("rp-source").value = source;
  fillGames();
  $("rp-game").value = String(id);
  await load();
}
