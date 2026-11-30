// 桌面渲染：对局页和回放页共用。只读，不含输入框（操作区在 app.js 里单独维护）。
export const SUITS = ["S", "C", "H", "D"];
export const SYM = { S: "♠", C: "♣", H: "♥", D: "♦" };

export function suitSpan(code) {
  return `<span class="s${SUITS.indexOf(code)}">${SYM[code]}</span>`;
}

export function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function fmtClock(sec) {
  sec = Math.max(0, Math.ceil(sec));
  return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}`;
}

export function money(x, digits = 0) {
  return "$" + Number(x).toFixed(digits);
}

export function handLine(hand) {
  return SUITS.map((c, i) => `<span>${suitSpan(c)}${hand[i]}</span>`).join("");
}

function quoteCell(q, names, mySeat) {
  if (!q) return `<td class="empty">—</td>`;
  const mine = mySeat !== null && mySeat !== undefined && q.player === mySeat;
  return `<td class="${mine ? "mine" : ""}">${q.price}<small>${esc(names[q.player])}</small></td>`;
}

// state: public_state 格式；opts.mySeat：真人席位（观战为 null）
export function renderTable(root, state, opts = {}) {
  const mySeat = opts.mySeat ?? null;
  const names = state.names;
  const leftSec = (state.num_ticks - state.tick) * state.tick_ms / 1000;

  const players = names.map((n, i) => {
    const hand = state.hands[i];
    return `<div class="player ${i === mySeat ? "me" : ""}">
      <div class="row"><span class="name">${esc(n)}</span><span class="num">${money(state.chips[i])}</span></div>
      <div class="meta">${state.card_counts[i]} cards</div>
      ${hand ? `<div class="hand">${handLine(hand)}</div>` : ""}
    </div>`;
  }).join("");

  const head = SUITS.map((c) => `<th>${suitSpan(c)}</th>`).join("");
  const bids = SUITS.map((c) => quoteCell(state.book[c].bid, names, mySeat)).join("");
  const offers = SUITS.map((c) => quoteCell(state.book[c].offer, names, mySeat)).join("");
  const last = SUITS.map((c) => `<td>${state.book[c].last ?? "—"}</td>`).join("");

  const tape = state.trades.map((t) => {
    const at = fmtClock((state.num_ticks - t.tick) * state.tick_ms / 1000);
    return `<li><span class="t">${at}</span>${suitSpan(t.suit)}<span class="p">${t.price}</span>
      <span class="who">${esc(names[t.seller])} → ${esc(names[t.buyer])}</span></li>`;
  }).join("");

  root.innerHTML = `<div class="table">
    <div class="card"><h3>Players</h3>${players}</div>
    <div class="card book"><table>
      <tr><td class="lbl"></td>${head}</tr>
      <tr><td class="lbl">Bid</td>${bids}</tr>
      <tr><td class="lbl">Offer</td>${offers}</tr>
      <tr class="last"><td class="lbl">Last</td>${last}</tr>
    </table></div>
    <div class="card tape"><h3>Trades</h3><ol>${tape || '<li class="hint">None yet</li>'}</ol></div>
  </div>`;
  return leftSec;
}

// 结算弹层内容
export function resultHtml(result, mySeat = null) {
  const rows = result.names.map((n, i) => {
    const pnl = result.pnl[i];
    return `<tr>
      <td class="${i === mySeat ? "me" : ""}">${esc(n)}</td>
      <td>${handLine(result.initial_hands[i])}</td>
      <td>${handLine(result.hands[i])}</td>
      <td>${result.goal_counts[i]}</td>
      <td>${money(result.card_payouts[i], 2)}</td>
      <td>${money(result.bonus_payouts[i], 2)}</td>
      <td class="${pnl >= 0 ? "pos" : "neg"}">${pnl >= 0 ? "+" : ""}${pnl.toFixed(2)}</td>
    </tr>`;
  }).join("");
  return `<h3>Game over: goal suit ${suitSpan(result.goal)}</h3>
    <p class="hint">12-card suit: ${suitSpan(result.deck.long)} · 8-card suit: ${suitSpan(result.deck.short)}</p>
    <table class="stats">
      <tr><th>Player</th><th>Starting hand</th><th>Final hand</th><th>Goal cards</th><th>Card payout</th><th>Bonus</th><th>P&amp;L</th></tr>
      ${rows}
    </table>`;
}
