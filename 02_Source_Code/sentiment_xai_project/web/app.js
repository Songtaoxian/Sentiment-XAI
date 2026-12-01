/* 前端渲染：所有数字都来自后端 /api/analyze 的 JSON，页面只负责排版和交互 */

const $ = (id) => document.getElementById(id);
const state = { d: null, L: 0, H: 0 };

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fx = (x, n = 3) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : Number(x).toFixed(n);
const sci = (x) => { const v = Number(x); return v === 0 ? "0.00e+00" : v.toExponential(2); };
const dims = (a) => (a ? a.join(" × ") : "—");

/* ---------- 颜色 ---------- */
function scoreColor(v, vmax) {
  const t = Math.min(1, Math.abs(v) / (vmax || 1));
  const a = 0.06 + 0.78 * t;
  return v >= 0 ? `rgba(220,38,38,${a})` : `rgba(37,99,235,${a})`;
}
function weightColor(v) {
  const t = Math.min(1, Math.max(0, v));
  return `rgba(220,38,38,${0.04 + 0.82 * t})`;
}
function cellInk(kind, v, vmax) {
  const t = kind === "weights" ? v : Math.abs(v) / (vmax || 1);
  return t > 0.58 ? "#ffffff" : "#3f3f46";
}

/* ---------- 热力图 ---------- */
function buildGrid(container, mat, tokens, kind) {
  const T = tokens.length;
  const cell = Math.max(14, Math.min(32, Math.floor(430 / T)));
  const vmax = kind === "scores" ? Math.max(...mat.map((r) => Math.max(...r.map(Math.abs)))) : 1;

  const grid = document.createElement("div");
  grid.className = "grid";
  grid.style.gridTemplateColumns = `78px repeat(${T}, ${cell}px)`;

  const corner = document.createElement("div");
  corner.className = "corner";
  grid.appendChild(corner);
  tokens.forEach((tok) => {
    const d = document.createElement("div");
    d.className = "colhead";
    d.style.height = "62px";
    const s = document.createElement("span");
    s.textContent = tok;
    d.appendChild(s);
    grid.appendChild(d);
  });

  mat.forEach((row, i) => {
    const rl = document.createElement("div");
    rl.className = "rowhead";
    rl.style.height = cell + "px";
    rl.textContent = tokens[i];
    rl.title = tokens[i];
    grid.appendChild(rl);
    row.forEach((v, j) => {
      const c = document.createElement("div");
      c.className = "cell";
      c.style.width = cell + "px";
      c.style.height = cell + "px";
      c.style.background = kind === "weights" ? weightColor(v) : scoreColor(v, vmax);
      if (T <= 16 && cell >= 24) {
        c.textContent = kind === "weights" ? v.toFixed(2) : v.toFixed(1);
        c.style.color = cellInk(kind, v, vmax);
      }
      c.addEventListener("mouseenter", (e) => showTip(e, tokens[i], tokens[j], v));
      c.addEventListener("mousemove", moveTip);
      c.addEventListener("mouseleave", hideTip);
      grid.appendChild(c);
    });
  });

  container.innerHTML = "";
  container.appendChild(grid);
}

const tip = () => $("tooltip");
function showTip(e, q, k, v) {
  const t = tip();
  t.innerHTML = `${esc(q)} <span style="opacity:.55">→</span> ${esc(k)}　<b>${Number(v).toFixed(3)}</b>`;
  t.classList.add("on");
  moveTip(e);
}
function moveTip(e) {
  const t = tip();
  const w = t.offsetWidth, h = t.offsetHeight;
  let x = e.clientX + 14, y = e.clientY + 16;
  if (x + w > window.innerWidth - 8) x = e.clientX - w - 12;
  if (y + h > window.innerHeight - 8) y = e.clientY - h - 12;
  t.style.left = x + "px";
  t.style.top = y + "px";
}
function hideTip() { tip().classList.remove("show"); tip().classList.remove("on"); }

/* ---------- 小部件 ---------- */
function top5Bar(list) {
  const maxAbs = Math.max(...list.map((x) => Math.abs(x.v)), 1e-9);
  return list.map(({ token, v, extra }) => `
    <div class="bar-row" title="${esc(token)}">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(token)}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(2, (Math.abs(v) / maxAbs) * 100)}%"></div></div>
      <span class="bar-val">${extra !== undefined ? extra : fx(v)}</span>
    </div>`).join("");
}

/* ---------- 主渲染 ---------- */
function renderAll() {
  const d = state.d;
  if (!d) return;
  const L = state.L, H = state.H;
  const T = d.t;
  const layer = d.layers[L];

  /* 摘要 */
  const predCls = d.pred.label.toUpperCase() === "POSITIVE" ? "pos" : "neg";
  $("predValue").className = "pred-value " + predCls;
  $("predValue").textContent = d.pred.label;
  $("probBars").innerHTML = d.pred.labels.map((lab, i) => {
    const p = d.pred.probs[i];
    const isNeg = lab.toUpperCase() === "NEGATIVE";
    return `<div class="pbar"><span>${esc(lab)}</span>
      <div class="track"><div class="fill ${isNeg ? "neg" : ""}" style="width:${(p * 100).toFixed(1)}%"></div></div>
      <span>${(p * 100).toFixed(1)}%</span></div>`;
  }).join("");
  $("sumConf").textContent = fx(d.pred.confidence, 3);
  $("sumT").textContent = T;
  $("sumErr").textContent = sci(d.metrics.attn_weights_max_abs_diff);
  $("sumErr2").textContent = sci(d.metrics.residual_ln_max_abs_diff);

  /* 高亮 */
  $("hlText").innerHTML = d.words.map((w, i) => {
    const s = d.s_roll[i];
    const a = 0.08 + 0.62 * s;
    const ink = s > 0.72 ? "#ffffff" : "#111827";
    return `<span class="hl-word" style="background:rgba(220,38,38,${a.toFixed(3)});color:${ink}"
      title="${esc(w)} · rollout ${fx(s)}">${esc(w)}</span>`;
  }).join("");

  /* [0] 分词 */
  $("st0-t").textContent = T;
  $("st0-tokens").innerHTML = d.tokens.map((tok, i) =>
    `<span class="chip ${tok.startsWith("[") ? "special" : ""}"><i>${i}</i>${esc(tok)}</span>`).join("");

  /* [1] 嵌入 */
  $("st1-shape").textContent = dims(d.shapes.h0);
  $("st1-pos").textContent = d.embed.pos_rows;
  const nmax = Math.max(...d.embed.norms) || 1;
  $("st1-norms").innerHTML = d.embed.norms.map((n, i) => {
    const h = 4 + (n / nmax) * 34;
    return `<div class="mini-bar" title="${esc(d.tokens[i])} · ‖X‖=${fx(n, 2)}">
      <span class="v">${fx(n, 1)}</span>
      <div class="b" style="height:${h}px"></div>
      <span class="t">${esc(d.tokens[i])}</span></div>`;
  }).join("");

  /* [2] Q/K/V */
  $("st2-q").textContent = dims(d.shapes.q);
  $("st2-qh").textContent = dims(d.shapes.qh);
  $("st2-kv").textContent = dims(d.shapes.q);
  $("st2-focus").textContent = d.focus.token;
  $("st2-dot").textContent = fx(d.dot[L][H]);

  /* [3] 打分 */
  const sMat = layer.scores[H];
  const all = layer.scores.flat(2);
  $("st3-range").textContent = `${fx(Math.min(...all), 2)} ~ ${fx(Math.max(...all), 2)}`;
  const row0 = sMat[0];
  const sTop = row0.map((v, i) => ({ token: d.tokens[i], v }) ).sort((a, b) => b.v - a.v).slice(0, 5);
  $("st3-top").innerHTML = top5Bar(sTop);

  /* [4] 缩放 */
  const mean = row0.reduce((a, b) => a + b, 0) / row0.length;
  const std = Math.sqrt(row0.reduce((a, b) => a + (b - mean) ** 2, 0) / row0.length);
  const root = Math.sqrt(d.head_dim);
  $("st4-dk").textContent = d.head_dim;
  $("st4-root").textContent = fx(root, 1);
  $("st4-std").textContent = `${fx(std, 3)} → ${fx(std / root, 3)}`;

  /* [5] softmax */
  const wMat = layer.weights[H];
  let rmin = Infinity, rmax = -Infinity;
  layer.weights.forEach((m) => m.forEach((r) => {
    const s = r.reduce((a, b) => a + b, 0);
    rmin = Math.min(rmin, s); rmax = Math.max(rmax, s);
  }));
  $("st5-sum").textContent = `${fx(rmin, 4)} ~ ${fx(rmax, 4)}`;
  $("st5-ent").textContent = fx(layer.entropy[H], 3);
  const wTop = wMat[0].map((v, i) => ({ token: d.tokens[i], v, extra: (v * 100).toFixed(1) + "%" }))
    .sort((a, b) => b.v - a.v).slice(0, 5);
  $("st5-top").innerHTML = top5Bar(wTop);

  /* [6] 加权求和 */
  $("st6-shapes").textContent = `1×${d.n_heads}×${T}×${T} × V → 1×${d.n_heads}×${T}×${d.head_dim}`;
  $("st6-cat").textContent = dims(d.shapes.ctx_cat);
  $("st6-norm").textContent = fx(d.ctx_norm[L][H]);

  /* [7] 投影 + 残差 + LN */
  $("st7-out").textContent = dims(d.shapes.attn_out);
  $("st7-sa").textContent = dims(d.shapes.sa_out);
  const m = d.metrics;
  const ok1 = m.attn_weights_max_abs_diff < 1e-5;
  const ok2 = m.residual_ln_max_abs_diff < 1e-5;
  $("st7-check").innerHTML = `
    <span class="pill ${ok1 ? "" : "bad"}">${ok1 ? "✓" : "✗"} 注意力权重 max|Δ| = ${sci(m.attn_weights_max_abs_diff)}</span>
    <span class="pill ${ok2 ? "" : "bad"}">${ok2 ? "✓" : "✗"} 残差+LN max|Δ| = ${sci(m.residual_ln_max_abs_diff)}</span>`;

  /* [8] 跨层表 */
  const rows = d.layers.map((ly) => {
    const cls = Array.from({ length: T }, (_, j) => ly.weights.reduce((a, h) => a + h[0][j], 0) / d.n_heads);
    const masked = cls.map((v, j) => (j === 0 || j === T - 1 ? -1 : v));
    const peak = masked.indexOf(Math.max(...masked));
    const ent = ly.entropy;
    return { l: ly.l, tok: d.tokens[peak], p: cls[peak], mean: ent.reduce((a, b) => a + b, 0) / ent.length,
      imin: ent.indexOf(Math.min(...ent)), emin: Math.min(...ent), imax: ent.indexOf(Math.max(...ent)), emax: Math.max(...ent) };
  });
  $("st8-table").querySelector("tbody").innerHTML = rows.map((r) => `
    <tr class="${r.l === L ? "cur" : ""}">
      <td>L${r.l}</td><td>${esc(r.tok)}</td><td class="hl">${(r.p * 100).toFixed(1)}%</td>
      <td>${fx(r.mean, 2)} / H${r.imin}(${fx(r.emin, 2)}) / H${r.imax}(${fx(r.emax, 2)})</td>
    </tr>`).join("");

  /* [9] 归因 */
  const topWord = (scores) => scores.map((v, i) => ({ token: d.words[i], v })).sort((a, b) => b.v - a.v).slice(0, 5);
  $("st9-a").innerHTML = top5Bar(topWord(d.s_last));
  $("st9-b").innerHTML = top5Bar(topWord(d.s_roll));
  $("st9-pred").innerHTML = `
    <span class="pill">预测 ${esc(d.pred.label)}</span>
    <span class="pill">置信度 ${fx(d.pred.confidence, 3)}</span>
    <span class="pill">层 ${d.n_layers} · 头 ${d.n_heads} · d_k ${d.head_dim}</span>`;

  /* 热力图 */
  buildGrid($("heatScores"), sMat, d.tokens, "scores");
  buildGrid($("heatWeights"), wMat, d.tokens, "weights");

  $("probeStats").innerHTML = `
    <div class="pstat"><span class="k">当前 L${L} · H${H}</span><span class="v">归一化熵 ${fx(layer.entropy[H])}</span></div>
    <div class="pstat"><span class="k">[CLS] 最关注</span><span class="v">${esc(d.tokens[wMat[0].indexOf(Math.max(...wMat[0]))])}（${(Math.max(...wMat[0]) * 100).toFixed(1)}%）</span></div>
    <div class="pstat"><span class="k">Q[${esc(d.focus.token)}]·K[CLS]</span><span class="v">${fx(d.dot[L][H])}</span></div>
    <div class="pstat"><span class="k">‖C[CLS]‖₂</span><span class="v">${fx(d.ctx_norm[L][H])}</span></div>
    <div class="pstat"><span class="k">原始打分范围</span><span class="v">${fx(Math.min(...all), 2)} ~ ${fx(Math.max(...all), 2)}</span></div>`;

  /* 词表 */
  $("wordTable").querySelector("tbody").innerHTML = d.words.map((w, i) => `
    <tr><td>${esc(w)}</td><td>${fx(d.s_last[i])}</td><td>${fx(d.s_roll[i])}</td></tr>`).join("");

  /* 图 */
  $("imgPipeline").src = d.figures.pipeline;
  if (d.figures.heads) { $("imgHeads").src = d.figures.heads; $("imgLayers").src = d.figures.layers; }
  if (d.figures.words) { $("imgWords").src = d.figures.words; }
}

/* ---------- 载入一次分析 ---------- */
function loadData(d) {
  state.d = d;
  state.L = d.n_layers - 1;
  state.H = d.example_head;

  const lSel = $("layerSel"), hSel = $("headSel");
  lSel.innerHTML = Array.from({ length: d.n_layers }, (_, i) => `<option value="${i}">L${i}</option>`).join("");
  hSel.innerHTML = Array.from({ length: d.n_heads }, (_, i) => `<option value="${i}">H${i}</option>`).join("");
  lSel.value = state.L;
  hSel.value = state.H;

  ["summary", "overview", "probe", "stages", "figs", "attrPanel"].forEach((k) => { $(k).hidden = false; });
  renderAll();
}

/* ---------- 请求 ---------- */
async function run() {
  const btn = $("run");
  const text = $("text").value.trim();
  btn.disabled = true;
  btn.classList.add("loading");
  $("runState").textContent = "拆解 6 层注意力中…";

  try {
    const r = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
    loadData(d);
    $("runState").textContent = `完成 · 6 层 × 12 头 · 后端 ${d.seconds}s · T = ${d.t}`;
    $("footPort").textContent = location.port || "80";
  } catch (e) {
    $("runState").textContent = "失败：" + e.message;
    $("runState").style.color = "#b91c1c";
  } finally {
    btn.disabled = false;
    btn.classList.remove("loading");
  }
}

/* ---------- 事件 ---------- */
$("run").addEventListener("click", run);
$("text").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); run(); }
});
$("samples").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  $("text").value = b.dataset.text;
  $("text").focus();
});
$("layerSel").addEventListener("change", (e) => { state.L = +e.target.value; renderAll(); });
$("headSel").addEventListener("change", (e) => { state.H = +e.target.value; renderAll(); });

run();
