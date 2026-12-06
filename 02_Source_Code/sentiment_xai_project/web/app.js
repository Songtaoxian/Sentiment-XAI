/* 前端渲染：所有数字都来自后端 /api/analyze 的 JSON，页面只负责排版和交互 */

const $ = (id) => document.getElementById(id);
const state = { d: null, L: 0, H: 0, hlMode: "occlusion", masked: new Set(), cf: null };

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fx = (x, n = 3) => (x === null || x === undefined || Number.isNaN(x)) ? "—" : Number(x).toFixed(n);
const signedFx = (x, n = 3) => {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  const v = Number(x);
  return `${v >= 0 ? "+" : ""}${v.toFixed(n)}`;
};
const sci = (x) => { const v = Number(x); return v === 0 ? "0.00e+00" : v.toExponential(2); };
const dims = (a) => (a ? a.join(" × ") : "—");

function maxAbs2D(mat) {
  let m = 0;
  for (let i = 0; i < mat.length; i++) {
    const row = mat[i];
    for (let j = 0; j < row.length; j++) {
      const av = Math.abs(row[j]);
      if (av > m) m = av;
    }
  }
  return m || 1;
}

function argMax(arr, start = 0, end = arr.length) {
  let bestIdx = start;
  let bestVal = -Infinity;
  for (let i = start; i < end; i++) {
    if (arr[i] > bestVal) {
      bestVal = arr[i];
      bestIdx = i;
    }
  }
  return { idx: bestIdx, val: bestVal };
}

function setImgOnce(el, src) {
  if (!src) return;
  if (el.dataset.src !== src) {
    el.dataset.src = src;
    el.src = src;
  }
}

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

function truncateLabel(s, maxLen = 11) {
  return s.length > maxLen ? s.slice(0, maxLen - 1) + "…" : s;
}

/* ---------- Canvas 热力图（O(1) DOM 节点，支持 T=128 流畅交互） ---------- */
function buildHeatmapCanvas(container, mat, tokens, kind) {
  const T = tokens.length;
  const cell = Math.max(12, Math.min(32, Math.floor(420 / T)));
  const gap = T > 48 ? 1 : 2;
  const step = cell + gap;
  const padLeft = 78;
  const padTop = 64;
  const padRight = 8;
  const padBottom = 8;

  const gridSize = T * step - gap;
  const width = padLeft + gridSize + padRight;
  const height = padTop + gridSize + padBottom;
  const vmax = kind === "scores" ? maxAbs2D(mat) : 1;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  const baseCanvas = document.createElement("canvas");
  baseCanvas.width = Math.ceil(width * dpr);
  baseCanvas.height = Math.ceil(height * dpr);
  const bctx = baseCanvas.getContext("2d");
  bctx.scale(dpr, dpr);

  const monoFont = 'ui-monospace,SFMono-Regular,"SF Mono",Consolas,monospace';

  const labelStride = T > 40 ? Math.ceil(T / 32) : 1;
  bctx.font = `10px ${monoFont}`;
  bctx.fillStyle = "#64748b";
  bctx.textAlign = "left";
  bctx.textBaseline = "middle";
  for (let j = 0; j < T; j++) {
    if (j % labelStride !== 0 && j !== T - 1) continue;
    const cx = padLeft + j * step + cell / 2;
    bctx.save();
    bctx.translate(cx, padTop - 6);
    bctx.rotate(-0.84);
    bctx.fillText(truncateLabel(tokens[j], 12), 0, 0);
    bctx.restore();
  }

  const drawNumbers = T <= 16 && cell >= 24;
  for (let i = 0; i < T; i++) {
    const y = padTop + i * step;
    if (i % labelStride === 0 || i === T - 1) {
      bctx.font = `10.5px ${monoFont}`;
      bctx.fillStyle = "#334155";
      bctx.textAlign = "right";
      bctx.textBaseline = "middle";
      bctx.fillText(truncateLabel(tokens[i], 10), padLeft - 7, y + cell / 2);
    }

    const row = mat[i];
    for (let j = 0; j < T; j++) {
      const x = padLeft + j * step;
      const v = row[j];
      bctx.fillStyle = kind === "weights" ? weightColor(v) : scoreColor(v, vmax);
      bctx.fillRect(x, y, cell, cell);

      if (drawNumbers) {
        bctx.font = `9.5px ${monoFont}`;
        bctx.fillStyle = cellInk(kind, v, vmax);
        bctx.textAlign = "center";
        bctx.textBaseline = "middle";
        bctx.fillText(kind === "weights" ? v.toFixed(2) : v.toFixed(1), x + cell / 2, y + cell / 2);
      }
    }
  }

  const canvas = document.createElement("canvas");
  canvas.width = baseCanvas.width;
  canvas.height = baseCanvas.height;
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");

  const renderFrame = (hi, hj) => {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(baseCanvas, 0, 0);
    if (hi >= 0 && hj >= 0) {
      ctx.scale(dpr, dpr);
      ctx.strokeStyle = "#111827";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(padLeft + hj * step + 0.75, padTop + hi * step + 0.75, cell - 1.5, cell - 1.5);
    }
  };
  renderFrame(-1, -1);

  let lastI = -1;
  let lastJ = -1;
  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left - padLeft;
    const my = e.clientY - rect.top - padTop;
    const j = Math.floor(mx / step);
    const i = Math.floor(my / step);
    const inCell = i >= 0 && i < T && j >= 0 && j < T && (mx - j * step) <= cell && (my - i * step) <= cell;
    if (!inCell) {
      if (lastI !== -1) {
        lastI = -1; lastJ = -1;
        renderFrame(-1, -1);
      }
      hideTip();
      return;
    }
    if (i !== lastI || j !== lastJ) {
      lastI = i; lastJ = j;
      renderFrame(i, j);
    }
    showTip(e, tokens[i], tokens[j], mat[i][j]);
  });

  canvas.addEventListener("mouseleave", () => {
    if (lastI !== -1) {
      lastI = -1; lastJ = -1;
      renderFrame(-1, -1);
    }
    hideTip();
  });

  container.innerHTML = "";
  container.appendChild(canvas);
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
  return list.map(({ token, v, extra, negDir }) => `
    <div class="bar-row" title="${esc(token)}">
      <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(token)}</span>
      <div class="bar-track"><div class="bar-fill ${negDir ? "neg-dir" : ""}" style="width:${Math.max(2, (Math.abs(v) / maxAbs) * 100)}%"></div></div>
      <span class="bar-val">${extra !== undefined ? extra : fx(v)}</span>
    </div>`).join("");
}

function renderHighlight(d) {
  const hasOcc = Array.isArray(d.s_occ) && d.s_occ.length === d.words.length;
  const hasGrad = Array.isArray(d.s_grad) && d.s_grad.length === d.words.length;
  let mode = state.hlMode;
  if (mode === "occlusion" && !hasOcc) mode = "rollout";
  if (mode === "grad_input" && !hasGrad) mode = "rollout";

  const titles = {
    occlusion: "词级归因 · 因果遮蔽 Occlusion（红=支持，蓝=反对；点击任意词可实时 [MASK] 做反事实实验）",
    grad_input: "词级归因 · 梯度×输入 Grad×Input（红=正灵敏度，蓝=负灵敏度；点击任意词可实时 [MASK]）",
    rollout: "词级归因 · attention rollout（点击任意词可实时 [MASK] 验证虚词是否真的影响预测）",
    last_layer: "词级归因 · 最后一层多头平均注意力（点击任意词可实时 [MASK] 做反事实验证）",
  };
  $("hlTitle").textContent = titles[mode] || titles.rollout;
  $("hlTabs").querySelectorAll("button[data-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === mode);
  });
  $("cfReset").hidden = state.masked.size === 0;

  const occDeltas = Array.isArray(d.s_occ_delta) ? d.s_occ_delta : [];
  const gradRaw = Array.isArray(d.s_grad_raw) ? d.s_grad_raw : [];
  const maxNegOcc = occDeltas.length ? Math.max(...occDeltas.map((x) => (x < 0 ? -x : 0)), 1e-9) : 1;
  const maxNegGrad = gradRaw.length ? Math.max(...gradRaw.map((x) => (x < 0 ? -x : 0)), 1e-9) : 1;

  $("hlText").innerHTML = d.words.map((w, i) => {
    const sLast = d.s_last[i];
    const sRoll = d.s_roll[i];
    const sOcc = hasOcc ? d.s_occ[i] : 0;
    const sGrad = hasGrad ? d.s_grad[i] : 0;
    const dP = occDeltas[i];
    const gRaw = gradRaw[i];
    const isMasked = state.masked.has(i);
    const tipText = `点击切换 [MASK] · ${w} · A:${fx(sLast)} / B:${fx(sRoll)}`
      + (hasOcc ? ` / C:${fx(sOcc)} (ΔP=${signedFx(dP, 4)})` : "")
      + (hasGrad ? ` / D:${fx(sGrad)} (${signedFx(gRaw, 2)})` : "");

    if (isMasked) {
      return `<span class="hl-word masked" data-widx="${i}" title="${esc(tipText)}">${esc(w)}</span>`;
    }
    if (mode === "occlusion" && dP !== undefined && dP < -0.005) {
      const t = Math.min(1, (-dP) / maxNegOcc);
      const a = 0.10 + 0.55 * t;
      const ink = t > 0.72 ? "#ffffff" : "#1e3a8a";
      return `<span class="hl-word" data-widx="${i}" style="background:rgba(37,99,235,${a.toFixed(3)});color:${ink}" title="${esc(tipText)}">${esc(w)}</span>`;
    }
    if (mode === "grad_input" && gRaw !== undefined && gRaw < -0.01) {
      const t = Math.min(1, (-gRaw) / maxNegGrad);
      const a = 0.10 + 0.55 * t;
      const ink = t > 0.72 ? "#ffffff" : "#1e3a8a";
      return `<span class="hl-word" data-widx="${i}" style="background:rgba(37,99,235,${a.toFixed(3)});color:${ink}" title="${esc(tipText)}">${esc(w)}</span>`;
    }

    const s = mode === "occlusion" ? sOcc : (mode === "grad_input" ? sGrad : (mode === "last_layer" ? sLast : sRoll));
    const a = 0.08 + 0.62 * s;
    const ink = s > 0.72 ? "#ffffff" : "#111827";
    return `<span class="hl-word" data-widx="${i}" style="background:rgba(220,38,38,${a.toFixed(3)});color:${ink}" title="${esc(tipText)}">${esc(w)}</span>`;
  }).join("");

  renderCounterfactual();
}

function renderCounterfactual() {
  const box = $("cfBox");
  const cf = state.cf;
  if (!cf || state.masked.size === 0) {
    box.hidden = true;
    box.innerHTML = "";
    box.classList.remove("flipped");
    return;
  }
  box.hidden = false;
  box.classList.toggle("flipped", Boolean(cf.flipped));
  const origCls = cf.orig.label.toUpperCase() === "POSITIVE" ? "pos" : "neg";
  const newCls = cf.counterfactual.label.toUpperCase() === "POSITIVE" ? "pos" : "neg";
  const dropPct = (cf.confidence_drop * 100).toFixed(1);
  const badge = cf.flipped
    ? `<span class="pill">⚡ 预测已翻转！（原类置信度下降 ${dropPct}%）</span>`
    : `<span class="pill info">预测未翻转（原类置信度变化 ${signedFx(-cf.confidence_drop * 100, 1)}%）</span>`;

  box.innerHTML = `
    <div class="cf-top">
      <span>What-If 反事实遮蔽：已遮蔽 <b>[${esc(cf.masked_words.join(", "))}]</b> · 耗时 ${fx(cf.elapsed_ms, 1)}ms</span>
      ${badge}
    </div>
    <div class="cf-compare">
      <div class="cf-side">
        <div class="cf-k">原句预测</div>
        <div class="cf-v ${origCls}">${esc(cf.orig.label)} · ${(cf.orig.confidence * 100).toFixed(1)}%</div>
      </div>
      <div class="cf-arrow">→</div>
      <div class="cf-side">
        <div class="cf-k">遮蔽后预测（原类概率 ${(cf.orig_class_prob_after * 100).toFixed(1)}%）</div>
        <div class="cf-v ${newCls}">${esc(cf.counterfactual.label)} · ${(cf.counterfactual.confidence * 100).toFixed(1)}%</div>
      </div>
    </div>`;
}

async function runCounterfactual() {
  if (!state.d) return;
  if (state.masked.size === 0) {
    state.cf = null;
    renderHighlight(state.d);
    return;
  }
  const indices = Array.from(state.masked).sort((a, b) => a - b);
  try {
    const r = await fetch("/api/counterfactual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: state.d.text, masked_indices: indices }),
    });
    const cf = await r.json();
    if (!r.ok) throw new Error(cf.error || `HTTP ${r.status}`);
    state.cf = cf;
    renderHighlight(state.d);
  } catch (e) {
    $("runState").textContent = "反事实评估失败：" + e.message;
    $("runState").style.color = "#b91c1c";
  }
}

/* ---------- 主渲染 ---------- */
function renderAll() {
  const d = state.d;
  if (!d) return;
  const L = state.L, H = state.H;
  const T = d.t;
  const layer = d.layers[L];
  const lm = layer.metrics || d.metrics;
  const root = Math.sqrt(d.head_dim);

  /* 高 [UNK] 等预警条 */
  const wb = $("warnBanner");
  if (Array.isArray(d.warnings) && d.warnings.length > 0) {
    wb.innerHTML = d.warnings.map((w) => `<div>⚠ ${esc(w)}</div>`).join("");
    wb.hidden = false;
  } else {
    wb.hidden = true;
    wb.innerHTML = "";
  }

  /* 摘要（校验误差与当前选中层 L 同步） */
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
  $("sumErr").textContent = sci(lm.attn_weights_max_abs_diff);
  $("sumErr2").textContent = sci(lm.residual_ln_max_abs_diff);

  /* 高亮（支持 A/B/C 切换） */
  renderHighlight(d);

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

  /* [2] Q/K/V（Q[CLS] · K[focus]，与阶段 [3]/[4]/[5] 的 [CLS] 行对应） */
  $("st2-q").textContent = dims(d.shapes.q);
  $("st2-qh").textContent = dims(d.shapes.qh);
  $("st2-kv").textContent = dims(d.shapes.q);
  $("st2-focus").textContent = d.focus.token;
  $("st2-dot").textContent = fx(d.dot[L][H]);

  /* [3] 打分（未缩放 S_raw = Q·Kᵀ） */
  const sMat = layer.scores[H];
  const row0 = sMat[0];
  $("st3-range").textContent = `${fx(layer.raw_min, 2)} ~ ${fx(layer.raw_max, 2)}`;
  const sTop = row0
    .map((v, i) => ({ token: d.tokens[i], v: v * root }))
    .sort((a, b) => b.v - a.v)
    .slice(0, 5);
  $("st3-top").innerHTML = top5Bar(sTop);

  /* [4] 缩放（后端精确计算：未缩放标准差 → 缩放后标准差） */
  $("st4-dk").textContent = d.head_dim;
  $("st4-root").textContent = fx(root, 1);
  const rawStd = layer.cls_raw_std ? layer.cls_raw_std[H] : null;
  const scaledStd = layer.cls_scaled_std ? layer.cls_scaled_std[H] : null;
  $("st4-std").textContent = `${fx(rawStd, 3)} → ${fx(scaledStd, 3)}`;

  /* [5] softmax */
  const wMat = layer.weights[H];
  $("st5-sum").textContent = `${fx(lm.row_sum_min, 4)} ~ ${fx(lm.row_sum_max, 4)}`;
  $("st5-ent").textContent = fx(layer.entropy[H], 3);
  const wTop = wMat[0].map((v, i) => ({ token: d.tokens[i], v, extra: (v * 100).toFixed(1) + "%" }))
    .sort((a, b) => b.v - a.v).slice(0, 5);
  $("st5-top").innerHTML = top5Bar(wTop);

  /* [6] 加权求和 */
  $("st6-shapes").textContent = `1×${d.n_heads}×${T}×${T} × V → 1×${d.n_heads}×${T}×${d.head_dim}`;
  $("st6-cat").textContent = dims(d.shapes.ctx_cat);
  $("st6-norm").textContent = fx(d.ctx_norm[L][H]);

  /* [7] 投影 + 残差 + LN（使用当前层 L 的真实校验误差） */
  $("st7-out").textContent = dims(d.shapes.attn_out);
  $("st7-sa").textContent = dims(d.shapes.sa_out);
  const ok1 = lm.attn_weights_max_abs_diff < 1e-5;
  const ok2 = lm.residual_ln_max_abs_diff < 1e-5;
  $("st7-check").innerHTML = `
    <span class="pill ${ok1 ? "" : "bad"}">${ok1 ? "✓" : "✗"} L${L} 注意力权重 max|Δ| = ${sci(lm.attn_weights_max_abs_diff)}</span>
    <span class="pill ${ok2 ? "" : "bad"}">${ok2 ? "✓" : "✗"} L${L} 残差+LN max|Δ| = ${sci(lm.residual_ln_max_abs_diff)}</span>`;

  /* [8] 跨层表 */
  const rows = d.layers.map((ly) => {
    const cls = Array.from({ length: T }, (_, j) => ly.weights.reduce((a, h) => a + h[0][j], 0) / d.n_heads);
    const peak = T > 2 ? argMax(cls, 1, T - 1).idx : 0;
    const ent = ly.entropy;
    let imin = 0, imax = 0;
    for (let i = 1; i < ent.length; i++) {
      if (ent[i] < ent[imin]) imin = i;
      if (ent[i] > ent[imax]) imax = i;
    }
    return {
      l: ly.l, tok: d.tokens[peak], p: cls[peak],
      mean: ent.reduce((a, b) => a + b, 0) / ent.length,
      imin, emin: ent[imin], imax, emax: ent[imax],
    };
  });
  $("st8-table").querySelector("tbody").innerHTML = rows.map((r) => `
    <tr class="${r.l === L ? "cur" : ""}" data-layer="${r.l}" title="点击切换到第 L${r.l} 层">
      <td>L${r.l}</td><td>${esc(r.tok)}</td><td class="hl">${(r.p * 100).toFixed(1)}%</td>
      <td>${fx(r.mean, 2)} / H${r.imin}(${fx(r.emin, 2)}) / H${r.imax}(${fx(r.emax, 2)})</td>
    </tr>`).join("");

  /* [9] 归因：A / B / C / D 四流派对照 + 忠实度定量检验 */
  const topWord = (scores) => scores.map((v, i) => ({ token: d.words[i], v })).sort((a, b) => b.v - a.v).slice(0, 5);
  $("st9-a").innerHTML = top5Bar(topWord(d.s_last));
  $("st9-b").innerHTML = top5Bar(topWord(d.s_roll));
  if (Array.isArray(d.s_occ_delta) && d.s_occ_delta.length === d.words.length) {
    const topOcc = d.s_occ_delta
      .map((dp, i) => ({ token: d.words[i], v: dp, extra: signedFx(dp, 3), negDir: dp < 0 }))
      .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
      .slice(0, 5);
    $("st9-c").innerHTML = top5Bar(topOcc);
  } else {
    $("st9-c").innerHTML = "<span class='note'>未启用遮蔽归因</span>";
  }
  if (Array.isArray(d.s_grad_raw) && d.s_grad_raw.length === d.words.length) {
    const topGrad = d.s_grad_raw
      .map((gv, i) => ({ token: d.words[i], v: gv, extra: signedFx(gv, 2), negDir: gv < 0 }))
      .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
      .slice(0, 5);
    $("st9-d").innerHTML = top5Bar(topGrad);
  } else {
    $("st9-d").innerHTML = "<span class='note'>未启用梯度归因</span>";
  }

  const faith = d.faithfulness || {};
  $("st9-faith").innerHTML = Object.values(faith).map((item) => {
    const kw = (item.top_k_words || []).join(", ");
    const suffText = item.sufficiency !== null && item.sufficiency !== undefined
      ? ` · Suff ${signedFx(item.sufficiency, 3)}`
      : "";
    return `<span class="pill info" title="Comprehensiveness ↑（删去 Top-k 降幅）/ Sufficiency ↓（仅留 Top-k 落差）">${esc(item.name)} [${esc(kw)}]：Comp ${signedFx(item.comprehensiveness, 4)}${suffText}</span>`;
  }).join("");

  $("st9-pred").innerHTML = `
    <span class="pill">预测 ${esc(d.pred.label)}</span>
    <span class="pill">置信度 ${fx(d.pred.confidence, 3)}</span>
    <span class="pill">层 ${d.n_layers} · 头 ${d.n_heads} · d_k ${d.head_dim}</span>`;

  /* 热力图（Canvas 高性能渲染） */
  buildHeatmapCanvas($("heatScores"), sMat, d.tokens, "scores");
  buildHeatmapCanvas($("heatWeights"), wMat, d.tokens, "weights");

  const clsPeak = argMax(wMat[0]);
  $("probeStats").innerHTML = `
    <div class="pstat"><span class="k">当前 L${L} · H${H}</span><span class="v">归一化熵 ${fx(layer.entropy[H])}</span></div>
    <div class="pstat"><span class="k">[CLS] 最关注</span><span class="v">${esc(d.tokens[clsPeak.idx])}（${(clsPeak.val * 100).toFixed(1)}%）</span></div>
    <div class="pstat"><span class="k">Q[CLS]·K[${esc(d.focus.token)}]</span><span class="v">${fx(d.dot[L][H])}</span></div>
    <div class="pstat"><span class="k">‖C[CLS]‖₂</span><span class="v">${fx(d.ctx_norm[L][H])}</span></div>
    <div class="pstat"><span class="k">缩放后打分范围</span><span class="v">${fx(layer.scaled_min, 2)} ~ ${fx(layer.scaled_max, 2)}</span></div>`;

  /* 词表（A / B / C / D 与删词 ΔP） */
  const hasOcc = Array.isArray(d.s_occ) && d.s_occ.length === d.words.length;
  const hasGrad = Array.isArray(d.s_grad) && d.s_grad.length === d.words.length;
  $("wordTable").querySelector("tbody").innerHTML = d.words.map((w, i) => {
    const dp = hasOcc ? d.s_occ_delta[i] : null;
    const cls = dp === null ? "" : (dp > 0.01 ? "pos-delta" : (dp < -0.005 ? "neg-delta" : ""));
    return `<tr>
      <td>${esc(w)}</td>
      <td>${fx(d.s_last[i])}</td>
      <td>${fx(d.s_roll[i])}</td>
      <td>${hasOcc ? fx(d.s_occ[i]) : "—"}</td>
      <td class="${cls}">${dp !== null ? signedFx(dp, 4) : "—"}</td>
      <td>${hasGrad ? fx(d.s_grad[i]) : "—"}</td>
    </tr>`;
  }).join("");

  /* 图（按需仅在新分析 ID 时赋值，切换 L/H 不重复拉图） */
  setImgOnce($("imgPipeline"), d.figures.pipeline);
  setImgOnce($("imgHeads"), d.figures.heads);
  setImgOnce($("imgLayers"), d.figures.layers);
  setImgOnce($("imgWords"), d.figures.words);
}

/* ---------- 载入一次分析 ---------- */
function loadData(d) {
  state.d = d;
  state.L = d.n_layers - 1;
  state.H = d.example_head;
  state.masked = new Set();
  state.cf = null;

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
  $("runState").style.color = "";
  $("runState").textContent = "拆解 6 层注意力与因果遮蔽归因中…";

  try {
    const r = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || `HTTP ${r.status}`);
    loadData(d);
    $("runState").textContent = `完成 · 6 层 × 12 头 + 4 种归因 · 后端 ${d.seconds}s · T = ${d.t}`;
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
  run();
});
$("hlTabs").addEventListener("click", (e) => {
  if (e.target.id === "cfReset") {
    state.masked.clear();
    state.cf = null;
    if (state.d) renderHighlight(state.d);
    return;
  }
  const b = e.target.closest("button[data-mode]");
  if (!b || !state.d) return;
  state.hlMode = b.dataset.mode;
  renderHighlight(state.d);
});
$("hlText").addEventListener("click", (e) => {
  const chip = e.target.closest(".hl-word[data-widx]");
  if (!chip || !state.d) return;
  const idx = +chip.dataset.widx;
  if (state.masked.has(idx)) state.masked.delete(idx);
  else state.masked.add(idx);
  renderHighlight(state.d);
  runCounterfactual();
});
$("layerSel").addEventListener("change", (e) => { state.L = +e.target.value; renderAll(); });
$("headSel").addEventListener("change", (e) => { state.H = +e.target.value; renderAll(); });
$("st8-table").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-layer]");
  if (!tr) return;
  state.L = +tr.dataset.layer;
  $("layerSel").value = state.L;
  renderAll();
});

run();
