/* AlphaFlow Live-Demo Frontend (100% offline-capable, zero CDN dependencies) */

const $ = (id) => document.getElementById(id);

const fmtPct = (v) =>
  v === null || v === undefined || Number.isNaN(Number(v))
    ? "—"
    : `${(Number(v) * 100).toFixed(2)}%`;

const fmtNum = (v, d = 2) =>
  v === null || v === undefined || Number.isNaN(Number(v))
    ? "—"
    : Number(v).toFixed(d);

async function apiFetch(url, options = {}) {
  const t0 = performance.now();
  const res = await fetch(url, options);
  const ms = Math.round(performance.now() - t0);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = body.detail || `HTTP ${res.status}`;
    throw new Error(msg);
  }
  return { body, status: res.status, ms };
}

/* Tab Switching */
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

/* Populate ticker dropdowns */
function populateSymbols(symbols) {
  const stockSelects = ["dir-symbol", "seg-symbol", "sim-symbol"];
  stockSelects.forEach((id) => {
    const sel = $(id);
    if (!sel) return;
    sel.innerHTML = symbols.map((s) => `<option value="${s}">${s}</option>`).join("");
  });
  const fcSel = $("fc-symbol");
  if (fcSel) {
    fcSel.innerHTML =
      `<option value="KSE100">KSE100 (Index)</option>` +
      symbols.map((s) => `<option value="${s}">${s}</option>`).join("");
  }
}

/* Load Health & Data Status */
async function loadOverview() {
  try {
    const { body: h } = await apiFetch("/health");
    const pill = $("health-pill");
    const loadedCount = Object.keys(h.loaded_models || {}).length;
    const totalCount = loadedCount + (h.missing_models || []).length;
    pill.textContent = `API: ${h.status.toUpperCase()} (${loadedCount}/${totalCount} models)`;
    pill.className = `pill ${h.status === "ok" ? "ok" : "degraded"}`;
    $("kpi-models").textContent = `${loadedCount} / ${totalCount}`;
    $("kpi-mode").textContent = `Mode: ${h.data_mode}`;
    $("kpi-refresh").textContent = h.last_data_refresh_utc
      ? String(h.last_data_refresh_utc).slice(0, 10)
      : "Sample Frozen";
  } catch (err) {
    const pill = $("health-pill");
    pill.textContent = "API Offline";
    pill.className = "pill error";
  }

  try {
    const { body: ds } = await apiFetch("/data/status");
    const d = ds.data;
    $("kpi-rows").textContent = `${d.stock_rows.toLocaleString()} rows`;
    $("kpi-range").textContent = `${d.unique_symbols} stocks (${d.stocks_date_range[0]} → ${d.stocks_date_range[1]})`;
  } catch (_) {
    $("kpi-rows").textContent = "Unavailable";
  }

  try {
    const { body: syms } = await apiFetch("/symbols");
    populateSymbols(syms.data.symbols || ["OGDC", "HBL", "LUCK", "SYS", "UBL"]);
  } catch (_) {
    populateSymbols(["OGDC", "HBL", "LUCK", "SYS", "UBL"]);
  }
}

/* Load Top Signals */
async function loadSignals() {
  const n = $("signals-count").value || 10;
  const tbody = $("signals-tbody");
  tbody.innerHTML = `<tr><td colspan="7" class="muted">Loading top ${n} signals...</td></tr>`;
  try {
    const { body } = await apiFetch(`/signals/top?n=${n}`);
    const rows = body.data.signals || [];
    if (!rows.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="muted">No signals available.</td></tr>`;
      return;
    }
    tbody.innerHTML = rows
      .map((r) => {
        const retClass = r.predicted_return_5d >= 0 ? "pos" : "neg";
        const dirBadge = r.predicted_direction === "UP" ? "up" : "down";
        const probPct = Math.round((r.prob_up_5d || 0) * 100);
        return `
          <tr>
            <td><strong>${r.symbol}</strong></td>
            <td class="muted">${r.sector_name || "—"}</td>
            <td>${fmtNum(r.close, 2)}</td>
            <td class="${retClass}"><strong>${fmtPct(r.predicted_return_5d)}</strong></td>
            <td>${fmtPct(r.predicted_volatility_5d)}</td>
            <td><span class="badge ${dirBadge}">${r.predicted_direction}</span></td>
            <td>
              <span class="prob-bar"><span class="prob-fill" style="width:${probPct}%"></span></span>
              ${probPct}%
            </td>
          </tr>`;
      })
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="7" class="neg">Error: ${err.message}</td></tr>`;
  }
}

/* Load Backtest Summary */
async function loadBacktest() {
  const tbody = $("bt-tbody");
  try {
    const { body } = await apiFetch("/backtest/summary");
    const bt = body.data;
    const net = bt.strategy_net || {};
    const gross = bt.strategy_gross || {};
    const bm = bt.benchmark_kse100 || {};
    const ic = bt.weekly_spearman_ic || {};

    $("kpi-bt-ret").textContent = fmtPct(net.total_return);
    $("kpi-bt-ret").className = `kpi-value ${net.total_return >= 0 ? "pos" : "neg"}`;
    $("kpi-bt-bm").textContent = `KSE-100 B&H: ${fmtPct(bm.total_return)} | Sharpe: ${fmtNum(net.sharpe_ratio)}`;
    $("kpi-ic").textContent = `${fmtNum(ic.mean, 4)} (t=${fmtNum(ic.t_stat, 2)})`;
    $("bt-note").textContent = bt.model_skill_note || "Walk-forward weekly backtest diagnostics.";

    const rows = [
      ["AlphaFlow Top-N (Net of Fees)", net],
      ["AlphaFlow Top-N (Gross)", gross],
      ["KSE-100 Buy & Hold (Benchmark)", bm],
    ];
    const sb = bt.simple_benchmarks || {};
    if (sb.equal_weight_all) rows.push(["Equal-Weight Liquid Universe", sb.equal_weight_all]);
    if (sb.momentum_12m) rows.push(["Trailing 12m Momentum", sb.momentum_12m]);
    if (sb.low_volatility_20d) rows.push(["Lowest 20d Volatility", sb.low_volatility_20d]);

    tbody.innerHTML = rows
      .map(
        ([name, m]) => `
        <tr>
          <td><strong>${name}</strong></td>
          <td class="${(m.total_return || 0) >= 0 ? "pos" : "neg"}">${fmtPct(m.total_return)}</td>
          <td>${fmtPct(m.annualized_return)}</td>
          <td>${fmtNum(m.sharpe_ratio, 2)}</td>
          <td class="neg">${fmtPct(m.max_drawdown)}</td>
        </tr>`
      )
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="5" class="neg">Error: ${err.message}</td></tr>`;
  }
}

/* Predict Direction by Symbol */
$("btn-predict-dir").addEventListener("click", async () => {
  const symbol = $("dir-symbol").value;
  const box = $("dir-result");
  box.textContent = `Scoring ${symbol}...`;
  try {
    const { body } = await apiFetch("/predict/direction", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbol }),
    });
    const d = body.data;
    const badge = d.predicted_direction === "UP" ? "up" : "down";
    box.innerHTML = `
      <strong>${d.symbol}</strong> →
      <span class="badge ${badge}">${d.predicted_direction}</span>
      &nbsp;|&nbsp; P(Up 5d): <strong>${fmtPct(d.prob_up_5d)}</strong>
      &nbsp;|&nbsp; <span class="muted">Model v${body.model_version}</span>`;
  } catch (err) {
    box.innerHTML = `<span class="neg">Error: ${err.message}</span>`;
  }
});

/* Predict Return & Volatility (Numeric Features) */
$("btn-preset-bull").addEventListener("click", () => {
  $("f-ret1").value = "0.025";
  $("f-ret5").value = "0.065";
  $("f-ret20").value = "0.120";
  $("f-vol20").value = "0.22";
  $("f-rsi").value = "66";
  $("f-vol").value = "14.5";
});

$("btn-preset-vol").addEventListener("click", () => {
  $("f-ret1").value = "-0.035";
  $("f-ret5").value = "-0.080";
  $("f-ret20").value = "-0.110";
  $("f-vol20").value = "0.52";
  $("f-rsi").value = "28";
  $("f-vol").value = "15.2";
});

$("btn-predict-ret").addEventListener("click", async () => {
  const box = $("ret-result");
  box.textContent = "Running regression inference...";
  const payload = {
    ret_1d: parseFloat($("f-ret1").value) || 0,
    ret_5d: parseFloat($("f-ret5").value) || 0,
    ret_20d: parseFloat($("f-ret20").value) || 0,
    vol_20d: parseFloat($("f-vol20").value) || 0.25,
    rsi_14: parseFloat($("f-rsi").value) || 50,
    log_volume: parseFloat($("f-vol").value) || 12,
  };
  try {
    const { body } = await apiFetch("/predict/return", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = body.data;
    box.innerHTML = `
      Predicted 5-Day Return: <strong class="${d.predicted_return_5d >= 0 ? "pos" : "neg"}">${fmtPct(d.predicted_return_5d)}</strong>
      &nbsp;|&nbsp; Predicted 5-Day Volatility: <strong>${fmtPct(d.predicted_volatility_5d)}</strong>
      &nbsp;|&nbsp; <span class="muted">Model v${body.model_version}</span>`;
  } catch (err) {
    box.innerHTML = `<span class="neg">Error: ${err.message}</span>`;
  }
});

/* Batch CSV Upload + Sample CSV Download */
$("btn-download-sample-csv").addEventListener("click", () => {
  const csv = "symbol\nOGDC\nHBL\nLUCK\nSYS\nUBL\n";
  const blob = new Blob([csv], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "alphaflow_sample_batch.csv";
  a.click();
});

$("btn-upload-csv").addEventListener("click", async () => {
  const fileInput = $("csv-file");
  const box = $("csv-result");
  if (!fileInput.files.length) {
    box.innerHTML = `<span class="neg">Please select a CSV file first (or click Download Sample CSV).</span>`;
    return;
  }
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  box.textContent = "Uploading and scoring batch CSV...";
  try {
    const { body } = await apiFetch("/predict/direction/batch", { method: "POST", body: fd });
    const preds = body.data.predictions || [];
    box.innerHTML =
      `<div><strong>Scored ${body.data.count} rows</strong> (v${body.model_version}):</div>` +
      preds
        .map(
          (p) =>
            `<span class="badge ${p.predicted_direction === "UP" ? "up" : "down"}" style="margin:4px 6px 0 0;">
              ${p.symbol || "ROW"}: ${p.predicted_direction} (${fmtPct(p.prob_up_5d)})
            </span>`
        )
        .join("");
  } catch (err) {
    box.innerHTML = `<span class="neg">Error: ${err.message}</span>`;
  }
});

/* Time Series Forecast + Inline SVG Chart */
function renderForecastChart(symbol, points) {
  const prices = points.map((p) => Number(p.predicted_close));
  const minP = Math.min(...prices);
  const maxP = Math.max(...prices);
  const pad = (maxP - minP) * 0.15 || 1;
  const lo = minP - pad;
  const hi = maxP + pad;
  const W = 520;
  const H = 170;

  const coords = points.map((p, i) => {
    const x = 40 + (i / Math.max(1, points.length - 1)) * (W - 60);
    const y = H - 25 - ((Number(p.predicted_close) - lo) / (hi - lo)) * (H - 45);
    return { x, y, ...p };
  });

  const polyline = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const dots = coords
    .map(
      (c) =>
        `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="3.5" fill="#38bdf8">
          <title>Step ${c.step}: ${fmtNum(c.predicted_close, 2)} (${fmtPct(c.predicted_return)})</title>
        </circle>`
    )
    .join("");

  return `
    <div style="margin-bottom:8px;"><strong>${symbol}</strong> — ${points.length}-Day Forecast Trajectory</div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      <line x1="40" y1="${H - 25}" x2="${W - 20}" y2="${H - 25}" stroke="#334155" stroke-width="1" />
      <text x="4" y="24" fill="#94a3b8" font-size="10">${fmtNum(hi, 1)}</text>
      <text x="4" y="${H - 22}" fill="#94a3b8" font-size="10">${fmtNum(lo, 1)}</text>
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${polyline}" />
      ${dots}
    </svg>
    <div class="muted" style="font-size:0.78rem;margin-top:6px;">
      Day 1: <strong>${fmtNum(prices[0], 2)}</strong> → Day ${points.length}: <strong>${fmtNum(prices[prices.length - 1], 2)}</strong>
    </div>`;
}

$("btn-forecast").addEventListener("click", async () => {
  const sym = $("fc-symbol").value;
  const h = $("fc-horizon").value || 10;
  const box = $("fc-chart");
  box.textContent = `Forecasting ${sym} (${h} days)...`;
  try {
    const { body } = await apiFetch(`/forecast/${sym}?horizon=${h}`);
    box.innerHTML = renderForecastChart(body.data.symbol, body.data.forecast || []);
  } catch (err) {
    box.innerHTML = `<span class="neg">Error: ${err.message}</span>`;
  }
});

/* Stock Segment */
$("btn-segment").addEventListener("click", async () => {
  const sym = $("seg-symbol").value;
  const box = $("seg-result");
  box.textContent = `Loading segment for ${sym}...`;
  try {
    const { body } = await apiFetch(`/segments/${sym}`);
    const d = body.data;
    box.innerHTML = `
      <div><strong>${d.symbol}</strong> — <span class="badge neutral">${d.cluster_label || `Cluster ${d.cluster_id}`}</span></div>
      <div style="margin-top:8px;" class="muted">
        Ann. Return: <strong>${fmtPct(d.ann_return)}</strong> &nbsp;|&nbsp;
        Ann. Volatility: <strong>${fmtPct(d.ann_volatility)}</strong> &nbsp;|&nbsp;
        Sharpe Proxy: <strong>${fmtNum(d.sharpe_proxy, 2)}</strong>
      </div>`;
  } catch (err) {
    box.innerHTML = `<span class="neg">Error: ${err.message}</span>`;
  }
});

/* Similar Stocks */
$("btn-similar").addEventListener("click", async () => {
  const sym = $("sim-symbol").value;
  const box = $("sim-result");
  box.textContent = `Finding peers for ${sym}...`;
  try {
    const { body } = await apiFetch(`/similar-stocks/${sym}?top_n=5`);
    const peers = body.data.similar_stocks || [];
    box.innerHTML = peers
      .map(
        (p) =>
          `<div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #1e293b;">
            <span><strong>${p.symbol}</strong> <span class="muted">(${p.sector_name || "—"})</span></span>
            <span class="badge neutral">Sim: ${fmtNum(p.similarity_score ?? p.similarity, 3)}</span>
          </div>`
      )
      .join("");
  } catch (err) {
    box.innerHTML = `<span class="neg">Error: ${err.message}</span>`;
  }
});

/* Portfolio Recommender */
$("btn-recommend").addEventListener("click", async () => {
  const risk_profile = $("rec-profile").value;
  const holdings = $("rec-holdings")
    .value.split(",")
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);
  const box = $("rec-result");
  box.textContent = "Generating recommendations...";
  try {
    const { body } = await apiFetch("/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ risk_profile, holdings, top_n: 5 }),
    });
    const recs = body.data.recommendations || [];
    box.innerHTML = recs
      .map(
        (r) =>
          `<div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #1e293b;">
            <span><strong>${r.symbol}</strong> <span class="muted">(${r.sector_name || "—"})</span></span>
            <span class="muted">Vol: ${fmtPct(r.ann_volatility)} | Score: <strong>${fmtNum(r.score ?? r.fit_score, 3)}</strong></span>
          </div>`
      )
      .join("");
  } catch (err) {
    box.innerHTML = `<span class="neg">Error: ${err.message}</span>`;
  }
});

/* Association Rules */
async function loadRules() {
  const leadLag = $("rules-leadlag").checked;
  const tbody = $("rules-tbody");
  tbody.innerHTML = `<tr><td colspan="5" class="muted">Loading market rules...</td></tr>`;
  try {
    const { body } = await apiFetch(`/rules?limit=15&lead_lag_only=${leadLag}`);
    const rules = body.data.rules || [];
    if (!rules.length) {
      tbody.innerHTML = `<tr><td colspan="5" class="muted">No rules matched this filter.</td></tr>`;
      return;
    }
    tbody.innerHTML = rules
      .map(
        (r) => `
        <tr>
          <td>${Array.isArray(r.antecedents) ? r.antecedents.join(", ") : r.antecedents}</td>
          <td><strong>${Array.isArray(r.consequents) ? r.consequents.join(", ") : r.consequents}</strong></td>
          <td>${fmtPct(r.support)}</td>
          <td>${fmtPct(r.confidence)}</td>
          <td><span class="badge neutral">${fmtNum(r.lift, 2)}x</span></td>
        </tr>`
      )
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="5" class="neg">Error: ${err.message}</td></tr>`;
  }
}

/* One-Click Live Demo Verification */
$("btn-run-checks").addEventListener("click", async () => {
  const card = $("probe-card");
  const grid = $("probe-results");
  card.style.display = "block";
  grid.innerHTML = `<div class="muted">Probing live endpoints...</div>`;

  const checks = [
    ["GET /health", () => apiFetch("/health")],
    ["GET /data/status", () => apiFetch("/data/status")],
    ["GET /signals/top?n=5", () => apiFetch("/signals/top?n=5")],
    ["GET /forecast/KSE100?horizon=5", () => apiFetch("/forecast/KSE100?horizon=5")],
    ["GET /rules?limit=5", () => apiFetch("/rules?limit=5")],
    ["GET /backtest/summary", () => apiFetch("/backtest/summary")],
  ];

  const results = await Promise.all(
    checks.map(async ([label, fn]) => {
      try {
        const res = await fn();
        return `<div class="probe-item">
          <span class="badge up">200 OK</span> <strong>${label}</strong>
          <div class="muted" style="margin-top:4px;">Latency: ${res.ms} ms</div>
        </div>`;
      } catch (err) {
        return `<div class="probe-item">
          <span class="badge down">FAIL</span> <strong>${label}</strong>
          <div class="neg" style="margin-top:4px;">${err.message}</div>
        </div>`;
      }
    })
  );
  grid.innerHTML = results.join("");
});

$("btn-load-signals").addEventListener("click", loadSignals);
$("btn-load-rules").addEventListener("click", loadRules);

/* Initial Bootstrap */
(async function init() {
  await loadOverview();
  await Promise.all([loadSignals(), loadBacktest(), loadRules()]);
})();
