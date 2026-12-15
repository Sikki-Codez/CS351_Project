/* AlphaFlow Investor-Friendly Dashboard (100% offline-capable, zero jargon) */

const $ = (id) => document.getElementById(id);

const fmtPct = (v, signed = false) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  const pct = (Number(v) * 100).toFixed(2);
  return signed && Number(v) > 0 ? `+${pct}%` : `${pct}%`;
};

const fmtPKR = (v) =>
  v === null || v === undefined || Number.isNaN(Number(v))
    ? "—"
    : `PKR ${Number(v).toLocaleString(undefined, { maximumFractionDigits: 2 })}`;

const riskBadge = (vol) => {
  const v = Number(vol || 0);
  if (v < 0.28) return `<span class="badge low">Low Risk</span>`;
  if (v < 0.42) return `<span class="badge med">Moderate Risk</span>`;
  return `<span class="badge high">Higher Risk</span>`;
};

const STYLE_LABELS = {
  conservative: "Safe & Steady",
  moderate: "Balanced Growth",
  aggressive: "High Growth",
};

let allSignalsBySymbol = {};
let availableSymbols = [];

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Unable to load data right now.");
  return data;
}

/* Tab switching */
function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

/* Budget quick-select chips */
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    $("adv-budget").value = chip.dataset.budget;
    loadInvestmentSuggestions();
  });
});

/* Render clean SVG price projection chart */
function renderPriceChart(title, points) {
  if (!points || !points.length) return `<div class="muted">No forecast data available.</div>`;
  const prices = points.map((p) => Number(p.predicted_close));
  const minP = Math.min(...prices);
  const maxP = Math.max(...prices);
  const pad = (maxP - minP) * 0.18 || Math.max(1, minP * 0.01);
  const lo = minP - pad;
  const hi = maxP + pad;
  const W = 640;
  const H = 200;

  const coords = points.map((p, i) => {
    const x = 62 + (i / Math.max(1, points.length - 1)) * (W - 86);
    const y = H - 32 - ((Number(p.predicted_close) - lo) / (hi - lo)) * (H - 54);
    return { x, y, ...p };
  });

  const linePts = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaPts = `${coords[0].x.toFixed(1)},${H - 32} ${linePts} ${coords[coords.length - 1].x.toFixed(1)},${H - 32}`;
  const startP = prices[0];
  const endP = prices[prices.length - 1];
  const changePct = startP > 0 ? (endP - startP) / startP : 0;
  const strokeColor = changePct >= 0 ? "#0f766e" : "#b91c1c";
  const fillColor = changePct >= 0 ? "rgba(20, 184, 166, 0.14)" : "rgba(239, 68, 68, 0.12)";

  const dots = coords
    .map(
      (c) =>
        `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="4" fill="${strokeColor}">
          <title>${c.date}: ${Number(c.predicted_close).toLocaleString()}</title>
        </circle>`
    )
    .join("");

  return `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <strong>${title}</strong>
      <span class="${changePct >= 0 ? "pos" : "neg"}">
        Projected Change: ${fmtPct(changePct, true)} (${Number(startP).toLocaleString()} → ${Number(endP).toLocaleString()})
      </span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      <line x1="62" y1="${H - 32}" x2="${W - 20}" y2="${H - 32}" stroke="#cbd5e1" stroke-width="1" />
      <text x="6" y="26" fill="#64748b" font-size="11">${Number(hi).toLocaleString(undefined, { maximumFractionDigits: 1 })}</text>
      <text x="6" y="${H - 30}" fill="#64748b" font-size="11">${Number(lo).toLocaleString(undefined, { maximumFractionDigits: 1 })}</text>
      <text x="62" y="${H - 12}" fill="#64748b" font-size="11">${points[0].date}</text>
      <text x="${W - 88}" y="${H - 12}" fill="#64748b" font-size="11">${points[points.length - 1].date}</text>
      <polygon fill="${fillColor}" points="${areaPts}" />
      <polyline fill="none" stroke="${strokeColor}" stroke-width="2.8" points="${linePts}" />
      ${dots}
    </svg>`;
}

/* Translate market event codes into plain investor English */
function translateEventToken(token) {
  const map = {
    MKT_UP_1PCT: "the KSE-100 Index rises over 1%",
    MKT_DOWN_1PCT: "the KSE-100 Index drops over 1%",
    NEXT_MKT_UP: "the KSE-100 Index finishes higher the next day",
    NEXT_MKT_DOWN: "the KSE-100 Index dips the next day",
    HIGH_VOL_BREADTH: "trading volume surges across the market",
  };
  if (map[token]) return map[token];
  if (token.startsWith("SEC_") && token.endsWith("_UP")) {
    const sec = token.replace("SEC_", "").replace("_UP", "");
    return `the ${sec} sector rallies strongly`;
  }
  if (token.startsWith("SEC_") && token.endsWith("_DOWN")) {
    const sec = token.replace("SEC_", "").replace("_DOWN", "");
    return `the ${sec} sector pulls back`;
  }
  return token.replaceAll("_", " ").toLowerCase();
}

/* 1. Personalized Investment Suggestions */
async function loadInvestmentSuggestions() {
  const style = $("adv-style").value;
  const budget = Math.max(5000, Number($("adv-budget").value) || 100000);
  const holdings = $("adv-holdings")
    .value.split(",")
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);

  const container = $("advisor-picks");
  container.innerHTML = `<div style="color:#cbd5e1;">Finding the best ${STYLE_LABELS[style]} stocks for your budget...</div>`;

  try {
    const res = await fetchJson("/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ risk_profile: style, holdings, top_n: 4 }),
    });
    const recs = res.data.recommendations || [];
    if (!recs.length) {
      container.innerHTML = `<div style="color:#cbd5e1;">No matching suggestions found. Try removing some excluded stocks.</div>`;
      return;
    }

    const perStockBudget = budget / recs.length;
    const allocPct = Math.round(100 / recs.length);

    container.innerHTML = recs
      .map((r) => {
        const sig = allSignalsBySymbol[r.symbol] || {};
        const price = Number(sig.close || 0);
        const estShares = price > 0 ? Math.max(1, Math.floor(perStockBudget / price)) : null;
        const isUp = sig.predicted_direction === "UP";
        const probPct = sig.prob_up_5d ? Math.round(sig.prob_up_5d * 100) : null;
        const outlookBadge = sig.predicted_direction
          ? `<span class="badge ${isUp ? "up" : "down"}">${isUp ? "Expected Up ▲" : "Caution ▼"}</span>`
          : riskBadge(r.ann_volatility);

        const reason = isUp
          ? `Matches your ${STYLE_LABELS[style]} style with a ${probPct || 55}% upward 5-day outlook and helps diversify your portfolio.`
          : `Fits your ${STYLE_LABELS[style]} risk profile (${fmtPct(r.ann_volatility)} annual swing) for long-term diversification.`;

        return `
          <div class="pick-card">
            <div>
              <div class="pick-top">
                <div>
                  <div class="pick-symbol">${r.symbol}</div>
                  <div class="pick-sector">${r.sector_name || "KSE-100 Constituent"}</div>
                </div>
                ${outlookBadge}
              </div>
              <div style="margin-top:8px;font-size:0.84rem;display:flex;justify-content:space-between;">
                <span class="muted">Share Price:</span>
                <strong>${price > 0 ? fmtPKR(price) : "Active"}</strong>
              </div>
              <div style="margin-top:4px;font-size:0.84rem;display:flex;justify-content:space-between;">
                <span class="muted">Expected 5d Move:</span>
                <span class="${(sig.predicted_return_5d || 0) >= 0 ? "pos" : "neg"}">${fmtPct(sig.predicted_return_5d, true)}</span>
              </div>
            </div>

            <div class="pick-alloc">
              <div>Suggested Split (${allocPct}%): <strong>${fmtPKR(Math.round(perStockBudget))}</strong></div>
              ${estShares ? `<div class="muted">≈ ${estShares.toLocaleString()} shares at current price</div>` : ""}
            </div>

            <p class="pick-reason">${reason}</p>

            <button class="btn small" onclick="inspectStockFromAnywhere('${r.symbol}')">
              Inspect ${r.symbol} Details →
            </button>
          </div>`;
      })
      .join("");
  } catch (err) {
    container.innerHTML = `<div style="color:#fecaca;">Could not generate suggestions right now.</div>`;
  }
}

/* 2. Today's Top Opportunities & Historical Summary */
async function loadTopOpportunities() {
  const count = $("top-count").value || 10;
  const tbody = $("opportunities-tbody");
  tbody.innerHTML = `<tr><td colspan="7" class="muted">Loading top PSX stocks...</td></tr>`;
  try {
    const res = await fetchJson(`/signals/top?n=50`);
    const allRows = res.data.signals || [];
    allSignalsBySymbol = {};
    allRows.forEach((r) => {
      allSignalsBySymbol[r.symbol] = r;
    });

    const visible = allRows.slice(0, Number(count));
    tbody.innerHTML = visible
      .map((r) => {
        const isUp = r.predicted_direction === "UP";
        const conf = Math.round((isUp ? r.prob_up_5d : 1 - r.prob_up_5d) * 100);
        return `
          <tr>
            <td><strong>${r.symbol}</strong></td>
            <td class="muted">${r.sector_name || "—"}</td>
            <td>${fmtPKR(r.close)}</td>
            <td>
              <span class="badge ${isUp ? "up" : "down"}">${isUp ? "Expected Up ▲" : "Caution ▼"}</span>
              <span class="muted" style="font-size:0.78rem;margin-left:4px;">${conf}%</span>
            </td>
            <td class="${r.predicted_return_5d >= 0 ? "pos" : "neg"}">${fmtPct(r.predicted_return_5d, true)}</td>
            <td>${riskBadge(r.predicted_volatility_5d)}</td>
            <td>
              <button class="btn small" onclick="inspectStockFromAnywhere('${r.symbol}')">Inspect</button>
            </td>
          </tr>`;
      })
      .join("");
  } catch (_) {
    tbody.innerHTML = `<tr><td colspan="7" class="muted">Market opportunities are currently unavailable.</td></tr>`;
  }
}

async function loadHistoricalTrackRecord() {
  try {
    const res = await fetchJson("/backtest/summary");
    const bt = res.data;
    const net = bt.strategy_net || {};
    const bm = bt.benchmark_kse100 || {};

    $("hist-net").textContent = fmtPct(net.total_return, true);
    $("hist-net").className = `stat-val ${(net.total_return || 0) >= 0 ? "pos" : "neg"}`;
    $("hist-bm").textContent = fmtPct(bm.total_return, true);
    $("hist-dd").textContent = fmtPct(net.max_drawdown);
    $("hist-dd").className = "stat-val neg";
    $("hist-hit").textContent = fmtPct(net.hit_rate);
    $("history-plain-note").textContent =
      "Transparency note: Frequent weekly trading incurs brokerage fees. For many long-term investors, calmly holding diversified KSE-100 leaders or the index itself can outperform frequent switching.";
  } catch (_) {
    $("history-plain-note").textContent = "Historical performance summary unavailable.";
  }
}

/* 3. Stock Deep-Dive & Price Projection */
window.inspectStockFromAnywhere = function (symbol) {
  $("inspect-symbol").value = symbol;
  switchTab("stock");
  analyzeSelectedStock();
  window.scrollTo({ top: 340, behavior: "smooth" });
};

async function analyzeSelectedStock() {
  const sym = $("inspect-symbol").value;
  const horizon = Number($("inspect-horizon").value) || 10;
  if (!sym) return;

  $("stock-forecast-chart").innerHTML = `<div class="muted">Analyzing ${sym}...</div>`;
  $("similar-peers-grid").innerHTML = `<div class="muted">Finding similar companies...</div>`;

  try {
    const [dirRes, segRes, fcRes, simRes] = await Promise.all([
      fetchJson("/predict/direction", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symbol: sym }),
      }),
      fetchJson(`/segments/${sym}`),
      fetchJson(`/forecast/${sym}?horizon=${horizon}`),
      fetchJson(`/similar-stocks/${sym}?top_n=4`),
    ]);

    const d = dirRes.data;
    const s = segRes.data;
    const isUp = d.predicted_direction === "UP";
    const conf = Math.round((isUp ? d.prob_up_5d : 1 - d.prob_up_5d) * 100);

    $("st-outlook").innerHTML = `<span class="badge ${isUp ? "up" : "down"}">${isUp ? "Expected Up ▲" : "Caution ▼"} (${conf}%)</span>`;
    $("st-style").textContent = s.cluster_label || "Core Stock";
    $("st-annret").textContent = fmtPct(s.ann_return, true);
    $("st-annret").className = `stat-val ${(s.ann_return || 0) >= 0 ? "pos" : "neg"}`;
    $("st-vol").textContent = fmtPct(s.ann_volatility);

    $("stock-forecast-chart").innerHTML = renderPriceChart(
      `${sym} — ${horizon}-Day Price Projection (PKR)`,
      fcRes.data.forecast || []
    );

    const peers = simRes.data.similar_stocks || [];
    $("similar-peers-grid").innerHTML = peers
      .map(
        (p) => `
        <div class="peer-card" onclick="inspectStockFromAnywhere('${p.symbol}')">
          <div style="font-weight:800;">${p.symbol}</div>
          <div class="muted" style="font-size:0.78rem;">${p.sector_name || "KSE-100"}</div>
          <div style="margin-top:6px;font-size:0.78rem;color:#0f766e;font-weight:600;">
            ${Math.round((p.similarity_score ?? p.similarity ?? 0.5) * 100)}% Behavior Match
          </div>
        </div>`
      )
      .join("");
  } catch (err) {
    $("stock-forecast-chart").innerHTML = `<div class="neg">${err.message}</div>`;
  }
}

/* 4. PSX Market Trends (KSE-100 Forecast + Plain-English Patterns) */
async function loadMarketTrends() {
  try {
    const fc = await fetchJson("/forecast/KSE100?horizon=10");
    $("kse-forecast-chart").innerHTML = renderPriceChart(
      "KSE-100 Index — Projected Next 10 Trading Days",
      fc.data.forecast || []
    );
  } catch (_) {
    $("kse-forecast-chart").innerHTML = `<div class="muted">KSE-100 forecast unavailable.</div>`;
  }
  await loadMarketPatterns();
}

async function loadMarketPatterns() {
  const nextDayOnly = $("trends-nextday").checked;
  const list = $("patterns-list");
  list.innerHTML = `<div class="muted">Loading historical market patterns...</div>`;
  try {
    const res = await fetchJson(`/rules?limit=10&lead_lag_only=${nextDayOnly}`);
    const rules = res.data.rules || [];
    if (!rules.length) {
      list.innerHTML = `<div class="muted">No strong patterns matched this filter.</div>`;
      return;
    }
    list.innerHTML = rules
      .map((r) => {
        const when = (r.antecedents || []).map(translateEventToken).join(" and ");
        const then = (r.consequents || []).map(translateEventToken).join(" and ");
        const confPct = Math.round((r.confidence || 0) * 100);
        return `
          <div class="pattern-item">
            <div>
              When <strong>${when}</strong>, <strong>${then}</strong>.
            </div>
            <div style="font-size:0.82rem;">
              <span class="badge low">${confPct}% of the time</span>
              <span class="muted" style="margin-left:6px;">${Number(r.lift || 1).toFixed(1)}× stronger than chance</span>
            </div>
          </div>`;
      })
      .join("");
  } catch (_) {
    list.innerHTML = `<div class="muted">Market patterns unavailable.</div>`;
  }
}

/* 5. Watchlist CSV Upload & What-If Calculator */
$("btn-sample-watchlist").addEventListener("click", () => {
  const sample = availableSymbols.slice(0, 5);
  const csv = "symbol\n" + (sample.length ? sample.join("\n") : "OGDC\nHBL\nLUCK\nSYS\nUBL") + "\n";
  const blob = new Blob([csv], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "my_psx_watchlist.csv";
  a.click();
});

$("btn-score-watchlist").addEventListener("click", async () => {
  const fileInput = $("watchlist-file");
  const out = $("watchlist-results");
  if (!fileInput.files.length) {
    out.innerHTML = `<span class="neg">Please select a CSV file first (or click Download Example Watchlist).</span>`;
    return;
  }
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  out.textContent = "Checking your watchlist...";
  try {
    const res = await fetchJson("/predict/direction/batch", { method: "POST", body: fd });
    const preds = res.data.predictions || [];
    out.innerHTML =
      `<div style="margin-bottom:8px;"><strong>Watchlist Outlook (${preds.length} companies):</strong></div>` +
      preds
        .map((p) => {
          const isUp = p.predicted_direction === "UP";
          const conf = Math.round((isUp ? p.prob_up_5d : 1 - p.prob_up_5d) * 100);
          return `<div style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #e2e8f0;">
            <strong>${p.symbol || "Stock"}</strong>
            <span class="badge ${isUp ? "up" : "down"}">${isUp ? "Expected Up ▲" : "Caution ▼"} (${conf}%)</span>
          </div>`;
        })
        .join("");
  } catch (err) {
    out.innerHTML = `<span class="neg">${err.message}</span>`;
  }
});

$("btn-run-sim").addEventListener("click", async () => {
  const out = $("sim-outcome");
  out.textContent = "Estimating 5-day outcome...";
  const payload = {
    ret_1d: (parseFloat($("sim-d1").value) || 0) / 100,
    ret_5d: (parseFloat($("sim-d5").value) || 0) / 100,
    vol_20d: (parseFloat($("sim-vol").value) || 25) / 100,
    rsi_14: parseFloat($("sim-rsi").value) || 50,
  };
  try {
    const res = await fetchJson("/predict/return", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = res.data;
    out.innerHTML = `
      <div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px;">
        <div>Expected 5-Day Change: <span class="${d.predicted_return_5d >= 0 ? "pos" : "neg"}">${fmtPct(d.predicted_return_5d, true)}</span></div>
        <div>Expected Risk Level: ${riskBadge(d.predicted_volatility_5d)} <span class="muted">(${fmtPct(d.predicted_volatility_5d)})</span></div>
      </div>`;
  } catch (err) {
    out.innerHTML = `<span class="neg">${err.message}</span>`;
  }
});

/* Event Listeners */
$("btn-suggest-invest").addEventListener("click", loadInvestmentSuggestions);
$("top-count").addEventListener("change", loadTopOpportunities);
$("btn-inspect-stock").addEventListener("click", analyzeSelectedStock);
$("trends-nextday").addEventListener("change", loadMarketPatterns);

/* Initial Page Bootstrap */
(async function init() {
  try {
    const [dsRes, symRes] = await Promise.all([
      fetchJson("/data/status"),
      fetchJson("/symbols"),
    ]);
    const ds = dsRes.data;
    availableSymbols = symRes.data.symbols || [];
    $("market-status-text").textContent =
      `PSX KSE-100 • ${ds.unique_symbols} Active Companies • Updated ${ds.stocks_date_range[1]}`;

    $("inspect-symbol").innerHTML = availableSymbols
      .map((s) => `<option value="${s}">${s}</option>`)
      .join("");
  } catch (_) {
    $("market-status-text").textContent = "PSX Market Insights Ready";
  }

  await loadTopOpportunities();
  await Promise.all([
    loadInvestmentSuggestions(),
    loadHistoricalTrackRecord(),
    analyzeSelectedStock(),
    loadMarketTrends(),
  ]);
})();
