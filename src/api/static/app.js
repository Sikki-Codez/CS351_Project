/* AlphaFlow Beginner-Friendly Dashboard (Zero jargon, zero hardcoded fake values, 100% live backend data) */

const $ = (id) => document.getElementById(id);

const fmtPct = (v, signed = false) => {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "N/A";
  const pct = (Number(v) * 100).toFixed(2);
  return signed && Number(v) > 0 ? `+${pct}%` : `${pct}%`;
};

const fmtPKR = (v) =>
  v === null || v === undefined || Number.isNaN(Number(v))
    ? "N/A"
    : `PKR ${Number(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

function stabilityBadge(vol) {
  if (vol === null || vol === undefined || Number.isNaN(Number(vol))) {
    return `<span class="badge low">N/A</span>`;
  }
  const v = Number(vol);
  if (v < 0.28) return `<span class="badge low">Calm &amp; Steady</span>`;
  if (v < 0.42) return `<span class="badge med">Moderate Swings</span>`;
  return `<span class="badge high">Big Swings</span>`;
}

function stabilityText(vol) {
  if (vol === null || vol === undefined || Number.isNaN(Number(vol))) return "N/A";
  const v = Number(vol);
  if (v < 0.28) return "Calm & Steady";
  if (v < 0.42) return "Moderate Swings";
  return "Big Swings";
}

const STYLE_LABELS = {
  conservative: "Play It Safe",
  moderate: "Balanced",
  aggressive: "Go for Growth",
};

const SECTOR_SHORT_MAP = {
  COMM: "Commercial Banks",
  OIL: "Oil & Gas Exploration",
  CEME: "Cement",
  FERT: "Fertilizer",
  POWE: "Power Generation",
  TECH: "Technology & Communication",
  PHAR: "Pharmaceuticals",
  TEXT: "Textile",
  AUTO: "Automobile",
  FOOD: "Food & Personal Care",
  CHEM: "Chemicals",
  INVE: "Investment Banks",
  INSU: "Insurance",
  REFI: "Refinery",
  ENGG: "Engineering",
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

/* Clean inline SVG Price Trend Chart */
function renderPriceChart(title, points, unitLabel = "PKR") {
  if (!points || !points.length) {
    return `<div class="muted">No trend data available for this selection.</div>`;
  }
  const prices = points.map((p) => Number(p.predicted_close));
  const minP = Math.min(...prices);
  const maxP = Math.max(...prices);
  const pad = (maxP - minP) * 0.2 || Math.max(1, minP * 0.01);
  const lo = minP - pad;
  const hi = maxP + pad;
  const W = 640;
  const H = 200;

  const coords = points.map((p, i) => {
    const x = 68 + (i / Math.max(1, points.length - 1)) * (W - 92);
    const y = H - 32 - ((Number(p.predicted_close) - lo) / (hi - lo)) * (H - 54);
    return { x, y, ...p };
  });

  const linePts = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
  const areaPts = `${coords[0].x.toFixed(1)},${H - 32} ${linePts} ${coords[coords.length - 1].x.toFixed(1)},${H - 32}`;
  const startP = prices[0];
  const endP = prices[prices.length - 1];
  const isUp = endP >= startP;
  const strokeColor = isUp ? "#0f766e" : "#b91c1c";
  const fillColor = isUp ? "rgba(20, 184, 166, 0.14)" : "rgba(239, 68, 68, 0.12)";
  const trendLabel = isUp ? "Upward Trend ▲" : "Slight Dip ▼";

  const dots = coords
    .map(
      (c) =>
        `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="4" fill="${strokeColor}">
          <title>${c.date}: ${Number(c.predicted_close).toLocaleString()} ${unitLabel}</title>
        </circle>`
    )
    .join("");

  return `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <strong>${title}</strong>
      <span class="${isUp ? "pos" : "neg"}">
        ${trendLabel} (${Number(startP).toLocaleString()} → ${Number(endP).toLocaleString()} ${unitLabel})
      </span>
    </div>
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
      <line x1="68" y1="${H - 32}" x2="${W - 20}" y2="${H - 32}" stroke="#cbd5e1" stroke-width="1" />
      <text x="6" y="26" fill="#64748b" font-size="11">${Number(hi).toLocaleString(undefined, { maximumFractionDigits: 1 })}</text>
      <text x="6" y="${H - 30}" fill="#64748b" font-size="11">${Number(lo).toLocaleString(undefined, { maximumFractionDigits: 1 })}</text>
      <text x="68" y="${H - 12}" fill="#64748b" font-size="11">${points[0].date}</text>
      <text x="${W - 88}" y="${H - 12}" fill="#64748b" font-size="11">${points[points.length - 1].date}</text>
      <polygon fill="${fillColor}" points="${areaPts}" />
      <polyline fill="none" stroke="${strokeColor}" stroke-width="2.8" points="${linePts}" />
      ${dots}
    </svg>`;
}

/* Translate raw pattern tokens into clear, beginner-friendly English */
function translateEventToken(token) {
  const exact = {
    MKT_UP_1PCT: "the overall KSE-100 market has a strong green day",
    MKT_DOWN_1PCT: "the overall KSE-100 market has a red day",
    NEXT_MKT_UP: "the overall market rises the very next day",
    NEXT_MKT_DOWN: "the overall market dips the very next day",
    HIGH_VOL_BREADTH: "many investors trade actively across the market",
  };
  if (exact[token]) return exact[token];

  if (token.startsWith("SEC_") && (token.endsWith("_UP") || token.endsWith("_DOWN"))) {
    const isUp = token.endsWith("_UP");
    const rawCode = token.replace(/^SEC_/, "").replace(/_(UP|DOWN)$/, "");
    const prefix = rawCode.slice(0, 4);
    const sectorName = SECTOR_SHORT_MAP[prefix] || rawCode;
    return isUp
      ? `${sectorName} companies rise together`
      : `${sectorName} companies dip together`;
  }
  return token.replaceAll("_", " ").toLowerCase();
}

/* 1. Personalized Beginner Investment Suggestions (Zero Hardcoded Fallbacks!) */
async function loadInvestmentSuggestions() {
  const style = $("adv-style").value;
  const rawBudget = $("adv-budget").value.trim();
  const budget = rawBudget !== "" && Number(rawBudget) >= 1000 ? Number(rawBudget) : null;
  const holdings = $("adv-holdings")
    .value.split(",")
    .map((s) => s.trim().toUpperCase())
    .filter(Boolean);

  const container = $("advisor-picks");
  container.innerHTML = `<div style="color:#cbd5e1;">Finding ${STYLE_LABELS[style]} companies from live PSX data...</div>`;

  try {
    const res = await fetchJson("/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ risk_profile: style, holdings, top_n: 4 }),
    });
    const recs = res.data.recommendations || [];
    if (!recs.length) {
      container.innerHTML = `<div style="color:#cbd5e1;">No companies matched. Try clearing the "Already Own" box.</div>`;
      return;
    }

    const perStockBudget = budget ? budget / recs.length : null;

    container.innerHTML = recs
      .map((r) => {
        const sig = allSignalsBySymbol[r.symbol];
        const hasPrice = sig && sig.close !== undefined && sig.close !== null;
        const price = hasPrice ? Number(sig.close) : null;
        const hasDir = sig && sig.predicted_direction;
        const isUp = hasDir && sig.predicted_direction === "UP";
        const outlookBadge = hasDir
          ? `<span class="badge ${isUp ? "up" : "down"}">${isUp ? "Likely Up ▲" : "Likely Dip ▼"}</span>`
          : stabilityBadge(r.ann_volatility);

        let budgetHtml = "";
        if (perStockBudget && price && price > 0) {
          const shares = Math.floor(perStockBudget / price);
          budgetHtml = `
            <div class="pick-alloc">
              <div>Suggested Split: <strong>${fmtPKR(Math.round(perStockBudget))}</strong></div>
              <div class="muted">${shares >= 1 ? `Buys about ${shares.toLocaleString()} share${shares > 1 ? "s" : ""} at today's price` : "Price per share is above this split amount"}</div>
            </div>`;
        }

        const reason = `Chosen for your "${STYLE_LABELS[style]}" preference with ${stabilityText(r.ann_volatility).toLowerCase()} price behavior${holdings.length ? " and diversification away from what you already hold" : ""}.`;

        return `
          <div class="pick-card">
            <div>
              <div class="pick-top">
                <div>
                  <div class="pick-symbol">${r.symbol}</div>
                  <div class="pick-sector">${r.sector_name || "KSE-100 Company"}</div>
                </div>
                ${outlookBadge}
              </div>
              <div style="margin-top:8px;font-size:0.86rem;display:flex;justify-content:space-between;">
                <span class="muted">Latest Price:</span>
                <strong>${price ? fmtPKR(price) : "N/A"}</strong>
              </div>
              <div style="margin-top:4px;font-size:0.86rem;display:flex;justify-content:space-between;">
                <span class="muted">Price Stability:</span>
                <span>${stabilityText(r.ann_volatility)}</span>
              </div>
            </div>

            ${budgetHtml}

            <p class="pick-reason">${reason}</p>

            <button class="btn small" onclick="inspectStockFromAnywhere('${r.symbol}')">
              Explore ${r.symbol} →
            </button>
          </div>`;
      })
      .join("");
  } catch (err) {
    container.innerHTML = `<div style="color:#fecaca;">Could not load suggestions right now: ${err.message}</div>`;
  }
}

/* 2. Today's Top Stocks & Honest Past Reality Check */
async function loadTopOpportunities() {
  const count = Number($("top-count").value) || 10;
  const tbody = $("opportunities-tbody");
  tbody.innerHTML = `<tr><td colspan="6" class="muted">Loading companies...</td></tr>`;
  try {
    const res = await fetchJson(`/signals/top?n=50`);
    const allRows = res.data.signals || [];
    allSignalsBySymbol = {};
    allRows.forEach((r) => {
      allSignalsBySymbol[r.symbol] = r;
    });

    const visible = allRows.slice(0, count);
    if (!visible.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted">No active companies available right now.</td></tr>`;
      return;
    }

    tbody.innerHTML = visible
      .map((r) => {
        const isUp = r.predicted_direction === "UP";
        return `
          <tr>
            <td><strong>${r.symbol}</strong></td>
            <td class="muted">${r.sector_name || "N/A"}</td>
            <td><strong>${fmtPKR(r.close)}</strong></td>
            <td>
              <span class="badge ${isUp ? "up" : "down"}">${isUp ? "Likely Up ▲" : "Likely Dip ▼"}</span>
            </td>
            <td>${stabilityBadge(r.predicted_volatility_5d)}</td>
            <td>
              <button class="btn small" onclick="inspectStockFromAnywhere('${r.symbol}')">See Details</button>
            </td>
          </tr>`;
      })
      .join("");
  } catch (_) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted">Company list is currently unavailable.</td></tr>`;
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
    $("hist-bm").className = `stat-val ${(bm.total_return || 0) >= 0 ? "pos" : "neg"}`;
    $("hist-dd").textContent = fmtPct(net.max_drawdown);
    $("hist-dd").className = "stat-val neg";

    const period = bt.test_period ? `${bt.test_period[0]} to ${bt.test_period[1]}` : "the test period";
    $("history-plain-note").textContent =
      `Honest takeaway (${period}): Buying and selling stocks every single week adds brokerage fees that eat into returns. For beginners, calmly holding a diversified mix of strong companies or the overall KSE-100 market is often safer than frequent trading.`;
  } catch (_) {
    $("history-plain-note").textContent = "Past test summary is currently unavailable.";
  }
}

/* 3. Explore a Company */
window.inspectStockFromAnywhere = function (symbol) {
  $("inspect-symbol").value = symbol;
  switchTab("stock");
  analyzeSelectedStock();
  window.scrollTo({ top: 340, behavior: "smooth" });
};

async function analyzeSelectedStock() {
  const sym = ($("inspect-symbol").value || "").trim().toUpperCase();
  const horizon = Number($("inspect-horizon").value) || 10;
  if (!sym) return;

  $("st-price").textContent = "Loading...";
  $("stock-forecast-chart").innerHTML = `<div class="muted">Fetching live PSX data and analyzing ${sym}...</div>`;
  $("similar-peers-grid").innerHTML = `<div class="muted">Checking similar companies...</div>`;

  try {
    const res = await fetchJson(`/company/${encodeURIComponent(sym)}?horizon=${horizon}`);
    const d = res.data;
    const isUp = d.predicted_direction === "UP";
    const seg = d.segment || {};
    const sourceTag = d.fetched_live ? " (Fetched Live from PSX)" : "";

    $("st-price").innerHTML = `${fmtPKR(d.close)} <div class="muted" style="font-size:0.74rem;font-weight:500;">${d.date}${sourceTag}</div>`;
    $("st-outlook").innerHTML = `<span class="badge ${isUp ? "up" : "down"}">${isUp ? "Likely Up ▲" : "Likely Dip ▼"}</span>`;
    $("st-style").textContent = `${seg.cluster_label || "N/A"} (${d.sector_name || "PSX"})`;
    $("st-stability").innerHTML = stabilityBadge(seg.ann_volatility ?? d.predicted_volatility_5d);

    $("stock-forecast-chart").innerHTML = renderPriceChart(
      `${d.symbol} — Projected Price Over Next ${horizon} Trading Days`,
      d.forecast || [],
      "PKR"
    );

    const peers = d.similar_stocks || [];
    if (!peers.length) {
      $("similar-peers-grid").innerHTML = `<div class="muted">Live on-demand company — peer comparison is available for core KSE-100 companies.</div>`;
    } else {
      $("similar-peers-grid").innerHTML = peers
        .map((p) => {
          const score = p.similarity_score ?? p.similarity;
          const matchLabel =
            score === undefined || score === null
              ? "Similar Behavior"
              : Number(score) >= 0.75
                ? "Very Similar Behavior"
                : "Similar Behavior";
          return `
            <div class="peer-card" onclick="inspectStockFromAnywhere('${p.symbol}')">
              <div style="font-weight:800;">${p.symbol}</div>
              <div class="muted" style="font-size:0.78rem;">${p.sector_name || "KSE-100"}</div>
              <div style="margin-top:6px;font-size:0.78rem;color:#0f766e;font-weight:600;">
                ${matchLabel}
              </div>
            </div>`;
        })
        .join("");
    }
  } catch (err) {
    $("st-price").textContent = "N/A";
    $("st-outlook").textContent = "N/A";
    $("stock-forecast-chart").innerHTML = `<div class="neg">${err.message}</div>`;
    $("similar-peers-grid").innerHTML = "";
  }
}

/* Dynamically Refresh Today's Top 10 Most Active KSE-100 Companies from Live PSX */
async function refreshDailyTop10() {
  const btn = $("btn-refresh-top10");
  btn.disabled = true;
  btn.textContent = "Fetching Live Top 10 from PSX...";
  try {
    const res = await fetchJson("/market/refresh?top_n=10", { method: "POST" });
    const info = res.data;
    availableSymbols = info.symbols || availableSymbols;
    $("psx-symbol-list").innerHTML = availableSymbols.map((s) => `<option value="${s}"></option>`).join("");
    $("market-status-text").textContent =
      `Live PSX Top ${info.count} Active • Updated ${info.latest_date}`;
    await Promise.all([loadTopOpportunities(), loadInvestmentSuggestions()]);
  } catch (err) {
    alert(`Could not refresh live PSX Top 10: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Refresh Today's Live Top 10";
  }
}

/* 4. Overall Market (KSE-100) */
async function loadMarketTrends() {
  try {
    const fc = await fetchJson("/forecast/KSE100?horizon=10");
    $("kse-forecast-chart").innerHTML = renderPriceChart(
      "KSE-100 Market Index — Next 10 Trading Days",
      fc.data.forecast || [],
      "pts"
    );
  } catch (_) {
    $("kse-forecast-chart").innerHTML = `<div class="muted">KSE-100 market trend is unavailable.</div>`;
  }
  await loadMarketPatterns();
}

async function loadMarketPatterns() {
  const nextDayOnly = $("trends-nextday").checked;
  const list = $("patterns-list");
  list.innerHTML = `<div class="muted">Loading historical patterns...</div>`;
  try {
    const res = await fetchJson(`/rules?limit=8&lead_lag_only=${nextDayOnly}`);
    const rules = res.data.rules || [];
    if (!rules.length) {
      list.innerHTML = `<div class="muted">No strong patterns matched this filter.</div>`;
      return;
    }
    list.innerHTML = rules
      .map((r) => {
        const when = (r.antecedents || []).map(translateEventToken).join(" and ");
        const then = (r.consequents || []).map(translateEventToken).join(" and ");
        const confPct = r.confidence !== undefined ? `${Math.round(Number(r.confidence) * 100)}% of those days` : "";
        return `
          <div class="pattern-item">
            <div>
              Historically, when <strong>${when}</strong>, <strong>${then}</strong>.
            </div>
            ${confPct ? `<span class="badge low">Observed on ${confPct}</span>` : ""}
          </div>`;
      })
      .join("");
  } catch (_) {
    list.innerHTML = `<div class="muted">Market patterns are currently unavailable.</div>`;
  }
}

/* 5. Watchlist CSV Upload & Simple What-If Tester */
$("btn-sample-watchlist").addEventListener("click", () => {
  const sample = availableSymbols.slice(0, 5);
  const csv = "symbol\n" + sample.join("\n") + "\n";
  const blob = new Blob([csv], { type: "text/csv" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "my_psx_stocks.csv";
  a.click();
});

$("btn-score-watchlist").addEventListener("click", async () => {
  const fileInput = $("watchlist-file");
  const out = $("watchlist-results");
  if (!fileInput.files.length) {
    out.innerHTML = `<span class="neg">Please pick a CSV file first (or click Download Example CSV).</span>`;
    return;
  }
  const fd = new FormData();
  fd.append("file", fileInput.files[0]);
  out.textContent = "Checking your stock list...";
  try {
    const res = await fetchJson("/predict/direction/batch", { method: "POST", body: fd });
    const preds = res.data.predictions || [];
    out.innerHTML =
      `<div style="margin-bottom:8px;"><strong>Next-Week Outlook (${preds.length} companies):</strong></div>` +
      preds
        .map((p) => {
          const isUp = p.predicted_direction === "UP";
          return `<div style="display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #e2e8f0;">
            <strong>${p.symbol || "Company"}</strong>
            <span class="badge ${isUp ? "up" : "down"}">${isUp ? "Likely Up ▲" : "Likely Dip ▼"}</span>
          </div>`;
        })
        .join("");
  } catch (err) {
    out.innerHTML = `<span class="neg">${err.message}</span>`;
  }
});

$("btn-run-sim").addEventListener("click", async () => {
  const out = $("sim-outcome");
  out.textContent = "Checking scenario...";
  const payload = {
    ret_1d: parseFloat($("sim-d1").value),
    ret_5d: parseFloat($("sim-d5").value),
    vol_20d: parseFloat($("sim-vol").value),
  };
  try {
    const res = await fetchJson("/predict/return", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = res.data;
    const isPos = Number(d.predicted_return_5d) >= 0;
    const directionWords = isPos
      ? "slight upward move"
      : "slight downward dip";
    out.innerHTML = `
      <div>
        <strong>Scenario Verdict:</strong> Our model estimates a
        <span class="${isPos ? "pos" : "neg"}">${directionWords} (${fmtPct(d.predicted_return_5d, true)})</span>
        over the next 5 trading days, with ${stabilityBadge(d.predicted_volatility_5d)} price behavior.
      </div>`;
  } catch (err) {
    out.innerHTML = `<span class="neg">${err.message}</span>`;
  }
});

/* Event Listeners */
$("btn-suggest-invest").addEventListener("click", loadInvestmentSuggestions);
$("btn-refresh-top10").addEventListener("click", refreshDailyTop10);
$("top-count").addEventListener("change", loadTopOpportunities);
$("btn-inspect-stock").addEventListener("click", analyzeSelectedStock);
$("inspect-symbol").addEventListener("keydown", (e) => {
  if (e.key === "Enter") analyzeSelectedStock();
});
$("trends-nextday").addEventListener("change", loadMarketPatterns);

/* Initial Bootstrap */
(async function init() {
  try {
    const [dsRes, symRes] = await Promise.all([
      fetchJson("/data/status"),
      fetchJson("/symbols"),
    ]);
    const ds = dsRes.data;
    availableSymbols = symRes.data.symbols || [];
    const latestDate = ds.stocks_date_range ? ds.stocks_date_range[1] : "";
    $("market-status-text").textContent =
      `Live PSX Data • ${ds.unique_symbols} Companies${latestDate ? ` • Updated ${latestDate}` : ""}`;

    $("psx-symbol-list").innerHTML = availableSymbols
      .map((s) => `<option value="${s}"></option>`)
      .join("");
    if (availableSymbols.length && !$("inspect-symbol").value) {
      $("inspect-symbol").value = availableSymbols[0];
    }
  } catch (_) {
    $("market-status-text").textContent = "PSX Data Ready";
  }

  await loadTopOpportunities();
  await Promise.all([
    loadInvestmentSuggestions(),
    loadHistoricalTrackRecord(),
    analyzeSelectedStock(),
    loadMarketTrends(),
  ]);
})();
