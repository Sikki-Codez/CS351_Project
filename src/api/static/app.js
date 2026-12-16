/* AlphaFlow Minimal Investor Dashboard — Invest vs Avoid + Browsable Company Trends */

const $ = (id) => document.getElementById(id);

const fmtPKR = (v, decimals = 2) =>
  v === null || v === undefined || Number.isNaN(Number(v))
    ? "N/A"
    : `PKR ${Number(v).toLocaleString(undefined, { minimumFractionDigits: decimals, maximumFractionDigits: decimals })}`;

function steadinessLabel(vol) {
  const v = Number(vol || 0);
  if (v < 0.28) return "Calm & Steady";
  if (v < 0.42) return "Normal Ups & Downs";
  return "Jumps Around a Lot";
}

let loadedSymbols = [];
let activeSymbol = "";

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Unable to load data right now.");
  return data;
}

/* Inline SVG Predicted Trend Chart */
function renderTrendChart(title, points) {
  if (!points || !points.length) {
    return `<div class="muted">No predicted trend available.</div>`;
  }
  const prices = points.map((p) => Number(p.predicted_close));
  const minP = Math.min(...prices);
  const maxP = Math.max(...prices);
  const pad = (maxP - minP) * 0.2 || Math.max(1, minP * 0.01);
  const lo = minP - pad;
  const hi = maxP + pad;
  const W = 680;
  const H = 205;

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
  const trendLabel = isUp ? "Expected Upward Trend ▲" : "Expected Dip ▼";

  const dots = coords
    .map(
      (c) =>
        `<circle cx="${c.x.toFixed(1)}" cy="${c.y.toFixed(1)}" r="4" fill="${strokeColor}">
          <title>${c.date}: ${fmtPKR(c.predicted_close)}</title>
        </circle>`
    )
    .join("");

  return `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <strong>${title}</strong>
      <span class="${isUp ? "pos" : "neg"}">
        ${trendLabel} (${fmtPKR(startP)} → ${fmtPKR(endP)})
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

function renderCompanyPills(symbols) {
  loadedSymbols = symbols;
  $("browse-datalist").innerHTML = symbols.map((s) => `<option value="${s}"></option>`).join("");
  $("company-pills").innerHTML = symbols
    .map(
      (s) =>
        `<button type="button" class="company-pill ${s === activeSymbol ? "active" : ""}" onclick="exploreCompany('${s}', false)">${s}</button>`
    )
    .join("");
}

window.exploreCompany = async function (symbol, scrollToExplorer = true) {
  const sym = (symbol || "").trim().toUpperCase();
  if (!sym) return;
  activeSymbol = sym;
  $("browse-input").value = sym;
  renderCompanyPills(loadedSymbols);

  if (scrollToExplorer) {
    $("explorer-section").scrollIntoView({ behavior: "smooth", block: "start" });
  }

  const horizon = Number($("browse-horizon").value) || 10;
  $("company-detail-bar").innerHTML = `<div class="muted">Loading ${sym}...</div>`;
  $("company-trend-chart").innerHTML = `<div class="muted">Pulling live PSX price and predicted trend for ${sym}...</div>`;

  try {
    const res = await fetchJson(`/company/${encodeURIComponent(sym)}?horizon=${horizon}`);
    const d = res.data;
    const isUp = d.predicted_direction === "UP";
    const ret = Number(d.predicted_return_5d || 0);
    const liveNote = d.fetched_live ? " • Pulled Live" : "";

    if (!loadedSymbols.includes(d.symbol)) {
      renderCompanyPills([...loadedSymbols, d.symbol].sort());
    }

    $("company-detail-bar").innerHTML = `
      <div class="detail-box">
        <div class="detail-label">Company</div>
        <div class="detail-val">${d.symbol} <span class="muted" style="font-size:0.75rem;font-weight:500;">(${d.sector_name || "PSX"})</span></div>
      </div>
      <div class="detail-box">
        <div class="detail-label">Today's Live Price</div>
        <div class="detail-val">${fmtPKR(d.close)} <span class="muted" style="font-size:0.73rem;font-weight:500;">${d.date}${liveNote}</span></div>
      </div>
      <div class="detail-box">
        <div class="detail-label">Next-Week Outlook</div>
        <div class="detail-val"><span class="badge ${isUp ? "up" : "down"}">${isUp ? "Likely Up ▲" : "Likely Dip ▼"}</span></div>
      </div>
      <div class="detail-box">
        <div class="detail-label">Steadiness</div>
        <div class="detail-val" style="font-size:0.92rem;">${steadinessLabel(d.predicted_volatility_5d)}</div>
      </div>`;

    const weeksText = horizon === 5 ? "Next 1 Week" : horizon === 15 ? "Next 3 Weeks" : "Next 2 Weeks";
    const moveNote = ret >= 0 ? "slight upward estimate" : "slight downward estimate";
    $("company-trend-chart").innerHTML =
      renderTrendChart(`${d.symbol} — Predicted Price Trend (${weeksText})`, d.forecast || []) +
      `<div class="muted" style="font-size:0.79rem;margin-top:8px;">Note: Model shows a ${moveNote} for the next 5 days (estimates only — real stock prices fluctuate daily).</div>`;
  } catch (err) {
    $("company-detail-bar").innerHTML = "";
    $("company-trend-chart").innerHTML = `<div class="neg">${err.message}</div>`;
  }
};

async function loadInvestPlan() {
  const risk_level = $("risk-level").value;
  const budget_pkr = Math.max(1000, Number($("budget-pkr").value) || 100000);

  const investGrid = $("invest-grid");
  const avoidGrid = $("avoid-grid");
  investGrid.innerHTML = `<div class="muted">Finding highest-profit companies for your risk level...</div>`;
  avoidGrid.innerHTML = `<div class="muted">Checking companies to avoid...</div>`;

  try {
    const res = await fetchJson("/invest/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ risk_level, budget_pkr, top_n: 5 }),
    });
    const d = res.data;

    $("market-status-text").textContent =
      `Live PSX • ${d.companies_scanned} Companies • ${d.latest_date}`;

    const totalProfit = Number(d.total_estimated_5d_profit_pkr || 0);
    const profitSign = totalProfit >= 0 ? "+" : "";
    const summaryEl = $("plan-summary");
    summaryEl.style.display = "flex";
    summaryEl.innerHTML = `
      <div><strong>Companies Checked:</strong> ${d.companies_scanned} live PSX companies</div>
      <div><strong>Your Budget:</strong> ${fmtPKR(d.budget_pkr, 0)}</div>
      <div><strong>Model 1-Week Estimate:</strong>
        <span style="color:${totalProfit >= 0 ? "#5eead4" : "#fca5a5"};font-weight:700;">
          ~${profitSign}${fmtPKR(Math.round(totalProfit), 0)}
        </span>
        <span style="font-size:0.78rem;color:#cbd5e1;">(estimate only)</span>
      </div>`;

    const picks = d.invest_in || [];
    investGrid.innerHTML = picks
      .map((p, idx) => {
        const prof = Number(p.expected_profit_pkr || 0);
        const profSign = prof >= 0 ? "+" : "";
        return `
          <div class="pick-card" onclick="exploreCompany('${p.symbol}', true)">
            <div>
              <div class="pick-top">
                <div>
                  <div class="pick-symbol">#${idx + 1} ${p.symbol}</div>
                  <div class="pick-sector">${p.sector_name || "PSX Company"}</div>
                </div>
                <span class="badge up">Invest ▲</span>
              </div>

              <div class="pick-row">
                <span class="muted">Today's Price:</span>
                <strong>${fmtPKR(p.close)}</strong>
              </div>
              <div class="pick-row">
                <span class="muted">Steadiness:</span>
                <span>${steadinessLabel(p.predicted_volatility_5d)}</span>
              </div>
            </div>

            <div class="pick-alloc">
              <div>Put in: <strong>${fmtPKR(Math.round(p.allocated_pkr), 0)}</strong></div>
              <div class="muted">Buys about <strong>${Number(p.estimated_shares).toLocaleString()}</strong> shares</div>
              <div style="margin-top:4px;" class="${prof >= 0 ? "pos" : "neg"}">
                Model Est. (1 Wk): ~${profSign}${fmtPKR(Math.round(prof), 0)}
              </div>
            </div>
          </div>`;
      })
      .join("");

    const avoid = d.avoid || [];
    avoidGrid.innerHTML = avoid
      .map(
        (a) => `
        <div class="pick-card avoid" onclick="exploreCompany('${a.symbol}', true)">
          <div>
            <div class="pick-top">
              <div>
                <div class="pick-symbol">${a.symbol}</div>
                <div class="pick-sector">${a.sector_name || "PSX Company"}</div>
              </div>
              <span class="badge down">Avoid ▼</span>
            </div>
            <div class="pick-row">
              <span class="muted">Today's Price:</span>
              <strong>${fmtPKR(a.close)}</strong>
            </div>
            <div class="pick-row">
              <span class="muted">Steadiness:</span>
              <span>${steadinessLabel(a.predicted_volatility_5d)}</span>
            </div>
          </div>
          <p class="pick-reason">${a.reason}</p>
        </div>`
      )
      .join("");

    if (!activeSymbol && picks.length) {
      await exploreCompany(picks[0].symbol, false);
    }
  } catch (err) {
    investGrid.innerHTML = `<div class="neg">${err.message}</div>`;
    avoidGrid.innerHTML = "";
  }
}

async function pullLive25() {
  const btn = $("btn-refresh-live");
  btn.disabled = true;
  btn.textContent = "Pulling Live 25 from PSX...";
  try {
    const res = await fetchJson("/market/refresh?top_n=25", { method: "POST" });
    const info = res.data;
    $("market-status-text").textContent =
      `Live PSX • ${info.count} Companies • ${info.latest_date}`;
    renderCompanyPills(info.symbols || []);
    await loadInvestPlan();
  } catch (err) {
    alert(`Could not pull live PSX data: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Pull Live 25 PSX Companies";
  }
}

$("btn-get-plan").addEventListener("click", loadInvestPlan);
$("btn-refresh-live").addEventListener("click", pullLive25);
$("risk-level").addEventListener("change", loadInvestPlan);
$("btn-browse-go").addEventListener("click", () => exploreCompany($("browse-input").value, false));
$("browse-horizon").addEventListener("change", () => exploreCompany($("browse-input").value || activeSymbol, false));
$("browse-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") exploreCompany($("browse-input").value, false);
});

(async function init() {
  try {
    const symRes = await fetchJson("/symbols");
    renderCompanyPills(symRes.data.symbols || []);
  } catch (_) {
    renderCompanyPills([]);
  }
  await loadInvestPlan();
})();
