/* AlphaFlow Minimal Investor Dashboard — Live PSX + Risk + Budget -> Where to Invest & Avoid */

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

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || "Unable to load data right now.");
  return data;
}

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
      <div><strong>Estimated 1-Week Profit:</strong>
        <span style="color:${totalProfit >= 0 ? "#5eead4" : "#fca5a5"};font-weight:700;">
          ${profitSign}${fmtPKR(Math.round(totalProfit), 0)}
        </span>
      </div>`;

    // Render Where to Invest
    const picks = d.invest_in || [];
    investGrid.innerHTML = picks
      .map((p, idx) => {
        const prof = Number(p.expected_profit_pkr || 0);
        const profSign = prof >= 0 ? "+" : "";
        return `
          <div class="pick-card">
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
                Est. 1-Week Profit: ${profSign}${fmtPKR(Math.round(prof), 0)}
              </div>
            </div>
          </div>`;
      })
      .join("");

    // Render Where NOT to Invest
    const avoid = d.avoid || [];
    avoidGrid.innerHTML = avoid
      .map(
        (a) => `
        <div class="pick-card avoid">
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

(async function init() {
  await loadInvestPlan();
})();
