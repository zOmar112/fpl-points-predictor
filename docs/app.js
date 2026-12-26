/* Vanilla JS dashboard for GitHub Pages (zero build step, graceful empty states). */

const STATE = {
  players: [],
  sortKey: "expected_points",
  sortDir: "desc",
  deadlineIso: null,
  charts: {},
};

async function fetchJsonSafe(path) {
  try {
    const resp = await fetch(path, { cache: "no-store" });
    if (!resp.ok) return null;
    return await resp.json();
  } catch {
    return null;
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtNum(v, decimals = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(decimals);
}

function fmtUtc(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toISOString().replace("T", " ").slice(0, 16) + " UTC";
}

function setupTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");
  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      buttons.forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", active ? "true" : "false");
      });
      panels.forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
    });
  });
}

function startCountdown(deadlineIso) {
  const el = document.getElementById("meta-countdown");
  if (!deadlineIso) {
    el.textContent = "Deadline: —";
    return;
  }
  const targetMs = new Date(deadlineIso).getTime();
  if (Number.isNaN(targetMs)) {
    el.textContent = `Deadline: ${deadlineIso}`;
    return;
  }
  const tick = () => {
    const diff = targetMs - Date.now();
    if (diff <= 0) {
      el.textContent = "Deadline passed";
      return;
    }
    const d = Math.floor(diff / 86400000);
    const h = Math.floor((diff % 86400000) / 3600000);
    const m = Math.floor((diff % 3600000) / 60000);
    const s = Math.floor((diff % 60000) / 1000);
    el.textContent = `Deadline: ${d}d ${h}h ${m}m ${s}s`;
  };
  tick();
  setInterval(tick, 1000);
}

function renderMeta(meta, nextGw) {
  const gw = meta?.target_gw ?? nextGw?.target_gw;
  const season = meta?.season ?? nextGw?.season ?? "";
  document.getElementById("meta-gw").textContent = gw ? `${season} GW ${gw}` : "Target GW: —";
  document.getElementById("meta-updated").textContent = `Updated: ${fmtUtc(meta?.generated_at ?? nextGw?.generated_at)}`;
  if (meta?.dry_run || nextGw?.dry_run) {
    document.getElementById("meta-dryrun").classList.remove("hidden");
  }
  startCountdown(nextGw?.deadline);

  document.getElementById("footer-commit").textContent = `Commit: ${meta?.repo_commit || "—"}`;
  document.getElementById("footer-cutoff").textContent =
    meta?.data_cutoff !== null && meta?.data_cutoff !== undefined
      ? `Training cutoff: GW ${meta.data_cutoff}`
      : "Training cutoff: —";
}

function renderPitch(bestXi) {
  const container = document.getElementById("pitch-container");
  const metaEl = document.getElementById("xi-meta");
  if (!bestXi || !bestXi.players || !bestXi.players.length) {
    container.innerHTML = '<p class="muted" style="text-align:center;color:#fff">No valid XI available yet.</p>';
    metaEl.textContent = "";
    return;
  }
  metaEl.textContent = `Formation ${bestXi.formation} · XI ${fmtNum(bestXi.total_xpts)} xPts · w/ (C) ${fmtNum(bestXi.total_with_captain)} xPts`;

  const rows = ["GK", "DEF", "MID", "FWD"];
  container.innerHTML = rows
    .map((pos) => {
      const group = bestXi.players.filter((p) => p.position === pos);
      const cards = group
        .map((p) => {
          const badge = p.is_captain
            ? '<span class="badge-c" title="Captain">C</span>'
            : p.is_vice_captain
            ? '<span class="badge-v" title="Vice-Captain">V</span>'
            : "";
          return `
            <div class="pitch-card">
              ${badge}
              <div class="p-name">${escapeHtml(p.name)}</div>
              <div class="p-sub">${escapeHtml(p.team)} · £${fmtNum(p.price, 1)}m</div>
              <div class="p-pts">${fmtNum(p.expected_points)} xP</div>
            </div>
          `;
        })
        .join("");
      return `<div class="pitch-row">${cards}</div>`;
    })
    .join("");
}

function renderTopPicks(topPicks) {
  const top15El = document.getElementById("top15-list");
  const posGrid = document.getElementById("top-by-pos-grid");
  if (!topPicks || !topPicks.has_data) {
    top15El.innerHTML = "";
    posGrid.innerHTML = "";
    return;
  }
  renderPitch(topPicks.best_xi);

  top15El.innerHTML = (topPicks.top_15_overall || [])
    .map(
      (p) =>
        `<li><span><strong>${escapeHtml(p.name)}</strong> <span class="muted">(${escapeHtml(p.position)}, ${escapeHtml(p.team)}, £${fmtNum(p.price, 1)}m)</span></span><strong>${fmtNum(p.expected_points)}</strong></li>`
    )
    .join("");

  const order = ["GK", "DEF", "MID", "FWD"];
  posGrid.innerHTML = order
    .map((pos) => {
      const list = (topPicks.top_by_position?.[pos] || [])
        .map(
          (p) =>
            `<li><span>${escapeHtml(p.name)} <span class="muted">(${escapeHtml(p.team)})</span></span><strong>${fmtNum(p.expected_points)}</strong></li>`
        )
        .join("");
      return `<div class="pos-card"><h3>${pos}</h3><ul>${list || "<li class='muted'>No data</li>"}</ul></div>`;
    })
    .join("");
}

function renderPlayersTable() {
  const search = document.getElementById("filter-search").value.trim().toLowerCase();
  const pos = document.getElementById("filter-pos").value;
  const team = document.getElementById("filter-team").value;
  const maxPrice = parseFloat(document.getElementById("filter-price").value) || 99.9;

  let rows = STATE.players.filter((p) => {
    if (pos !== "ALL" && p.position !== pos) return false;
    if (team !== "ALL" && p.team !== team) return false;
    if (Number(p.price) > maxPrice) return false;
    if (search) {
      const hay = `${p.name} ${p.player_name} ${p.team}`.toLowerCase();
      if (!hay.includes(search)) return false;
    }
    return true;
  });

  const dir = STATE.sortDir === "asc" ? 1 : -1;
  const key = STATE.sortKey;
  rows.sort((a, b) => {
    const va = a[key];
    const vb = b[key];
    if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
    return String(va ?? "").localeCompare(String(vb ?? "")) * dir;
  });

  document.getElementById("table-count").textContent = `${rows.length} of ${STATE.players.length} players`;
  const tbody = document.getElementById("players-tbody");
  tbody.innerHTML = rows
    .map((p) => {
      const hasFlag =
        (p.status && p.status !== "a") ||
        (p.chance_of_playing !== null && p.chance_of_playing !== undefined && Number(p.chance_of_playing) < 100) ||
        Boolean(p.news);
      const tipParts = [];
      if (p.chance_of_playing !== null && p.chance_of_playing !== undefined) {
        tipParts.push(`Chance: ${p.chance_of_playing}%`);
      }
      if (p.news) tipParts.push(p.news);
      const availHtml = hasFlag
        ? `<span class="avail-warn" title="${escapeHtml(tipParts.join(" — ") || `Status: ${p.status}`)}">⚠ ${
            p.chance_of_playing !== null && p.chance_of_playing !== undefined ? `${p.chance_of_playing}%` : escapeHtml(p.status)
          }</span>`
        : '<span class="muted">OK</span>';

      return `
        <tr>
          <td><strong>${escapeHtml(p.name)}</strong></td>
          <td>${escapeHtml(p.team)}</td>
          <td>${escapeHtml(p.position)}</td>
          <td>${escapeHtml(p.fixtures || "—")}</td>
          <td class="num">£${fmtNum(p.price, 1)}m</td>
          <td class="num"><strong>${fmtNum(p.expected_points)}</strong></td>
          <td class="num">${fmtNum(p.expected_minutes, 1)}</td>
          <td class="num">${fmtNum(p.last5_baseline)}</td>
          <td>${availHtml}</td>
        </tr>
      `;
    })
    .join("");
}

function setupNextGwControls(nextGw) {
  if (!nextGw || !nextGw.has_data || !nextGw.players?.length) {
    document.getElementById("next-gw-empty").classList.remove("hidden");
    document.getElementById("next-gw-content").classList.add("hidden");
    return;
  }
  STATE.players = nextGw.players;

  const teamSelect = document.getElementById("filter-team");
  const teams = [...new Set(STATE.players.map((p) => p.team))].sort();
  teams.forEach((t) => {
    const opt = document.createElement("option");
    opt.value = t;
    opt.textContent = t;
    teamSelect.appendChild(opt);
  });

  ["filter-search", "filter-pos", "filter-team", "filter-price"].forEach((id) => {
    document.getElementById(id).addEventListener("input", renderPlayersTable);
    document.getElementById(id).addEventListener("change", renderPlayersTable);
  });

  document.querySelectorAll("#players-table th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (STATE.sortKey === k) {
        STATE.sortDir = STATE.sortDir === "desc" ? "asc" : "desc";
      } else {
        STATE.sortKey = k;
        STATE.sortDir = ["name", "team", "position", "fixtures"].includes(k) ? "asc" : "desc";
      }
      document.querySelectorAll("#players-table th[data-sort]").forEach((h) => {
        h.classList.remove("sort-asc", "sort-desc");
      });
      th.classList.add(STATE.sortDir === "asc" ? "sort-asc" : "sort-desc");
      renderPlayersTable();
    });
  });

  renderPlayersTable();
}

function renderAccuracy(accuracy) {
  const live = accuracy?.live;
  if (!live || !live.has_data || !live.per_gw?.length) {
    document.getElementById("accuracy-empty").classList.remove("hidden");
    document.getElementById("accuracy-empty-msg").textContent = live?.status_message || "not enough gameweeks yet";
    return;
  }

  document.getElementById("accuracy-content").classList.remove("hidden");
  document.getElementById("accuracy-ci-pill").textContent = live.bootstrap_ci
    ? `95% CI: [${fmtNum(live.bootstrap_ci.ci_95_low, 4)}, ${fmtNum(live.bootstrap_ci.ci_95_high, 4)}]`
    : "not enough gameweeks yet";
  document.getElementById("accuracy-ci-note").textContent = live.status_message || "not enough gameweeks yet";

  const c = live.cumulative;
  document.getElementById("accuracy-summary-tbody").innerHTML = `
    <tr><td>RMSE (${c.n_active_rows} active rows, ${c.n_gws} GWs)</td><td class="num"><strong>${fmtNum(c.model_rmse, 4)}</strong></td><td class="num">${fmtNum(c.baseline_rmse, 4)}</td></tr>
    <tr><td>MAE</td><td class="num"><strong>${fmtNum(c.model_mae, 4)}</strong></td><td class="num">${fmtNum(c.baseline_mae, 4)}</td></tr>
    <tr><td>Mean per-GW Spearman</td><td class="num">${fmtNum(c.model_mean_gw_spearman, 4)}</td><td class="num">${fmtNum(c.baseline_mean_gw_spearman, 4)}</td></tr>
    <tr><td>Precision@10 (scored 5+ pts)</td><td class="num">${fmtNum(c.model_precision_at_10 * 100, 1)}%</td><td class="num">${fmtNum(c.baseline_precision_at_10 * 100, 1)}%</td></tr>
    <tr><td>Top-15 Mean Actual Points</td><td class="num">${fmtNum(c.model_top15_mean_actual, 2)}</td><td class="num">${fmtNum(c.baseline_top15_mean_actual, 2)}</td></tr>
  `;

  document.getElementById("accuracy-pergw-tbody").innerHTML = live.per_gw
    .map(
      (r) => `
      <tr>
        <td class="num">${r.gw}</td>
        <td class="num">${r.n_active}</td>
        <td class="num">${fmtNum(r.model_rmse, 4)}</td>
        <td class="num">${fmtNum(r.baseline_rmse, 4)}</td>
        <td class="num">${fmtNum(r.model_spearman, 4)}</td>
        <td class="num">${fmtNum(r.baseline_spearman, 4)}</td>
        <td class="num">${fmtNum(r.model_precision_at_10 * 100, 1)}%</td>
        <td class="num">${fmtNum(r.baseline_precision_at_10 * 100, 1)}%</td>
        <td class="num">${fmtNum(r.model_top15_mean_actual, 2)}</td>
        <td class="num">${fmtNum(r.baseline_top15_mean_actual, 2)}</td>
      </tr>`
    )
    .join("");

  if (typeof Chart !== "undefined") {
    const ctx = document.getElementById("accuracy-rmse-chart").getContext("2d");
    STATE.charts.accuracy = new Chart(ctx, {
      type: "line",
      data: {
        labels: live.per_gw.map((r) => `GW ${r.gw}`),
        datasets: [
          { label: "Model RMSE", data: live.per_gw.map((r) => r.model_rmse), borderColor: "#0f766e", tension: 0.2 },
          { label: "Last-5 Baseline RMSE", data: live.per_gw.map((r) => r.baseline_rmse), borderColor: "#f97316", borderDash: [5, 5], tension: 0.2 },
        ],
      },
      options: { responsive: true, maintainAspectRatio: false },
    });
  }
}

function renderPlayAlong(pa) {
  if (!pa || !pa.has_data) {
    document.getElementById("playalong-empty").classList.remove("hidden");
    return;
  }
  document.getElementById("playalong-content").classList.remove("hidden");

  if (pa.per_gw && pa.per_gw.length) {
    document.getElementById("playalong-chart-card").classList.remove("hidden");
    document.getElementById("playalong-table-card").classList.remove("hidden");
    document.getElementById("playalong-ci").textContent = pa.ci_vs_last5
      ? `Model - Last5 CI: [${fmtNum(pa.ci_vs_last5.ci_95_low_per_gw, 2)}, ${fmtNum(pa.ci_vs_last5.ci_95_high_per_gw, 2)}] pts/GW`
      : "CI shown once >= 8 GWs settled";

    document.getElementById("playalong-tbody").innerHTML = pa.per_gw
      .map(
        (r) => `
        <tr>
          <td class="num">${r.gw}</td>
          <td class="num"><strong>${fmtNum(r.model_pts, 0)}</strong></td>
          <td class="num">${fmtNum(r.model_cum, 0)}</td>
          <td class="num">${r.model_hits ? `-${r.model_hits}` : "0"}</td>
          <td class="num">${fmtNum(r.model_cap, 0)}</td>
          <td class="num">${fmtNum(r.fpl_avg, 0)}</td>
          <td class="num">${fmtNum(r.last5_pts, 0)}</td>
          <td class="num">${fmtNum(r.last5_cum, 0)}</td>
          <td class="num">${fmtNum(r.notr_pts, 0)}</td>
          <td class="num">${fmtNum(r.notr_cum, 0)}</td>
        </tr>`
      )
      .join("");

    if (typeof Chart !== "undefined") {
      const ctx = document.getElementById("playalong-cum-chart").getContext("2d");
      STATE.charts.playalong = new Chart(ctx, {
        type: "line",
        data: {
          labels: pa.per_gw.map((r) => `GW ${r.gw}`),
          datasets: [
            { label: "Model Paper Team", data: pa.per_gw.map((r) => r.model_cum), borderColor: "#0f766e", tension: 0.2 },
            { label: "Last5 Shadow", data: pa.per_gw.map((r) => r.last5_cum), borderColor: "#f97316", borderDash: [5, 5], tension: 0.2 },
            { label: "NoTransfers Shadow", data: pa.per_gw.map((r) => r.notr_cum), borderColor: "#22c55e", borderDash: [2, 3], tension: 0.2 },
            { label: "FPL Average", data: pa.per_gw.map((r) => r.fpl_avg_cum), borderColor: "#64748b", tension: 0.2 },
          ],
        },
        options: { responsive: true, maintainAspectRatio: false },
      });
    }
  }

  const dec = pa.latest_decision;
  if (dec) {
    document.getElementById("playalong-decision-card").classList.remove("hidden");
    document.getElementById("playalong-dec-title").textContent = `Latest Logged Decision — GW ${dec.gameweek}`;
    document.getElementById("playalong-dec-meta").textContent = `Logged ${fmtUtc(dec.timestamp_utc)} · Hit -${dec.hit_cost} · Projected XI+(C): ${fmtNum(dec.expected_xi_points)} xPts`;
    document.getElementById("playalong-dec-reason").textContent = dec.reason;

    const trBox = document.getElementById("playalong-transfers");
    if (dec.transfers_out?.length) {
      const outLi = dec.transfers_out.map((t) => `<li>${escapeHtml(t.name)} (${escapeHtml(t.team)}, sell £${fmtNum(t.selling_price, 1)}m)</li>`).join("");
      const inLi = dec.transfers_in.map((t) => `<li>${escapeHtml(t.name)} (${escapeHtml(t.team)}, buy £${fmtNum(t.buying_price, 1)}m)</li>`).join("");
      trBox.innerHTML = `<div class="transfer-box"><strong>OUT</strong><ul>${outLi}</ul></div><div class="transfer-box"><strong>IN</strong><ul>${inLi}</ul></div>`;
    } else {
      trBox.innerHTML = `<div class="transfer-box"><strong>Transfers:</strong> None</div>`;
    }

    document.getElementById("playalong-xi-tbody").innerHTML = (dec.xi || [])
      .map(
        (p) => `
        <tr>
          <td>${p.is_captain ? "<strong>(C)</strong>" : p.is_vice_captain ? "(V)" : "XI"}</td>
          <td>${escapeHtml(p.position)}</td>
          <td><strong>${escapeHtml(p.name)}</strong></td>
          <td>${escapeHtml(p.team)}</td>
          <td class="num">£${fmtNum(p.price, 1)}m</td>
          <td class="num">${fmtNum(p.expected_points)}</td>
        </tr>`
      )
      .join("");
  }
}

function renderAboutBacktest(accuracy) {
  const bh = accuracy?.backtest_headline;
  const el = document.getElementById("about-backtest-tables");
  if (!bh) {
    el.innerHTML = '<p class="muted">No backtest summary loaded.</p>';
    return;
  }
  const ar = bh.active_rows;
  const sim = bh.simulation_4_seasons;
  const seasonRows = (sim.per_season || [])
    .map(
      (s) => `
      <tr>
        <td>${escapeHtml(s.season)}</td>
        <td class="num">${s.gws}</td>
        <td class="num"><strong>${fmtNum(s.model_pts, 1)}</strong> (${s.model_hits} hits)</td>
        <td class="num">${fmtNum(s.last5_pts, 1)} (${s.last5_hits} hits)</td>
        <td class="num">${fmtNum(s.notransfers_pts, 1)}</td>
      </tr>`
    )
    .join("");

  el.innerHTML = `
    <div class="table-wrap" style="margin-bottom:14px">
      <table class="data-table">
        <thead><tr><th>Offline Evaluation Metric (Active Rows, n=${ar.n.toLocaleString()})</th><th class="num">Value</th><th class="num">95% Bootstrap CI</th></tr></thead>
        <tbody>
          <tr><td>FullPipeline RMSE vs Last5Baseline (${ar.full_pipeline_rmse} vs ${ar.last5_rmse})</td><td class="num"><strong>${ar.rmse_diff_full_minus_last5}</strong></td><td class="num">[${ar.rmse_diff_ci_95[0]}, ${ar.rmse_diff_ci_95[1]}]</td></tr>
          <tr><td>FullPipeline RMSE vs NoMinutesModel (${ar.full_pipeline_rmse} vs ${ar.no_minutes_rmse})</td><td class="num"><strong>${ar.rmse_diff_full_minus_no_minutes}</strong></td><td class="num">[${ar.rmse_diff_no_minutes_ci_95[0]}, ${ar.rmse_diff_no_minutes_ci_95[1]}]</td></tr>
          <tr><td>4-Season Simulation: ModelAgent - Last5Agent (${bh.total_gameweeks} GWs, won ${sim.seasons_won_model_vs_last5})</td><td class="num">+${sim.pooled_mean_diff_per_gw} pts/GW</td><td class="num">[${sim.pooled_ci_95_per_gw[0]}, +${sim.pooled_ci_95_per_gw[1]}] (includes 0)</td></tr>
          <tr><td>4-Season Captain Points (2x): ModelAgent - Last5Agent</td><td class="num">${sim.captain_2x_diff_per_gw} pts/GW</td><td class="num">[${sim.captain_2x_ci_95_per_gw[0]}, ${sim.captain_2x_ci_95_per_gw[1]}]</td></tr>
        </tbody>
      </table>
    </div>
    <div class="table-wrap">
      <table class="data-table">
        <thead><tr><th>Season</th><th class="num">GWs</th><th class="num">ModelAgent</th><th class="num">Last5Agent</th><th class="num">NoTransfersAgent</th></tr></thead>
        <tbody>${seasonRows}</tbody>
      </table>
    </div>
  `;
}

async function initDashboard() {
  setupTabs();
  const [meta, nextGw, topPicks, accuracy, playalong] = await Promise.all([
    fetchJsonSafe("data/meta.json"),
    fetchJsonSafe("data/next_gw.json"),
    fetchJsonSafe("data/top_picks.json"),
    fetchJsonSafe("data/accuracy.json"),
    fetchJsonSafe("data/playalong.json"),
  ]);

  renderMeta(meta, nextGw);
  renderTopPicks(topPicks);
  setupNextGwControls(nextGw);
  renderAccuracy(accuracy);
  renderPlayAlong(playalong);
  renderAboutBacktest(accuracy);
}

document.addEventListener("DOMContentLoaded", initDashboard);
