/* Vanilla JS dashboard for GitHub Pages (zero build step, graceful empty states). */

const STATE = {
  players: [],
  sortKey: "expected_points",
  sortDir: "desc",
  deadlineIso: null,
  charts: {},
  gwResults: null,
  selectedResultGw: null,
  selectedResultAgent: "model",
  resultSortKey: "effective_points",
  resultSortDir: "desc",
  selectedAccuracyGw: null,
};

// Original generic home-kit palette per Premier League 3-letter team code
// (no club crests, logos, sponsor text, brand marks, or numbers).
// Patterns supported: "solid", "vertical stripes", "hoops", "halves", "sash".
const TEAM_KIT_COLORS = {
  // Current 2026-27 Premier League teams (20)
  ARS: { name: "Arsenal", primary: "#dc2626", secondary: "#f8fafc", pattern: "solid", sleeve: "#f8fafc", collar: "#dc2626" },
  AVL: { name: "Aston Villa", primary: "#670e36", secondary: "#95bfe5", pattern: "solid", sleeve: "#95bfe5", collar: "#95bfe5" },
  BHA: { name: "Brighton", primary: "#0057b8", secondary: "#f8fafc", pattern: "vertical stripes", sleeve: "#0057b8", collar: "#f8fafc" },
  BOU: { name: "Bournemouth", primary: "#c8102e", secondary: "#111827", pattern: "vertical stripes", sleeve: "#111827", collar: "#c8102e" },
  BRE: { name: "Brentford", primary: "#d20000", secondary: "#f8fafc", pattern: "vertical stripes", sleeve: "#d20000", collar: "#111827" },
  CHE: { name: "Chelsea", primary: "#034694", secondary: "#f8fafc", pattern: "solid", sleeve: "#034694", collar: "#f8fafc" },
  COV: { name: "Coventry City", primary: "#62b5e5", secondary: "#1c2c5b", pattern: "solid", sleeve: "#62b5e5", collar: "#1c2c5b" },
  CRY: { name: "Crystal Palace", primary: "#1b458f", secondary: "#c4122e", pattern: "vertical stripes", sleeve: "#1b458f", collar: "#c4122e" },
  EVE: { name: "Everton", primary: "#003399", secondary: "#f8fafc", pattern: "solid", sleeve: "#003399", collar: "#f8fafc" },
  FUL: { name: "Fulham", primary: "#f8fafc", secondary: "#111827", pattern: "solid", sleeve: "#f8fafc", collar: "#111827" },
  HUL: { name: "Hull City", primary: "#f59e0b", secondary: "#111827", pattern: "vertical stripes", sleeve: "#f59e0b", collar: "#111827" },
  IPS: { name: "Ipswich Town", primary: "#0047ab", secondary: "#f8fafc", pattern: "solid", sleeve: "#0047ab", collar: "#f8fafc" },
  LEE: { name: "Leeds", primary: "#f8fafc", secondary: "#1d4ed8", pattern: "solid", sleeve: "#f8fafc", collar: "#facc15" },
  LIV: { name: "Liverpool", primary: "#c8102e", secondary: "#f8fafc", pattern: "solid", sleeve: "#c8102e", collar: "#f8fafc" },
  MCI: { name: "Man City", primary: "#6cabdd", secondary: "#f8fafc", pattern: "solid", sleeve: "#6cabdd", collar: "#f8fafc" },
  MUN: { name: "Man Utd", primary: "#da291c", secondary: "#111827", pattern: "solid", sleeve: "#da291c", collar: "#111827" },
  NEW: { name: "Newcastle", primary: "#111827", secondary: "#f8fafc", pattern: "vertical stripes", sleeve: "#111827", collar: "#f8fafc" },
  NFO: { name: "Nott'm Forest", primary: "#dd0000", secondary: "#f8fafc", pattern: "solid", sleeve: "#dd0000", collar: "#f8fafc" },
  SUN: { name: "Sunderland", primary: "#dc2626", secondary: "#f8fafc", pattern: "vertical stripes", sleeve: "#dc2626", collar: "#111827" },
  TOT: { name: "Spurs", primary: "#f8fafc", secondary: "#132257", pattern: "solid", sleeve: "#f8fafc", collar: "#132257" },
  // Additional recent Premier League clubs (multi-season compatibility)
  BUR: { name: "Burnley", primary: "#6c1d45", secondary: "#99d6ea", pattern: "solid", sleeve: "#99d6ea", collar: "#99d6ea" },
  LEI: { name: "Leicester City", primary: "#003090", secondary: "#fdbe11", pattern: "solid", sleeve: "#003090", collar: "#fdbe11" },
  LUT: { name: "Luton Town", primary: "#f7630c", secondary: "#111827", pattern: "solid", sleeve: "#f7630c", collar: "#111827" },
  SHU: { name: "Sheffield Utd", primary: "#ee2737", secondary: "#f8fafc", pattern: "vertical stripes", sleeve: "#ee2737", collar: "#111827" },
  SOU: { name: "Southampton", primary: "#d71920", secondary: "#f8fafc", pattern: "vertical stripes", sleeve: "#d71920", collar: "#111827" },
  WHU: { name: "West Ham", primary: "#7a263a", secondary: "#1bb1e7", pattern: "solid", sleeve: "#1bb1e7", collar: "#1bb1e7" },
  WOL: { name: "Wolves", primary: "#fdb913", secondary: "#111827", pattern: "solid", sleeve: "#fdb913", collar: "#111827" },
};

const TEAM_NAME_TO_SHORT_FALLBACK = {
  arsenal: "ARS",
  "aston villa": "AVL",
  bournemouth: "BOU",
  brentford: "BRE",
  brighton: "BHA",
  burnley: "BUR",
  chelsea: "CHE",
  "coventry city": "COV",
  "crystal palace": "CRY",
  everton: "EVE",
  fulham: "FUL",
  "hull city": "HUL",
  "ipswich town": "IPS",
  leeds: "LEE",
  "leicester city": "LEI",
  liverpool: "LIV",
  "luton town": "LUT",
  "man city": "MCI",
  "man utd": "MUN",
  newcastle: "NEW",
  "nott'm forest": "NFO",
  "sheffield utd": "SHU",
  southampton: "SOU",
  spurs: "TOT",
  sunderland: "SUN",
  "west ham": "WHU",
  wolves: "WOL",
};

// Distinct non-team goalkeeper kit (vivid orange with dark charcoal collar)
const GK_KIT_COLORS = {
  primary: "#f97316",
  secondary: "#111827",
  pattern: "solid",
  sleeve: "#ea580c",
  collar: "#111827",
};
const DEFAULT_KIT_COLORS = {
  primary: "#64748b",
  secondary: "#cbd5e1",
  pattern: "solid",
  sleeve: "#64748b",
  collar: "#334155",
};

let _shirtClipSeq = 0;

const POSITION_FULL_NAME = {
  GK: "goalkeeper",
  DEF: "defender",
  MID: "midfielder",
  FWD: "forward",
};

const SURNAME_PARTICLES = new Set(["van", "de", "da", "del", "di", "du", "el", "al", "la", "le", "st", "st.", "dos", "das"]);

function getKitColors(player) {
  if (player.position === "GK") return GK_KIT_COLORS;
  const rawShort = player.team_short ? String(player.team_short).trim().toUpperCase() : "";
  if (rawShort) {
    if (Object.prototype.hasOwnProperty.call(TEAM_KIT_COLORS, rawShort)) {
      return TEAM_KIT_COLORS[rawShort];
    }
    console.warn(`[FPL Pitch] Unknown team_short code "${rawShort}" (team: "${player.team || ""}"); using neutral fallback.`);
    return DEFAULT_KIT_COLORS;
  }
  const fallbackCode = TEAM_NAME_TO_SHORT_FALLBACK[String(player.team || "").trim().toLowerCase()] || "";
  if (fallbackCode && Object.prototype.hasOwnProperty.call(TEAM_KIT_COLORS, fallbackCode)) {
    return TEAM_KIT_COLORS[fallbackCode];
  }
  if (player.team) {
    console.warn(`[FPL Pitch] Missing team_short and unknown team "${player.team}"; using neutral fallback.`);
  }
  return DEFAULT_KIT_COLORS;
}

function formatShortPlayerName(name) {
  const clean = String(name || "").trim();
  if (clean.length <= 12) return clean;
  const parts = clean.split(/\s+/);
  if (parts.length <= 1) return clean;
  const last = parts[parts.length - 1];
  const prev = parts[parts.length - 2];
  if (SURNAME_PARTICLES.has(prev.toLowerCase()) && `${prev} ${last}`.length <= 14) {
    return `${prev} ${last}`;
  }
  return last;
}

function formatPlayerFixture(player) {
  if (Array.isArray(player.fixture_list) && player.fixture_list.length > 0) {
    return player.fixture_list
      .filter((f) => f && f.opponent_short)
      .map((f) => `${f.opponent_short} (${f.is_home ? "H" : "A"})`)
      .join(" / ");
  }
  if (player.opponent_short) {
    return `${player.opponent_short} (${player.is_home ? "H" : "A"})`;
  }
  return "";
}

function buildPlayerAriaLabel(player) {
  const posWord = POSITION_FULL_NAME[player.position] || String(player.position || "player").toLowerCase();
  const parts = [
    player.name || "Unknown",
    player.team || player.team_short || "Unknown team",
    posWord,
    `xP ${fmtNum(player.expected_points, 1)}`,
  ];
  const fix = formatPlayerFixture(player);
  if (fix) parts.push(`vs ${fix}`);
  if (player.is_captain) parts.push("captain");
  else if (player.is_vice_captain) parts.push("vice-captain");
  return parts.join(", ");
}

function renderShirtSvg(colors) {
  const clipId = `shirt-clip-${++_shirtClipSeq}`;
  const torsoPath = "M20 7 L25 5 Q32 11 39 5 L44 7 L45 53 Q32 56 19 53 Z";
  const primary = colors.primary || DEFAULT_KIT_COLORS.primary;
  const secondary = colors.secondary || DEFAULT_KIT_COLORS.secondary;
  const sleeve = colors.sleeve || primary;
  const collar = colors.collar || secondary;
  const pattern = colors.pattern || "solid";

  let patternSvg = "";
  if (pattern === "vertical stripes") {
    patternSvg = `
      <rect x="21.5" y="4" width="4.4" height="53" fill="${secondary}" />
      <rect x="29.8" y="4" width="4.4" height="53" fill="${secondary}" />
      <rect x="38.1" y="4" width="4.4" height="53" fill="${secondary}" />
    `;
  } else if (pattern === "hoops") {
    patternSvg = `
      <rect x="18" y="14" width="28" height="7" fill="${secondary}" />
      <rect x="18" y="28" width="28" height="7" fill="${secondary}" />
      <rect x="18" y="42" width="28" height="7" fill="${secondary}" />
    `;
  } else if (pattern === "halves") {
    patternSvg = `<rect x="32" y="4" width="16" height="53" fill="${secondary}" />`;
  } else if (pattern === "sash") {
    patternSvg = `<polygon points="18,12 26,4 46,45 38,56" fill="${secondary}" />`;
  }

  return `
    <svg class="shirt-svg" viewBox="0 0 64 58" aria-hidden="true" focusable="false">
      <defs>
        <clipPath id="${clipId}">
          <path d="${torsoPath}" />
        </clipPath>
      </defs>
      <!-- Left and right sleeves -->
      <path d="M20 7 L6 17 L13 28 L21 23 Z" fill="${sleeve}" stroke="#0f172a" stroke-opacity="0.38" stroke-width="1.4" stroke-linejoin="round" />
      <path d="M44 7 L58 17 L51 28 L43 23 Z" fill="${sleeve}" stroke="#0f172a" stroke-opacity="0.38" stroke-width="1.4" stroke-linejoin="round" />
      <!-- Torso base + clipped kit pattern -->
      <g clip-path="url(#${clipId})">
        <rect x="18" y="4" width="28" height="53" fill="${primary}" />
        ${patternSvg}
        <path d="M32 10 L32 55" stroke="#000000" stroke-opacity="0.06" stroke-width="1.2" />
      </g>
      <!-- Crisp outer torso outline -->
      <path d="${torsoPath}" fill="none" stroke="#0f172a" stroke-opacity="0.38" stroke-width="1.4" stroke-linejoin="round" />
      <!-- Contrasting collar & sleeve cuffs -->
      <path d="M25 5 Q32 12 39 5" fill="none" stroke="${collar}" stroke-width="2.8" stroke-linecap="round" />
      <path d="M7.5 19.5 L12 26.5" stroke="${collar}" stroke-width="2" stroke-linecap="round" opacity="0.88" />
      <path d="M56.5 19.5 L52 26.5" stroke="${collar}" stroke-width="2" stroke-linecap="round" opacity="0.88" />
    </svg>
  `;
}

function renderPitchLinesSvg() {
  return `
    <svg class="pitch-lines-svg" viewBox="0 0 600 760" preserveAspectRatio="none" aria-hidden="true" focusable="false">
      <g fill="none" stroke="var(--pitch-line)" stroke-width="2" vector-effect="non-scaling-stroke">
        <!-- Outer boundary -->
        <rect x="16" y="16" width="568" height="728" rx="4" />
        <!-- Halfway line & center circle -->
        <line x1="16" y1="380" x2="584" y2="380" />
        <ellipse cx="300" cy="380" rx="68" ry="68" />
        <circle cx="300" cy="380" r="3" fill="var(--pitch-line)" />
        <!-- Top penalty area, 6-yard box, spot, and arc -->
        <rect x="150" y="16" width="300" height="114" />
        <rect x="224" y="16" width="152" height="44" />
        <circle cx="300" cy="94" r="2.5" fill="var(--pitch-line)" />
        <path d="M 244 130 A 68 54 0 0 0 356 130" />
        <!-- Bottom penalty area, 6-yard box, spot, and arc -->
        <rect x="150" y="630" width="300" height="114" />
        <rect x="224" y="700" width="152" height="44" />
        <circle cx="300" cy="666" r="2.5" fill="var(--pitch-line)" />
        <path d="M 244 630 A 68 54 0 0 1 356 630" />
        <!-- Corner arcs -->
        <path d="M 16 32 A 16 16 0 0 0 32 16" />
        <path d="M 568 16 A 16 16 0 0 0 584 32" />
        <path d="M 16 728 A 16 16 0 0 1 32 744" />
        <path d="M 568 744 A 16 16 0 0 1 584 728" />
      </g>
    </svg>
  `;
}

function renderPlayerTile(player, slotLabel = "", options = {}) {
  const mode = options.mode || "predict";
  const isBenchTile = Boolean(options.isBench);
  const colors = getKitColors(player);
  const displayName = formatShortPlayerName(player.name);
  const fixtureText = formatPlayerFixture(player);

  const isCap = Boolean(player.is_captain);
  const isVice = Boolean(player.is_vice_captain || player.is_vice);
  const isEffCap = Boolean(player.is_effective_captain);

  const capBadge = isCap
    ? '<span class="badge-cap" title="Captain" aria-hidden="true">C</span>'
    : isVice
    ? '<span class="badge-vc" title="Vice-Captain" aria-hidden="true">V</span>'
    : "";

  let leftBadge = "";
  if (mode === "results") {
    if (player.auto_sub_in) {
      leftBadge = '<span class="sub-badge sub-in" title="Auto-subbed in" aria-label="Auto-subbed in">▲</span>';
    } else if (player.auto_sub_out) {
      leftBadge = '<span class="sub-badge sub-out" title="Auto-subbed out (0 min)" aria-label="Auto-subbed out">▼</span>';
    }
  } else {
    const chanceVal =
      player.chance_of_playing !== null && player.chance_of_playing !== undefined && player.chance_of_playing !== ""
        ? Number(player.chance_of_playing)
        : null;
    const hasChanceWarning = chanceVal !== null && !Number.isNaN(chanceVal) && chanceVal < 100;
    if (hasChanceWarning) {
      const severeCls = chanceVal <= 25 ? " severe" : "";
      const tip = player.news ? `${player.news} (${chanceVal}%)` : `Chance of playing: ${chanceVal}%`;
      leftBadge = `<span class="avail-dot${severeCls}" title="${escapeHtml(tip)}" aria-label="${escapeHtml(tip)}"></span>`;
    }
  }

  const slotHtml = slotLabel ? `<div class="bench-slot-label">${escapeHtml(slotLabel)}</div>` : "";
  const fixtureHtml = fixtureText ? `<div class="player-fixture">${escapeHtml(fixtureText)}</div>` : "";

  let scoreHtml = "";
  let ariaLabel = buildPlayerAriaLabel(player);
  if (mode === "results") {
    const mins = player.minutes !== undefined && player.minutes !== null ? Number(player.minutes) : null;
    const rawPts = player.raw_points !== undefined && player.raw_points !== null ? Number(player.raw_points) : null;
    const effPts = player.effective_points !== undefined && player.effective_points !== null ? Number(player.effective_points) : null;
    const showDoubled = isEffCap && !isBenchTile && effPts !== null;
    const displayPts = showDoubled ? effPts : rawPts;

    let badgeCls = "pts-mid";
    let badgeInner = "—";
    if (mins === 0) {
      badgeCls = "pts-dnp";
      badgeInner = "DNP";
    } else if (displayPts !== null) {
      if (displayPts >= 6) badgeCls = "pts-high";
      else if (displayPts <= 1) badgeCls = "pts-low";
      else badgeCls = "pts-mid";
      const ptsStr = Number.isInteger(displayPts) ? String(displayPts) : fmtNum(displayPts, 1);
      badgeInner = showDoubled ? `${ptsStr}<span class="cap-mult">x2</span>` : ptsStr;
    }
    if (isBenchTile && !player.auto_sub_in) {
      badgeCls += " pts-bench-muted";
    }

    const xpSubHtml =
      player.expected_points !== undefined && player.expected_points !== null
        ? `<div class="player-xp-sub">xP ${fmtNum(player.expected_points, 1)}</div>`
        : "";
    scoreHtml = `<div class="player-pts-badge ${badgeCls}">${badgeInner}</div>${xpSubHtml}`;

    const posWord = POSITION_FULL_NAME[player.position] || String(player.position || "player").toLowerCase();
    const ariaParts = [
      player.name || "Unknown",
      player.team || player.team_short || "Unknown team",
      posWord,
      mins === 0 ? "did not play" : displayPts !== null ? `${displayPts} points` : "points unavailable",
    ];
    if (player.expected_points !== undefined && player.expected_points !== null) {
      ariaParts.push(`xP ${fmtNum(player.expected_points, 1)}`);
    }
    if (isCap) ariaParts.push("captain");
    else if (isVice) ariaParts.push("vice-captain");
    if (player.auto_sub_in) ariaParts.push("auto-subbed in");
    if (player.auto_sub_out) ariaParts.push("auto-subbed out");
    ariaLabel = ariaParts.join(", ");
  } else {
    scoreHtml = `<div class="player-xp-pill">${fmtNum(player.expected_points, 1)} xP</div>`;
  }

  return `
    <div class="player-tile" role="group" aria-label="${escapeHtml(ariaLabel)}">
      ${slotHtml}
      <div class="shirt-wrap">
        ${renderShirtSvg(colors)}
        ${leftBadge}
        ${capBadge}
      </div>
      <div class="player-name-box" title="${escapeHtml(player.name)}">${escapeHtml(displayName)}</div>
      ${fixtureHtml}
      ${scoreHtml}
    </div>
  `;
}

function renderLineupPitch(container, { players, bench = null, emptyMessage = "No valid XI available yet.", mode = "predict" }) {
  if (!container) return;
  const hasBench = Array.isArray(bench) && bench.length > 0;
  container.classList.toggle("has-bench", hasBench);

  if (!Array.isArray(players) || !players.length) {
    container.innerHTML = `<div class="pitch-board">${renderPitchLinesSvg()}<p class="pitch-empty">${escapeHtml(emptyMessage)}</p></div>`;
    return;
  }

  const rowOrder = ["GK", "DEF", "MID", "FWD"];
  const rowsHtml = rowOrder
    .map((pos) => {
      const group = players.filter((p) => p.position === pos);
      if (!group.length) return "";
      const tiles = group.map((p) => renderPlayerTile(p, "", { mode, isBench: false })).join("");
      return `<div class="pitch-row" data-row="${pos}">${tiles}</div>`;
    })
    .join("");

  let benchHtml = "";
  if (hasBench) {
    const benchTiles = bench
      .map((p, idx) =>
        renderPlayerTile(p, idx === 0 && p.position === "GK" ? "GK" : `Sub ${idx}`, {
          mode,
          isBench: true,
        })
      )
      .join("");
    benchHtml = `
      <div class="bench-strip" aria-label="Bench">
        <div class="bench-head">
          <span class="bench-title">Bench</span>
          <span class="bench-hint">Auto-sub order</span>
        </div>
        <div class="bench-row">${benchTiles}</div>
      </div>
    `;
  }

  container.innerHTML = `
    <div class="pitch-board" role="region" aria-label="Starting XI pitch lineup">
      ${renderPitchLinesSvg()}
      <div class="pitch-rows">
        ${rowsHtml}
      </div>
    </div>
    ${benchHtml}
  `;
}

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
    renderLineupPitch(container, { players: [], bench: null });
    metaEl.textContent = "";
    return;
  }
  metaEl.textContent = `Formation ${bestXi.formation} · XI ${fmtNum(bestXi.total_xpts)} xPts · w/ (C) ${fmtNum(bestXi.total_with_captain)} xPts`;
  // Best Valid XI has no bench and shows none.
  renderLineupPitch(container, { players: bestXi.players, bench: null });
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

function renderPlayAlong(pa, gwResults) {
  const hasSettled = Boolean(gwResults && gwResults.has_data && gwResults.settled_gws?.length);
  if ((!pa || !pa.has_data) && !hasSettled) {
    document.getElementById("playalong-empty").classList.remove("hidden");
    return;
  }
  document.getElementById("playalong-content").classList.remove("hidden");

  if (pa && pa.per_gw && pa.per_gw.length) {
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

  // Settled GW player results pitch + sortable breakdown table
  setupPlayAlongResults(gwResults);

  const dec = pa?.latest_decision;
  const showUpcomingDecision =
    Boolean(dec) && (!hasSettled || Number(dec.gameweek) > Number(gwResults.latest_gw));
  if (showUpcomingDecision) {
    document.getElementById("playalong-decision-card").classList.remove("hidden");
    const formStr = dec.formation ? ` (${dec.formation})` : "";
    document.getElementById("playalong-dec-title").textContent = `Upcoming Logged Decision — GW ${dec.gameweek}${formStr}`;
    document.getElementById("playalong-dec-meta").textContent = `Logged ${fmtUtc(dec.timestamp_utc)} · Hit -${dec.hit_cost} · Projected XI+(C): ${fmtNum(dec.expected_xi_points)} xPts`;
    document.getElementById("playalong-dec-reason").textContent = dec.reason;

    renderLineupPitch(document.getElementById("playalong-pitch-container"), {
      players: dec.xi || [],
      bench: dec.bench || [],
      emptyMessage: "No logged XI yet.",
    });

    const trBox = document.getElementById("playalong-transfers");
    if (dec.transfers_out?.length) {
      const outLi = dec.transfers_out.map((t) => `<li>${escapeHtml(t.name)} (${escapeHtml(t.team)}, sell £${fmtNum(t.selling_price, 1)}m)</li>`).join("");
      const inLi = dec.transfers_in.map((t) => `<li>${escapeHtml(t.name)} (${escapeHtml(t.team)}, buy £${fmtNum(t.buying_price, 1)}m)</li>`).join("");
      trBox.innerHTML = `<div class="transfer-box"><strong>Transfers OUT</strong><ul>${outLi}</ul></div><div class="transfer-box"><strong>Transfers IN</strong><ul>${inLi}</ul></div>`;
    } else {
      trBox.innerHTML = `<div class="transfer-box"><strong>Transfers:</strong> None (rolled free transfer)</div>`;
    }
  }
}

function renderPlayAlongResultsView() {
  const gwResults = STATE.gwResults;
  const gwKey = String(STATE.selectedResultGw);
  const gwData = gwResults?.gameweeks?.[gwKey];
  const agent = STATE.selectedResultAgent || "model";
  const agentData = gwData?.paper_team?.[agent];

  const titleEl = document.getElementById("playalong-res-title");
  const metaEl = document.getElementById("playalong-res-meta");
  const pitchEl = document.getElementById("playalong-results-pitch");
  const tbody = document.getElementById("playalong-results-tbody");
  const tfoot = document.getElementById("playalong-results-tfoot");

  const agentLabels = { model: "Model", last5: "Last5 Shadow", notransfers: "NoTransfers Shadow" };
  titleEl.textContent = `GW ${gwKey} Results — ${agentLabels[agent] || agent}`;

  if (!agentData || !Array.isArray(agentData.players)) {
    metaEl.textContent = "No settle data for this agent.";
    renderLineupPitch(pitchEl, { players: [], bench: null, emptyMessage: "No settled data for this agent." });
    tbody.innerHTML = "";
    tfoot.innerHTML = "";
    return;
  }

  const tot = agentData.totals || {};
  const avgPart = tot.average_entry_score !== undefined && tot.average_entry_score !== null
    ? ` · FPL Avg ${fmtNum(tot.average_entry_score, 0)}`
    : "";
  const hitPart = tot.hits ? ` (Gross ${fmtNum(tot.points_before_hits, 0)}, Hit -${tot.hits})` : "";
  metaEl.textContent = `Formation ${agentData.formation || "—"} · Net ${fmtNum(tot.points_after_hits, 0)} pts${hitPart} · Cap ${fmtNum(tot.captain_points, 0)}${avgPart}`;

  const xiPlayers = agentData.players.filter((p) => p.role === "XI");
  const benchPlayers = agentData.players.filter((p) => p.role === "bench");
  renderLineupPitch(pitchEl, {
    players: xiPlayers,
    bench: benchPlayers,
    mode: "results",
    emptyMessage: "No settled XI.",
  });

  // Sortable breakdown table
  const rows = agentData.players.map((p) => {
    const raw = p.raw_points !== undefined && p.raw_points !== null ? Number(p.raw_points) : null;
    const eff = p.effective_points !== undefined && p.effective_points !== null ? Number(p.effective_points) : null;
    const xp = p.expected_points !== undefined && p.expected_points !== null ? Number(p.expected_points) : null;
    const diff = raw !== null && xp !== null ? raw - xp : null;
    return {
      ...p,
      opponent: formatPlayerFixture(p) || "—",
      _diff: diff,
    };
  });

  const dir = STATE.resultSortDir === "asc" ? 1 : -1;
  const sortKey = STATE.resultSortKey;
  rows.sort((a, b) => {
    const getVal = (r) => {
      if (sortKey === "diff") return r._diff;
      if (sortKey === "team_short") return r.team_short || r.team || "";
      return r[sortKey];
    };
    const va = getVal(a);
    const vb = getVal(b);
    if (va === null || va === undefined) return 1;
    if (vb === null || vb === undefined) return -1;
    if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
    return String(va).localeCompare(String(vb)) * dir;
  });

  tbody.innerHTML = rows
    .map((p) => {
      const tags = [];
      if (p.is_captain) tags.push('<span class="role-tag tag-cap">C</span>');
      else if (p.is_vice) tags.push('<span class="role-tag">V</span>');
      if (p.auto_sub_in) tags.push('<span class="role-tag tag-sub-in">▲ In</span>');
      if (p.auto_sub_out) tags.push('<span class="role-tag tag-sub-out">▼ Out</span>');
      if (p.role === "bench" && !p.auto_sub_in) tags.push('<span class="role-tag">Bench</span>');

      const diffVal = p._diff;
      const diffCls = diffVal === null ? "muted" : diffVal > 0.05 ? "diff-pos" : diffVal < -0.05 ? "diff-neg" : "";
      const diffStr = diffVal === null ? "—" : `${diffVal >= 0 ? "+" : ""}${fmtNum(diffVal, 2)}`;

      return `
        <tr class="${p.role === "bench" && !p.auto_sub_in ? "row-bench" : ""}">
          <td><strong>${escapeHtml(p.name)}</strong>${tags.join("")}</td>
          <td>${escapeHtml(p.position || "—")}</td>
          <td>${escapeHtml(p.team_short || p.team || "—")}</td>
          <td>${escapeHtml(p.opponent)}</td>
          <td class="num">${p.minutes !== undefined && p.minutes !== null ? p.minutes : "—"}</td>
          <td class="num">${p.raw_points !== undefined && p.raw_points !== null ? fmtNum(p.raw_points, 0) : "—"}</td>
          <td class="num"><strong>${p.effective_points !== undefined && p.effective_points !== null ? fmtNum(p.effective_points, 0) : "—"}</strong></td>
          <td class="num">${p.expected_points !== undefined && p.expected_points !== null ? fmtNum(p.expected_points, 2) : "—"}</td>
          <td class="num ${diffCls}">${diffStr}</td>
        </tr>
      `;
    })
    .join("");

  tfoot.innerHTML = `
    <tr>
      <td colspan="5">Totals — Points before hits: ${fmtNum(tot.points_before_hits, 0)} · Hits: ${tot.hits ? `-${tot.hits}` : "0"} · Captain: ${fmtNum(tot.captain_points, 0)}</td>
      <td class="num">${fmtNum(tot.points_before_hits, 0)}</td>
      <td class="num">${fmtNum(tot.points_after_hits, 0)} net</td>
      <td colspan="2" class="num">${tot.hits ? `-${tot.hits} hit` : "0 hits"}</td>
    </tr>
  `;
}

function setupPlayAlongResults(gwResults) {
  const emptyEl = document.getElementById("playalong-results-empty");
  const bodyEl = document.getElementById("playalong-results-body");
  if (!gwResults || !gwResults.has_data || !gwResults.settled_gws?.length) {
    emptyEl.classList.remove("hidden");
    bodyEl.classList.add("hidden");
    return;
  }

  emptyEl.classList.add("hidden");
  bodyEl.classList.remove("hidden");
  STATE.gwResults = gwResults;
  STATE.selectedResultGw = gwResults.latest_gw;

  const sel = document.getElementById("playalong-gw-select");
  sel.innerHTML = [...gwResults.settled_gws]
    .reverse()
    .map((gw) => `<option value="${gw}">GW ${gw}</option>`)
    .join("");
  sel.value = String(STATE.selectedResultGw);
  sel.addEventListener("change", () => {
    STATE.selectedResultGw = Number(sel.value);
    renderPlayAlongResultsView();
  });

  document.querySelectorAll("#playalong-agent-toggle .toggle-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      STATE.selectedResultAgent = btn.dataset.agent;
      document.querySelectorAll("#playalong-agent-toggle .toggle-btn").forEach((b) => {
        const active = b.dataset.agent === STATE.selectedResultAgent;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", active ? "true" : "false");
      });
      renderPlayAlongResultsView();
    });
  });

  document.querySelectorAll("#playalong-results-table th[data-res-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.resSort;
      if (STATE.resultSortKey === k) {
        STATE.resultSortDir = STATE.resultSortDir === "desc" ? "asc" : "desc";
      } else {
        STATE.resultSortKey = k;
        STATE.resultSortDir = ["name", "position", "team_short", "opponent"].includes(k) ? "asc" : "desc";
      }
      document.querySelectorAll("#playalong-results-table th[data-res-sort]").forEach((h) => {
        h.classList.remove("sort-asc", "sort-desc");
      });
      th.classList.add(STATE.resultSortDir === "asc" ? "sort-asc" : "sort-desc");
      renderPlayAlongResultsView();
    });
  });

  renderPlayAlongResultsView();
}

function renderAccuracyLeadersView() {
  const gwResults = STATE.gwResults;
  const emptyEl = document.getElementById("accuracy-leaders-empty");
  const gridEl = document.getElementById("accuracy-leaders-grid");
  const actualList = document.getElementById("top-actual-list");
  const predList = document.getElementById("top-predicted-list");

  const gwData = gwResults?.gameweeks?.[String(STATE.selectedAccuracyGw)];
  const topActual = gwData?.top_actual || [];
  const topPred = gwData?.top_predicted || [];

  if (!topActual.length && !topPred.length) {
    emptyEl.classList.remove("hidden");
    gridEl.classList.add("hidden");
    return;
  }
  emptyEl.classList.add("hidden");
  gridEl.classList.remove("hidden");

  const keyOf = (p) => `${p.name}|${p.team_short || p.team || ""}|${p.position || ""}`;
  const predSet = new Set(topPred.map(keyOf));
  const actualSet = new Set(topActual.map(keyOf));

  actualList.innerHTML = topActual
    .map((p) => {
      const inBoth = predSet.has(keyOf(p));
      const bothTag = inBoth ? '<span class="both-badge" title="Also in model top 15">★ Both</span>' : "";
      const teamLabel = p.team_short || p.team || "";
      const rankLabel = p.model_rank ? ` · #${p.model_rank}` : "";
      return `
        <li class="${inBoth ? "in-both" : ""}">
          <span class="leader-main"><strong>${escapeHtml(p.name)}</strong> <span class="muted">(${escapeHtml(p.position)}, ${escapeHtml(teamLabel)}, £${fmtNum(p.price, 1)}m)</span>${bothTag}</span>
          <span class="leader-metrics"><strong>${fmtNum(p.actual_points, 0)} pts</strong> <span class="muted">(${p.minutes}&prime; · xP ${fmtNum(p.expected_points, 1)}${rankLabel})</span></span>
        </li>
      `;
    })
    .join("");

  predList.innerHTML = topPred
    .map((p) => {
      const inBoth = actualSet.has(keyOf(p));
      const bothTag = inBoth ? '<span class="both-badge" title="Also in top 15 scorers">★ Both</span>' : "";
      const teamLabel = p.team_short || p.team || "";
      return `
        <li class="${inBoth ? "in-both" : ""}">
          <span class="leader-main"><strong>${escapeHtml(p.name)}</strong> <span class="muted">(${escapeHtml(p.position)}, ${escapeHtml(teamLabel)})</span>${bothTag}</span>
          <span class="leader-metrics"><strong>xP ${fmtNum(p.expected_points, 2)}</strong> <span class="muted">→ ${fmtNum(p.actual_points, 0)} pts (${p.minutes}&prime;)</span></span>
        </li>
      `;
    })
    .join("");
}

function setupAccuracyLeaders(gwResults) {
  const sel = document.getElementById("accuracy-gw-select");
  const emptyEl = document.getElementById("accuracy-leaders-empty");
  const gridEl = document.getElementById("accuracy-leaders-grid");
  if (!sel || !emptyEl || !gridEl) return;

  if (!gwResults || !gwResults.has_data || !gwResults.settled_gws?.length) {
    emptyEl.classList.remove("hidden");
    gridEl.classList.add("hidden");
    sel.innerHTML = '<option value="">—</option>';
    return;
  }

  STATE.gwResults = gwResults;
  STATE.selectedAccuracyGw = gwResults.latest_gw;
  sel.innerHTML = [...gwResults.settled_gws]
    .reverse()
    .map((gw) => `<option value="${gw}">GW ${gw}</option>`)
    .join("");
  sel.value = String(STATE.selectedAccuracyGw);
  sel.addEventListener("change", () => {
    STATE.selectedAccuracyGw = Number(sel.value);
    renderAccuracyLeadersView();
  });
  renderAccuracyLeadersView();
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

async function initKitsGallery() {
  const gallery = document.getElementById("kits-gallery");
  if (!gallery) return;

  const nextGw = await fetchJsonSafe("data/next_gw.json");
  const seasonEl = document.getElementById("kits-season-pill");
  const countEl = document.getElementById("kits-count-pill");

  // Prefer the exact 20 teams from the current season's exported data if present.
  const teamMap = new Map();
  if (nextGw && Array.isArray(nextGw.players)) {
    for (const p of nextGw.players) {
      if (p.team_short && !teamMap.has(p.team_short)) {
        teamMap.set(p.team_short, p.team || TEAM_KIT_COLORS[p.team_short]?.name || p.team_short);
      }
    }
  }

  let entries = [];
  if (teamMap.size > 0) {
    entries = [...teamMap.entries()]
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([code, name]) => ({ code, name, player: { team_short: code, team: name, position: "MID" } }));
    if (seasonEl) seasonEl.textContent = `${nextGw.season || "Current Season"} (${entries.length} teams)`;
  } else {
    entries = Object.keys(TEAM_KIT_COLORS)
      .sort()
      .map((code) => ({
        code,
        name: TEAM_KIT_COLORS[code].name || code,
        player: { team_short: code, team: TEAM_KIT_COLORS[code].name || code, position: "MID" },
      }));
    if (seasonEl) seasonEl.textContent = `All Mapped Clubs (${entries.length})`;
  }

  if (countEl) countEl.textContent = `${entries.length} clubs + GK & fallback`;

  const clubCards = entries
    .map(({ code, name, player }) => {
      const kit = getKitColors(player);
      return `
        <div class="kit-card" role="group" aria-label="${escapeHtml(`${code} ${name} home kit, ${kit.pattern}`)}">
          <div class="kit-shirt-stage">${renderShirtSvg(kit)}</div>
          <div class="kit-code">${escapeHtml(code)}</div>
          <div class="kit-name">${escapeHtml(name)}</div>
          <div class="kit-pattern">${escapeHtml(kit.pattern || "solid")}</div>
        </div>
      `;
    })
    .join("");

  const specialCards = [
    { code: "GK", name: "Goalkeeper", kit: GK_KIT_COLORS, label: "distinct GK" },
    { code: "???", name: "Unknown Fallback", kit: DEFAULT_KIT_COLORS, label: "neutral fallback" },
  ]
    .map(
      ({ code, name, kit, label }) => `
      <div class="kit-card kit-card-special" role="group" aria-label="${escapeHtml(`${name} shirt`)}">
        <div class="kit-shirt-stage">${renderShirtSvg(kit)}</div>
        <div class="kit-code">${escapeHtml(code)}</div>
        <div class="kit-name">${escapeHtml(name)}</div>
        <div class="kit-pattern">${escapeHtml(label)}</div>
      </div>
    `
    )
    .join("");

  gallery.innerHTML = clubCards + specialCards;
}

async function initDashboard() {
  if (document.getElementById("kits-gallery")) {
    await initKitsGallery();
    return;
  }
  if (!document.getElementById("tab-next-gw")) return;

  setupTabs();
  const [meta, nextGw, topPicks, accuracy, playalong, gwResults] = await Promise.all([
    fetchJsonSafe("data/meta.json"),
    fetchJsonSafe("data/next_gw.json"),
    fetchJsonSafe("data/top_picks.json"),
    fetchJsonSafe("data/accuracy.json"),
    fetchJsonSafe("data/playalong.json"),
    fetchJsonSafe("data/gw_results.json"),
  ]);

  renderMeta(meta, nextGw);
  renderTopPicks(topPicks);
  setupNextGwControls(nextGw);
  renderAccuracy(accuracy);
  setupAccuracyLeaders(gwResults);
  renderPlayAlong(playalong, gwResults);
  renderAboutBacktest(accuracy);
}

document.addEventListener("DOMContentLoaded", initDashboard);
