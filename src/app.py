"""Streamlit dashboard for FPL expected-points predictions, pitch XI, and evaluation."""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.play_live import NOISE_WARNING, build_status_dataframe
from src.predict import LIVE_SEASON, predict_next_gameweek_ml

st.set_page_config(
    page_title="FPL Points Predictor",
    page_icon="⚽",
    layout="wide",
)

DISPLAY_COLS = [
    "web_name",
    "position",
    "team",
    "fixtures",
    "now_cost_m",
    "status",
    "expected_minutes",
    "expected_points_core",
    "ep_other_points",
    "expected_points",
]

VALID_FORMATIONS: dict[str, tuple[int, int, int]] = {
    "3-4-3": (3, 4, 3),
    "3-5-2": (3, 5, 2),
    "4-3-3": (4, 3, 3),
    "4-4-2": (4, 4, 2),
    "4-5-1": (4, 5, 1),
    "5-3-2": (5, 3, 2),
    "5-4-1": (5, 4, 1),
}

POS_COLORS = {
    "GK": ("#f5c542", "#1f2937"),
    "DEF": ("#10b981", "#ffffff"),
    "MID": ("#3b82f6", "#ffffff"),
    "FWD": ("#ef4444", "#ffffff"),
}


@st.cache_data(show_spinner="Training pipeline and predicting next gameweek...")
def load_live_predictions(refresh: bool = False) -> tuple[int, pd.DataFrame]:
    """Cache ML predictions in Streamlit so UI filtering is instant."""
    return predict_next_gameweek_ml(ROOT_DIR, top_n=0, force_refresh=refresh)


def _select_lineup(
    df: pd.DataFrame,
    formation: str,
    max_per_club: bool = True,
) -> tuple[str, dict[str, pd.DataFrame], pd.DataFrame]:
    """Pick optimal starting XI + 4-player bench respecting formation and optional 3-per-club."""
    pool = df.sort_values(["expected_points", "expected_minutes"], ascending=[False, False]).copy()

    def _pick_for_formation(n_def: int, n_mid: int, n_fwd: int) -> tuple[float, dict[str, pd.DataFrame], pd.DataFrame]:
        club_counts: dict[str, int] = {}
        used_keys: set[str] = set()

        def _take(pos: str, count: int) -> pd.DataFrame:
            chosen = []
            for _, row in pool[pool["position"] == pos].iterrows():
                key = str(row["player_key"])
                team = str(row["team"])
                if key in used_keys:
                    continue
                if max_per_club and club_counts.get(team, 0) >= 3:
                    continue
                chosen.append(row)
                used_keys.add(key)
                club_counts[team] = club_counts.get(team, 0) + 1
                if len(chosen) == count:
                    break
            return pd.DataFrame(chosen)

        gk_df = _take("GK", 1)
        def_df = _take("DEF", n_def)
        mid_df = _take("MID", n_mid)
        fwd_df = _take("FWD", n_fwd)

        xi = {"GK": gk_df, "DEF": def_df, "MID": mid_df, "FWD": fwd_df}
        xi_total = sum(float(part["expected_points"].sum()) for part in xi.values() if not part.empty)

        # Bench: 1 backup GK + 3 highest-scoring remaining outfielders.
        bench_gk = _take("GK", 1)
        bench_out = []
        for _, row in pool[pool["position"] != "GK"].iterrows():
            key = str(row["player_key"])
            team = str(row["team"])
            if key in used_keys:
                continue
            if max_per_club and club_counts.get(team, 0) >= 3:
                continue
            bench_out.append(row)
            used_keys.add(key)
            club_counts[team] = club_counts.get(team, 0) + 1
            if len(bench_out) == 3:
                break

        bench_df = pd.concat([bench_gk, pd.DataFrame(bench_out)], ignore_index=True)
        return xi_total, xi, bench_df

    if formation != "Auto (Best XI)":
        n_def, n_mid, n_fwd = VALID_FORMATIONS[formation]
        _, xi, bench_df = _pick_for_formation(n_def, n_mid, n_fwd)
        return formation, xi, bench_df

    best_form = "3-4-3"
    best_score = -1.0
    best_xi: dict[str, pd.DataFrame] = {}
    best_bench = pd.DataFrame()
    for fname, (nd, nm, nf) in VALID_FORMATIONS.items():
        score, xi, bench = _pick_for_formation(nd, nm, nf)
        if score > best_score:
            best_score = score
            best_form = fname
            best_xi = xi
            best_bench = bench
    return best_form, best_xi, best_bench


def _jersey_svg(fill_color: str) -> str:
    """Return a clean FPL-style football shirt SVG."""
    return (
        f'<svg width="42" height="38" viewBox="0 0 64 58" xmlns="http://www.w3.org/2000/svg">'
        f'<path d="M18 6 L26 2 Q32 8 38 2 L46 6 L60 16 L54 28 L46 24 L46 54 L18 54 L18 24 L10 28 L4 16 Z" '
        f'fill="{fill_color}" stroke="#ffffff" stroke-width="2.5" stroke-linejoin="round"/>'
        f'<path d="M26 2 Q32 10 38 2" fill="none" stroke="#ffffff" stroke-width="2"/>'
        f"</svg>"
    )


def _player_card_html(row: pd.Series, badge: str = "") -> str:
    """Render one FPL player card for the pitch or bench."""
    pos = str(row["position"])
    jersey_fill, _ = POS_COLORS.get(pos, ("#64748b", "#ffffff"))
    name = html.escape(str(row["web_name"]))
    fix = html.escape(str(row["fixtures"]))
    xpts = f"{float(row['expected_points']):.2f}"
    price = f"£{float(row['now_cost_m']):.1f}m"

    badge_html = ""
    if badge == "C":
        badge_html = '<span class="cap-badge">C</span>'
    elif badge == "V":
        badge_html = '<span class="vc-badge">V</span>'

    return f"""
    <div class="player-card">
      <div class="shirt-wrap">
        {_jersey_svg(jersey_fill)}
        {badge_html}
      </div>
      <div class="name-bar">{name}</div>
      <div class="fix-bar">{fix}</div>
      <div class="pts-bar">{xpts} xPts · {price}</div>
    </div>
    """


def render_fpl_pitch(
    xi: dict[str, pd.DataFrame],
    bench_df: pd.DataFrame,
    formation: str,
) -> str:
    """Build complete HTML/CSS for an FPL-style pitch with starting XI and bench."""
    all_xi = pd.concat([xi["GK"], xi["DEF"], xi["MID"], xi["FWD"]], ignore_index=True)
    sorted_xi = all_xi.sort_values("expected_points", ascending=False)
    cap_key = str(sorted_xi.iloc[0]["player_key"]) if len(sorted_xi) >= 1 else ""
    vc_key = str(sorted_xi.iloc[1]["player_key"]) if len(sorted_xi) >= 2 else ""

    def _row_html(df_pos: pd.DataFrame) -> str:
        cards = []
        for _, r in df_pos.iterrows():
            pk = str(r["player_key"])
            b = "C" if pk == cap_key else ("V" if pk == vc_key else "")
            cards.append(_player_card_html(r, badge=b))
        return "".join(cards)

    bench_cards = []
    for idx, (_, r) in enumerate(bench_df.iterrows()):
        label = "GKP" if idx == 0 else f"SUB {idx}"
        bench_cards.append(
            f'<div class="bench-slot"><div class="bench-lbl">{label}</div>{_player_card_html(r)}</div>'
        )

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      body {{
        margin: 0;
        padding: 0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        background: transparent;
      }}
      .fpl-wrapper {{
        max-width: 920px;
        margin: 0 auto;
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
        border: 2px solid #1e6b43;
      }}
      .pitch {{
        position: relative;
        padding: 22px 14px 26px 14px;
        background: repeating-linear-gradient(
          to bottom,
          #2f9356 0px,
          #2f9356 48px,
          #28844c 48px,
          #28844c 96px
        );
        display: flex;
        flex-direction: column;
        gap: 18px;
      }}
      /* Pitch markings */
      .pitch-outline {{
        position: absolute;
        inset: 12px;
        border: 2px solid rgba(255, 255, 255, 0.45);
        border-radius: 4px;
        pointer-events: none;
      }}
      .halfway-line {{
        position: absolute;
        left: 12px;
        right: 12px;
        top: 50%;
        border-top: 2px solid rgba(255, 255, 255, 0.45);
        pointer-events: none;
      }}
      .center-circle {{
        position: absolute;
        width: 110px;
        height: 110px;
        border: 2px solid rgba(255, 255, 255, 0.45);
        border-radius: 50%;
        left: 50%;
        top: 50%;
        transform: translate(-50%, -50%);
        pointer-events: none;
      }}
      .box-top {{
        position: absolute;
        width: 240px;
        height: 76px;
        border: 2px solid rgba(255, 255, 255, 0.45);
        border-top: none;
        left: 50%;
        top: 12px;
        transform: translateX(-50%);
        pointer-events: none;
      }}
      .box-bottom {{
        position: absolute;
        width: 240px;
        height: 76px;
        border: 2px solid rgba(255, 255, 255, 0.45);
        border-bottom: none;
        left: 50%;
        bottom: 12px;
        transform: translateX(-50%);
        pointer-events: none;
      }}
      .form-pill {{
        position: absolute;
        top: 18px;
        left: 20px;
        background: rgba(15, 23, 42, 0.78);
        color: #fff;
        font-size: 12px;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 999px;
        z-index: 2;
      }}
      .pitch-row {{
        position: relative;
        z-index: 2;
        display: flex;
        justify-content: space-evenly;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
      }}
      .player-card {{
        width: 114px;
        display: flex;
        flex-direction: column;
        align-items: center;
        text-align: center;
      }}
      .shirt-wrap {{
        position: relative;
        display: inline-block;
        filter: drop-shadow(0 3px 4px rgba(0, 0, 0, 0.35));
      }}
      .cap-badge, .vc-badge {{
        position: absolute;
        top: -2px;
        right: -6px;
        width: 20px;
        height: 20px;
        border-radius: 50%;
        font-size: 11px;
        font-weight: 800;
        display: flex;
        align-items: center;
        justify-content: center;
        border: 1.5px solid #ffffff;
      }}
      .cap-badge {{
        background: #111827;
        color: #facc15;
      }}
      .vc-badge {{
        background: #374151;
        color: #ffffff;
      }}
      .name-bar {{
        width: 100%;
        background: #37003c;
        color: #ffffff;
        font-size: 12px;
        font-weight: 700;
        padding: 3px 4px;
        border-radius: 4px 4px 0 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }}
      .fix-bar {{
        width: 100%;
        background: #f3f4f6;
        color: #111827;
        font-size: 10.5px;
        font-weight: 600;
        padding: 2px 4px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }}
      .pts-bar {{
        width: 100%;
        background: #00ff87;
        color: #37003c;
        font-size: 11px;
        font-weight: 800;
        padding: 2px 4px;
        border-radius: 0 0 4px 4px;
      }}
      .bench-strip {{
        background: #e5e7eb;
        padding: 12px 14px 14px 14px;
        border-top: 3px solid #37003c;
      }}
      .bench-title {{
        font-size: 12px;
        font-weight: 800;
        color: #37003c;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 8px;
        text-align: center;
      }}
      .bench-row {{
        display: flex;
        justify-content: space-evenly;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 10px;
      }}
      .bench-slot {{
        display: flex;
        flex-direction: column;
        align-items: center;
      }}
      .bench-lbl {{
        font-size: 10px;
        font-weight: 700;
        color: #4b5563;
        margin-bottom: 3px;
      }}
    </style>
    </head>
    <body>
      <div class="fpl-wrapper">
        <div class="pitch">
          <div class="pitch-outline"></div>
          <div class="halfway-line"></div>
          <div class="center-circle"></div>
          <div class="box-top"></div>
          <div class="box-bottom"></div>
          <div class="form-pill">Formation: {html.escape(formation)}</div>
          <div class="pitch-row">{_row_html(xi["GK"])}</div>
          <div class="pitch-row">{_row_html(xi["DEF"])}</div>
          <div class="pitch-row">{_row_html(xi["MID"])}</div>
          <div class="pitch-row">{_row_html(xi["FWD"])}</div>
        </div>
        <div class="bench-strip">
          <div class="bench-title">Substitutes (Bench)</div>
          <div class="bench-row">{"".join(bench_cards)}</div>
        </div>
      </div>
    </body>
    </html>
    """


def main() -> None:
    st.title("⚽ FPL Points Predictor")
    st.caption(
        "Time-aware ML pipeline (kickoff_time causal features, HistGBM minutes + per-position events)"
    )

    with st.sidebar:
        st.header("Lineup & Filters")
        formation = st.selectbox(
            "Formation",
            ["Auto (Best XI)", *VALID_FORMATIONS.keys()],
        )
        max_per_club = st.checkbox("Max 3 players per club (FPL rule)", value=True)
        pos_filter = st.selectbox("Table Position Filter", ["ALL", "GK", "DEF", "MID", "FWD"])
        max_price = st.slider("Max Price (£m)", min_value=3.5, max_value=16.5, value=16.5, step=0.5)
        top_n = st.slider("Top N Players (Table)", min_value=5, max_value=50, value=15, step=5)
        refresh_clicked = st.button("Refresh FPL API Data")

    if refresh_clicked:
        load_live_predictions.clear()
        next_gw, df = load_live_predictions(refresh=True)
    else:
        next_gw, df = load_live_predictions(refresh=False)

    filtered = df[df["now_cost_m"] <= max_price].copy()
    if pos_filter != "ALL":
        filtered = filtered[filtered["position"] == pos_filter]

    tab_pitch, tab_pred, tab_squad, tab_play, tab_eval, tab_api = st.tabs(
        [
            "FPL Pitch XI",
            "Next GW Top Picks",
            "Squad Breakdown (Top 5/Pos)",
            "Play Along",
            "Model Evaluation",
            "FastAPI",
        ]
    )

    with tab_pitch:
        st.subheader(f"{LIVE_SEASON} — Gameweek {next_gw} Predicted XI")
        chosen_form, xi, bench_df = _select_lineup(
            df[df["now_cost_m"] <= max_price],
            formation=formation,
            max_per_club=max_per_club,
        )
        xi_df = pd.concat([xi["GK"], xi["DEF"], xi["MID"], xi["FWD"]], ignore_index=True)
        xi_pts = float(xi_df["expected_points"].sum())
        cap_pts = float(xi_df["expected_points"].max()) if not xi_df.empty else 0.0
        xi_cost = float(xi_df["now_cost_m"].sum()) + float(bench_df["now_cost_m"].sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Formation", chosen_form)
        m2.metric("Starting XI xPts", f"{xi_pts:.2f}")
        m3.metric("With Captain (2x)", f"{xi_pts + cap_pts:.2f}")
        m4.metric("15-Man Squad Cost", f"£{xi_cost:.1f}m")

        pitch_html = render_fpl_pitch(xi, bench_df, chosen_form)
        components.html(pitch_html, height=760, scrolling=True)

    with tab_pred:
        st.subheader(f"{LIVE_SEASON} — Gameweek {next_gw}")
        c1, c2, c3, c4 = st.columns(4)
        top_overall = df.iloc[0]
        top_def = df[df["position"] == "DEF"].iloc[0]
        top_mid = df[df["position"] == "MID"].iloc[0]
        top_fwd = df[df["position"] == "FWD"].iloc[0]

        c1.metric("Top Overall (Captain)", top_overall["web_name"], f"{top_overall['expected_points']:.2f} xPts")
        c2.metric("Top DEF", top_def["web_name"], f"{top_def['expected_points']:.2f} xPts")
        c3.metric("Top MID", top_mid["web_name"], f"{top_mid['expected_points']:.2f} xPts")
        c4.metric("Top FWD", top_fwd["web_name"], f"{top_fwd['expected_points']:.2f} xPts")

        st.dataframe(
            filtered.head(top_n)[DISPLAY_COLS],
            use_container_width=True,
            hide_index=True,
        )

    with tab_squad:
        st.subheader(f"Top 5 per Position — {LIVE_SEASON} GW {next_gw}")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("### Defenders (DEF)")
            st.dataframe(
                df[df["position"] == "DEF"].head(5)[DISPLAY_COLS],
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("### Goalkeepers (GK)")
            st.dataframe(
                df[df["position"] == "GK"].head(5)[DISPLAY_COLS],
                use_container_width=True,
                hide_index=True,
            )
        with col_b:
            st.markdown("### Midfielders (MID)")
            st.dataframe(
                df[df["position"] == "MID"].head(5)[DISPLAY_COLS],
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("### Forwards (FWD)")
            st.dataframe(
                df[df["position"] == "FWD"].head(5)[DISPLAY_COLS],
                use_container_width=True,
                hide_index=True,
            )

    with tab_play:
        st.subheader("Play Along — Forward Test (Paper Team)")
        st.info(
            "Paper team only — NOT linked to any real FPL account. "
            "Decisions are logged before deadlines in `results/live_log/` and settled after each GW finishes. "
            f"{NOISE_WARNING}."
        )

        status_df, status_info = build_status_dataframe(ROOT_DIR)
        if status_df.empty:
            st.warning(
                "No settled gameweeks yet. Run `python src/play_live.py init`, "
                "`python src/play_live.py decide` (before deadline), and "
                "`python src/play_live.py settle <GW>` (after the GW finishes)."
            )
        else:
            st.markdown("#### Settled Gameweek Status Table")
            st.dataframe(status_df, use_container_width=True, hide_index=True)

            st.markdown("#### Cumulative Net Points (Model vs Shadows vs FPL Average)")
            chart_cols = {
                "Model": "model_cum",
                "Last5 Shadow": "last5_cum",
                "NoTransfers Shadow": "notr_cum",
                "FPL Average": "fpl_avg_cum",
            }
            chart_df = pd.DataFrame({"GW": status_df["gw"]})
            for label, col in chart_cols.items():
                if col in status_df.columns and status_df[col].notna().any():
                    chart_df[label] = status_df[col]
            st.line_chart(chart_df.set_index("GW"))

            ci = status_info.get("ci_vs_last5")
            if ci is not None:
                st.caption(
                    f"Bootstrap 95% CI (Model - Last5 per GW, n={ci['n_gws']} GWs): "
                    f"mean {ci['mean_diff_per_gw']:+.2f} pts/GW "
                    f"[{ci['ci_95_low_per_gw']:+.2f}, {ci['ci_95_high_per_gw']:+.2f}]"
                )

        # Latest logged pre-deadline decision for the model team
        log_dir = ROOT_DIR / "results" / "live_log"
        dec_files = []
        if log_dir.is_dir():
            for p in log_dir.glob("decision_gw*.json"):
                m = re.match(r"^decision_gw(\d+)\.json$", p.name)
                if m:
                    dec_files.append((int(m.group(1)), p))
        if dec_files:
            dec_files.sort(key=lambda pair: pair[0])
            latest_gw, latest_path = dec_files[-1]
            latest_dec = json.loads(latest_path.read_text(encoding="utf-8"))
            st.markdown(f"#### Latest Logged Decision — GW {latest_gw}")
            st.caption(
                f"Logged UTC: `{latest_dec.get('timestamp_utc')}` | "
                f"Deadline UTC: `{latest_dec.get('deadline_time_utc')}` | "
                f"Hit: `-{latest_dec.get('hit_cost', 0)} pts` | "
                f"Projected XI + (C): `{latest_dec.get('expected_xi_points', 0.0):.2f} xPts`"
            )
            st.write(f"**Reason:** {latest_dec.get('reason', '')}")

            if latest_dec.get("transfers_out"):
                t_col1, t_col2 = st.columns(2)
                with t_col1:
                    st.markdown("**Transfers OUT**")
                    st.dataframe(pd.DataFrame(latest_dec["transfers_out"]), use_container_width=True, hide_index=True)
                with t_col2:
                    st.markdown("**Transfers IN**")
                    st.dataframe(pd.DataFrame(latest_dec["transfers_in"]), use_container_width=True, hide_index=True)
            else:
                st.write("**Transfers:** None")

            sq_rows = latest_dec.get("squad", [])
            xi_set = set(latest_dec.get("xi", []))
            cap_k = latest_dec.get("captain")
            vc_k = latest_dec.get("vice_captain")
            xi_table = [
                {
                    "role": "C" if r["player_key"] == cap_k else ("V" if r["player_key"] == vc_k else "XI"),
                    "position": r["position"],
                    "player": r["web_name"],
                    "team": r["team"],
                    "price_m": r["current_price_tenths"] / 10.0,
                    "xPts": r["expected_points"],
                }
                for r in sq_rows
                if r["player_key"] in xi_set
            ]
            st.markdown("**Chosen Starting XI**")
            st.dataframe(pd.DataFrame(xi_table), use_container_width=True, hide_index=True)
        else:
            st.caption("No decision log files found in `results/live_log/` yet.")

    with tab_eval:
        results_path = ROOT_DIR / "results" / "results.md"
        if results_path.is_file():
            st.markdown(results_path.read_text(encoding="utf-8"))
        else:
            st.warning("results/results.md not found. Run `python src/evaluate.py` first.")

    with tab_api:
        st.markdown(
            """
            ### FastAPI Server

            Start the API server:
            ```bash
            python -m uvicorn src.api:app --reload --port 8000
            ```

            Endpoints:
            - `GET /health`
            - `GET /predictions?position=MID&top=10&max_price=8.0`
            - `GET /squad` (Top 2 GK, Top 5 DEF, Top 5 MID, Top 5 FWD, Top 15 overall)
            - `GET /evaluation` (Stage 5 Markdown report)
            - Interactive Swagger docs: `http://127.0.0.1:8000/docs`
            """
        )


if __name__ == "__main__":
    main()
