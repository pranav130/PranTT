"""
Phase 4: Interactive Dark-Mode ICT/SMC Futures Trading Terminal (`app.py`).

Features:
- Clean `#0b0f19` dark-mode terminal UI
- Top controls: Futures Symbol selector, Strategy Mode toggle (Intraday vs Swing),
  and Chart Timeframe selector
- Interactive TradingView Lightweight Charts candlestick chart with horizontal price lines
  for Active 1H/4H OB top & bottom, PDH/PDL, PWH/PWL, and Entry (Blue) / SL (Red) / Target (Green)
- 4-Step PASS / PENDING / CONFLICT Checklist Panel
- Strategy Copilot Sidebar grounded in live SMC + Verdict JSON
- Backtest Lab tab (`backtesting.py`) + `watchlist.json` manager + Test Telegram button
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st
from streamlit_lightweight_charts import renderLightweightCharts

import ai_engine
import alert_worker
import data_fetcher
import smc_detector
import strategy_backtester
import webhook_tracker

# ------------------------------------------------------------------------------
# Page Config & Dark-Mode Terminal Theme (#0b0f19)
# ------------------------------------------------------------------------------

st.set_page_config(
    page_title="ICT/SMC Futures Intel",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0b0f19 !important;
            color: #e2e8f0 !important;
        }
        [data-testid="stSidebar"] {
            background-color: #0f172a !important;
            border-right: 1px solid #1e293b;
        }
        .metric-card {
            background: #111827;
            border: 1px solid #1e293b;
            border-radius: 10px;
            padding: 12px 16px;
            margin-bottom: 8px;
        }
        .metric-label {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94a3b8;
            margin-bottom: 4px;
        }
        .metric-value {
            font-size: 1.25rem;
            font-weight: 700;
            color: #f8fafc;
        }
        .badge {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            margin-right: 6px;
        }
        .badge-pass { background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid #059669; }
        .badge-pending { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid #d97706; }
        .badge-conflict { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid #dc2626; }
        .badge-long { background: rgba(16,185,129,0.22); color: #34d399; border: 1px solid #10b981; }
        .badge-short { background: rgba(239,68,68,0.22); color: #f87171; border: 1px solid #ef4444; }
        .badge-wait { background: rgba(148,163,184,0.18); color: #cbd5e1; border: 1px solid #64748b; }
        .step-row {
            background: #111827;
            border: 1px solid #1e293b;
            border-radius: 8px;
            padding: 10px 14px;
            margin-bottom: 8px;
            font-size: 0.88rem;
            line-height: 1.45;
        }
        .stTabs [data-baseweb="tab-list"] { gap: 8px; }
        .stTabs [data-baseweb="tab"] {
            background-color: #111827;
            border: 1px solid #1e293b;
            border-radius: 6px;
            color: #cbd5e1;
            padding: 6px 16px;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1e293b !important;
            color: #f8fafc !important;
            border-color: #38bdf8 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

@st.cache_data(ttl=120, show_spinner=False)
def cached_fetch_and_analyze(symbol: str) -> Dict[str, Any]:
    md = data_fetcher.fetch_multi_timeframe(symbol)
    smc = smc_detector.analyze_all_timeframes(symbol, market_data=md)
    news = data_fetcher.get_macro_news(limit_per_feed=3, max_total=8)
    return {"market_data": md, "smc": smc, "news": news}


IST = ZoneInfo("Asia/Kolkata")


def _to_ist_str(value: Any = None) -> str:
    """Format a datetime/timestamp/ISO string in IST (YYYY-MM-DD HH:MM:SS IST)."""
    if value is None:
        return datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    if isinstance(value, str) and not value.strip():
        return ""
    try:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    except Exception:
        return str(value)


def _format_df_timestamps_ist(df: pd.DataFrame) -> pd.DataFrame:
    """Convert any datetime columns in a display DataFrame to IST strings."""
    if df is None or df.empty:
        return df
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].apply(_to_ist_str)
    if isinstance(out.index, pd.DatetimeIndex):
        out.index = out.index.map(_to_ist_str)
    return out


def _status_badge(text: str) -> str:
    upper = (text or "").upper()
    if upper.startswith("PASS"):
        return '<span class="badge badge-pass">PASS</span>'
    if upper.startswith("CONFLICT"):
        return '<span class="badge badge-conflict">CONFLICT</span>'
    return '<span class="badge badge-pending">PENDING</span>'


def _strip_prefix(text: str) -> str:
    for p in ("PASS:", "PENDING:", "CONFLICT:"):
        if (text or "").upper().startswith(p):
            return text[len(p):].strip()
    return text or ""


def _build_chart_series(
    df: pd.DataFrame,
    smc: Dict[str, Any],
    mode: str,
    verdict: Dict[str, Any] | None,
) -> Dict[str, Any]:
    candles: List[Dict[str, Any]] = []
    if df is not None and not df.empty:
        tail = df.iloc[-220:]
        for ts, row in tail.iterrows():
            epoch = int(pd.Timestamp(ts).timestamp())
            candles.append({
                "time": epoch,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
            })

    price_lines: List[Dict[str, Any]] = []

    def _add_line(price: Any, color: str, title: str, line_style: int = 2, line_width: int = 1) -> None:
        if price is None:
            return
        try:
            p = float(price)
        except (TypeError, ValueError):
            return
        if p <= 0:
            return
        price_lines.append({
            "price": p,
            "color": color,
            "lineWidth": line_width,
            "lineStyle": line_style,
            "axisLabelVisible": True,
            "title": title,
        })

    liq = smc.get("liquidity", {})
    if liq.get("pdh"):
        _add_line(liq["pdh"]["price"], "#22d3ee", "PDH", line_style=2, line_width=1)
    if liq.get("pdl"):
        _add_line(liq["pdl"]["price"], "#06b6d4", "PDL", line_style=2, line_width=1)
    if liq.get("pwh"):
        _add_line(liq["pwh"]["price"], "#a855f7", "PWH", line_style=3, line_width=1)
    if liq.get("pwl"):
        _add_line(liq["pwl"]["price"], "#c084fc", "PWL", line_style=3, line_width=1)

    ob = smc.get("models", {}).get(mode, {}).get("active_intermediate_ob")
    if ob:
        tf_lbl = ob.get("timeframe", "").upper()
        dir_lbl = "BULL" if ob.get("direction") == "BULLISH" else "BEAR"
        _add_line(ob.get("top"), "#f59e0b", f"{tf_lbl} {dir_lbl} OB High", line_style=0, line_width=2)
        _add_line(ob.get("bottom"), "#f59e0b", f"{tf_lbl} {dir_lbl} OB Low", line_style=0, line_width=2)

    if verdict and verdict.get("verdict") in ("LONG", "SHORT"):
        _add_line(verdict.get("entry_price"), "#3b82f6", "ENTRY", line_style=0, line_width=2)
        _add_line(verdict.get("stop_loss"), "#ef4444", "SL", line_style=0, line_width=2)
        _add_line(verdict.get("target_price"), "#10b981", "TP", line_style=0, line_width=2)

    return {
        "candles": candles,
        "price_lines": price_lines,
    }


def _render_chart(df: pd.DataFrame, smc: Dict[str, Any], mode: str, verdict: Dict[str, Any] | None, chart_key: str) -> None:
    payload = _build_chart_series(df, smc, mode, verdict)
    if not payload["candles"]:
        st.warning("No candle data available for the selected timeframe.")
        return

    chart_options = {
        "height": 470,
        "layout": {
            "background": {"type": "solid", "color": "#0b0f19"},
            "textColor": "#cbd5e1",
        },
        "grid": {
            "vertLines": {"color": "#1e293b"},
            "horzLines": {"color": "#1e293b"},
        },
        "crosshair": {"mode": 0},
        "rightPriceScale": {"borderColor": "#334155"},
        "timeScale": {"borderColor": "#334155", "timeVisible": True, "secondsVisible": False},
    }

    series = [{
        "type": "Candlestick",
        "data": payload["candles"],
        "options": {
            "upColor": "#10b981",
            "downColor": "#ef4444",
            "borderVisible": False,
            "wickUpColor": "#10b981",
            "wickDownColor": "#ef4444",
        },
        "priceLines": payload["price_lines"],
    }]

    renderLightweightCharts([{"chart": chart_options, "series": series}], key=chart_key)


# ------------------------------------------------------------------------------
# Session State Defaults
# ------------------------------------------------------------------------------

if "verdicts" not in st.session_state:
    st.session_state["verdicts"] = {}
if "copilot_chats" not in st.session_state:
    st.session_state["copilot_chats"] = {}
if "auth_user" not in st.session_state:
    st.session_state["auth_user"] = None

# ------------------------------------------------------------------------------
# Multi-Tenant Login Gate (User + PIN via USER_DIRECTORY or fallback admin)
# ------------------------------------------------------------------------------

def _load_login_users() -> List[Dict[str, str]]:
    users = alert_worker.load_user_directory()
    if users:
        return users
    # Single-admin fallback if neither USER_DIRECTORY nor TELEGRAM_CHAT_ID is set
    return [{
        "user_id": "admin",
        "user_name": "Admin",
        "pin": alert_worker._get_env_or_st_secret("ADMIN_PIN") or "1234",
    }]


login_users = _load_login_users()
if st.session_state["auth_user"] is None:
    st.markdown(
        "<h2 style='margin-bottom:0.2rem; color:#f8fafc;'>ICT / SMC Futures Intelligence Terminal</h2>"
        "<p style='color:#94a3b8; margin-top:0; font-size:0.88rem;'>"
        "Multi-Tenant Personal Trading Terminal — Sign in with your Trader Profile &amp; PIN</p>",
        unsafe_allow_html=True,
    )
    _, login_col, _ = st.columns([1.2, 1.4, 1.2])
    with login_col:
        with st.form("multi_user_login_form", clear_on_submit=False):
            st.markdown("#### 🔐 Trader Sign-In")
            labels = [f"{u['user_name']} ({u['user_id'][-4:]})" for u in login_users]
            selected_idx = st.selectbox("Trader", range(len(labels)), format_func=lambda i: labels[i])
            pin_input = st.text_input("PIN", type="password", placeholder="Enter your PIN")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
            if submitted:
                chosen = login_users[selected_idx]
                if pin_input.strip() == str(chosen["pin"]).strip():
                    st.session_state["auth_user"] = chosen
                    st.session_state["copilot_chats"] = {}
                    st.rerun()
                else:
                    st.error("Invalid PIN for the selected trader profile.")
        st.caption(
            "Configure `USER_DIRECTORY` in `.env` or `st.secrets` as JSON "
            "`{\"<chat_id>\": {\"name\": \"Pranav\", \"pin\": \"1234\"}, ...}`."
        )
    st.stop()

current_user: Dict[str, str] = st.session_state["auth_user"]
current_user_id: str = str(current_user["user_id"])
current_user_name: str = str(current_user["user_name"])

# Ensure DB schema & load strictly isolated stats for logged-in user
webhook_tracker.init_db()
with webhook_tracker.get_db() as _conn:
    personal_stats = webhook_tracker.get_user_stats(_conn, current_user_id)
    personal_state_stats_live = webhook_tracker.get_user_setup_state_win_rates(
        _conn, current_user_id, source="LIVE"
    )
    personal_state_stats_all = webhook_tracker.get_user_setup_state_win_rates(
        _conn, current_user_id, source=None
    )
    personal_trade_rows = _conn.execute(
        """
        SELECT signal_id, timestamp, symbol, setup, setup_state, htf_achievement,
               ltf_achievement, cycle_type, sl_anchor, tier, side, entry, sl, tp, rr,
               status, execution_status, discipline_tag, actual_r,
               COALESCE(source, 'LIVE') AS source
        FROM user_trades
        WHERE user_id = ?
        ORDER BY COALESCE(signal_id, id) DESC, id DESC
        LIMIT 250
        """,
        (current_user_id,),
    ).fetchall()
    personal_trades = [dict(r) for r in personal_trade_rows]

# ------------------------------------------------------------------------------
# Header & Top Controls
# ------------------------------------------------------------------------------

st.markdown(
    "<h2 style='margin-bottom:0.2rem; color:#f8fafc;'>ICT / SMC Futures Intelligence Terminal</h2>"
    "<p style='color:#94a3b8; margin-top:0; font-size:0.88rem;'>"
    "Deterministic Python Market Structure + Gemini 3.5 Flash-Lite Gatekeeper + Backtest Lab</p>",
    unsafe_allow_html=True,
)

watchlist = strategy_backtester.load_watchlist()
all_symbols = list(dict.fromkeys(watchlist)) if watchlist else list(data_fetcher.SUPPORTED_SYMBOLS)

c1, c2, c3, c4 = st.columns([2.2, 3.2, 1.5, 1.6])
with c1:
    symbol = st.selectbox("Futures Symbol", all_symbols, index=0)
with c2:
    mode_label = st.radio(
        "Strategy Mode",
        [
            "Intraday Model (1D → 1H OB → 10m/15m)",
            "Swing Model: 1W -> 4H OB -> 1H Displacement",
        ],
        horizontal=True,
    )
    mode = "INTRADAY" if "Intraday" in mode_label else "SWING"
with c3:
    chart_tf = st.selectbox(
        "Chart Timeframe",
        ["15m", "10m", "5m", "1h", "4h", "1d", "1w"],
        index=0,
    )
with c4:
    st.write("")
    refresh_clicked = st.button("🔄 Refresh Data", use_container_width=True)

if refresh_clicked:
    cached_fetch_and_analyze.clear()

with st.spinner(f"Loading live multi-timeframe structure for {symbol}..."):
    bundle = cached_fetch_and_analyze(symbol)

market_data = bundle["market_data"]
smc = bundle["smc"]
news = bundle["news"]
model_state = smc.get("models", {}).get(mode, {})
verdict_key = f"{symbol}|{mode}"
active_verdict = st.session_state["verdicts"].get(verdict_key)

# ------------------------------------------------------------------------------
# Main Tabs: Live Terminal | Backtest Lab
# ------------------------------------------------------------------------------

tab_live, tab_journal, tab_backtest = st.tabs([
    "📡 Live Terminal",
    f"📒 My Journal ({current_user_name})",
    "🧪 Backtest Lab & Watchlist",
])

with tab_live:
    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>{symbol} Price</div>"
            f"<div class='metric-value'>{smc.get('current_price')}</div></div>",
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>Data Feed</div>"
            f"<div class='metric-value' style='font-size:1.0rem;'>{smc.get('data_source')}</div></div>",
            unsafe_allow_html=True,
        )
    with k3:
        v_text = active_verdict["verdict"] if active_verdict else ("READY" if model_state.get("prefilter_pass") else "WAIT")
        v_cls = "badge-long" if v_text == "LONG" else ("badge-short" if v_text == "SHORT" else "badge-wait")
        conf = f" ({active_verdict['confidence']}%)" if active_verdict else ""
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>AI Verdict</div>"
            f"<div class='metric-value'><span class='badge {v_cls}'>{v_text}</span><span style='font-size:0.9rem;color:#94a3b8;'>{conf}</span></div></div>",
            unsafe_allow_html=True,
        )
    with k4:
        flow = market_data.get("flow", {})
        oi_val = flow.get("open_interest")
        oi_str = f"{oi_val:,.0f}" if isinstance(oi_val, (int, float)) else "N/A"
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>Open Interest</div>"
            f"<div class='metric-value' style='font-size:1.05rem;'>{oi_str}</div></div>",
            unsafe_allow_html=True,
        )
    with k5:
        fr = flow.get("funding_rate_pct")
        fr_str = f"{fr:+.4f}%" if isinstance(fr, (int, float)) else "N/A"
        st.markdown(
            f"<div class='metric-card'><div class='metric-label'>Funding Rate</div>"
            f"<div class='metric-value' style='font-size:1.05rem;'>{fr_str}</div></div>",
            unsafe_allow_html=True,
        )

    # Chart + Checklist Split
    col_chart, col_panel = st.columns([2.2, 1.15])

    with col_chart:
        tf_df = market_data.get("timeframes", {}).get(chart_tf, pd.DataFrame())
        _render_chart(tf_df, smc, mode, active_verdict, chart_key=f"chart_{symbol}_{mode}_{chart_tf}_{len(st.session_state['verdicts'])}")
        st.caption(
            f"Last updated: **{_to_ist_str(smc.get('analyzed_at'))}** | "
            "Overlay legend — Amber solid: Active 1H/4H OB | Cyan dashed: PDH/PDL | "
            "Purple dotted: PWH/PWL | Blue/Red/Green solid: Entry / SL / TP (when triggered)."
        )

    with col_panel:
        st.markdown("#### 4-Step Strategy Checklist")
        if st.button("🤖 Evaluate Setup with Gemini", type="primary", use_container_width=True):
            with st.spinner(f"Running strict Gemini ({ai_engine.MODEL_NAME}) gatekeeper evaluation..."):
                v = ai_engine.evaluate_setup(
                    symbol=symbol,
                    mode=mode,
                    smc_json=smc,
                    flow_data=market_data.get("flow"),
                    news_data=news,
                )
                st.session_state["verdicts"][verdict_key] = v
                active_verdict = v
                st.rerun()

        if active_verdict:
            s1 = active_verdict["step1_htf_bias"]
            s2 = active_verdict["step2_htf_ob_status"]
            s3 = active_verdict["step3_ltf_trigger"]
            s4 = active_verdict["step4_target_liquidity"]
        else:
            htf_bias = model_state.get("htf_bias", "NEUTRAL")
            s1_state = "PASS" if htf_bias in ("BULLISH", "BEARISH") else ("CONFLICT" if htf_bias == "CONFLICTING" else "PENDING")
            s1 = f"{s1_state}: {htf_bias} — {model_state.get('htf_bias_reason', '')}"

            tf_label = "1h" if mode == "INTRADAY" else "4h"
            ob = model_state.get("active_intermediate_ob")
            if htf_bias in ("BULLISH", "BEARISH") and ob and ob.get("direction") != htf_bias:
                ob = None
            if ob and (ob.get("is_price_inside_ob") or ob.get("recently_tapped")):
                s2 = f"PASS: Tapping {ob['timeframe']} {ob['direction']} OB [{ob['bottom']}–{ob['top']}]"
            elif ob:
                s2 = f"PENDING: Active {ob['timeframe']} {ob['direction']} OB [{ob['bottom']}–{ob['top']}] ({ob['distance_pct']}% away)"
            elif htf_bias in ("BULLISH", "BEARISH"):
                s2 = f"PENDING: No active {tf_label} {htf_bias} OB aligned."
            else:
                s2 = f"PENDING: No active {tf_label} OB aligned."

            ltf_trigs = model_state.get("ltf_triggers", {})
            confirmed_tfs = [
                k for k, t in ltf_trigs.items()
                if t.get("prefilter_ready")
                and (htf_bias not in ("BULLISH", "BEARISH") or t.get("direction") == htf_bias)
            ]
            if confirmed_tfs:
                s3 = f"PASS: Confirmation displacement detected on {', '.join(confirmed_tfs)}."
            else:
                s3 = f"PENDING: Waiting for {'10m/15m' if mode == 'INTRADAY' else '1H'} displacement or MSS out of OB."

            curr_price = float(smc.get("current_price") or 0.0)
            targets = model_state.get("target_liquidity", [])
            if htf_bias == "BULLISH" and curr_price > 0:
                targets = [t for t in targets if float(t.get("price") or 0.0) > curr_price]
            elif htf_bias == "BEARISH" and curr_price > 0:
                targets = [t for t in targets if float(t.get("price") or 0.0) < curr_price]
            if targets:
                t0 = targets[0]
                s4 = f"PASS: Nearest target {t0['source']} @ {t0['price']}"
            else:
                side_lbl = "upside " if htf_bias == "BULLISH" else ("downside " if htf_bias == "BEARISH" else "")
                s4 = f"PENDING: No {side_lbl}unmitigated liquidity target identified."

        for idx_step, (title, raw) in enumerate([
            ("Step 1 — HTF Bias", s1),
            (f"Step 2 — {'1H' if mode == 'INTRADAY' else '4H'} OB & Displacement", s2),
            (f"Step 3 — {'10m/15m' if mode == 'INTRADAY' else '1H'} Displacement / MSS", s3),
            ("Step 4 — Liquidity / POI Target", s4),
        ], start=1):
            st.markdown(
                f"<div class='step-row'><strong>{title}</strong><br/>"
                f"{_status_badge(raw)}<span>{_strip_prefix(raw)}</span></div>",
                unsafe_allow_html=True,
            )

        if active_verdict:
            if active_verdict["verdict"] in ("LONG", "SHORT"):
                st.success(
                    f"**{active_verdict['verdict']}** | Entry: `{active_verdict['entry_price']}` | "
                    f"SL: `{active_verdict['stop_loss']}` | TP: `{active_verdict['target_price']}` | "
                    f"R:R `{active_verdict['risk_reward']}`"
                )
            st.markdown(
                f"<div class='step-row'><strong>Invalidation:</strong> {active_verdict['invalidation_rule']}"
                f"<br/><br/><strong>AI Reasoning:</strong> {active_verdict['reasoning']}</div>",
                unsafe_allow_html=True,
            )

    with st.expander("📰 Macro & Crypto News Headlines"):
        if not news:
            st.write("No RSS headlines fetched.")
        for n in news:
            tag = "🔴 HIGH" if n.get("high_impact") else "⚪ INFO"
            pub_ist = _to_ist_str(n.get("published", "")) if n.get("published") else ""
            st.markdown(f"**{tag} [{n.get('source')}]** {n.get('title')} — *{pub_ist}*")

    with st.expander("🔍 Inspect Raw Deterministic SMC JSON"):
        st.code(smc_detector.format_analysis_json(smc), language="json")


with tab_journal:
    st.markdown(f"### Personal Trade Journal & Discipline — `{current_user_name}`")
    st.caption(f"Strictly isolated view for Telegram ID `{current_user_id}` (`user_trades`).")

    bt_count = personal_stats.get("backtest", {}).get("total_trades", 0)
    journal_filter = st.radio(
        "Trade Source Filter",
        ["Live Logged Trades Only", f"Include Historical Backtest ({bt_count})"],
        index=0,
        horizontal=True,
        key=f"journal_source_filter_{current_user_id}",
    )
    live_only = journal_filter == "Live Logged Trades Only"
    view_stats = personal_stats["live"] if live_only else personal_stats

    at_b = view_stats["all_time"]
    d90_b = view_stats["last_90d"]
    rf_b = view_stats["discipline"]["rule_followed"]
    rb_b = view_stats["discipline"]["rule_broken"]
    emo_skips = view_stats["discipline"]["emotional_skips"]

    pm1, pm2, pm3, pm4, pm5 = st.columns(5)
    pm1.metric("Total Trades", f"{view_stats['total_trades']}", f"{view_stats['open_trades']} open/unlogged")
    pm2.metric("Win Rate / Net R", f"{at_b['win_rate_pct']:.1f}%", f"{at_b['net_r']:+.2f}R")
    pm3.metric("Last 90d WR", f"{d90_b['win_rate_pct']:.1f}%", f"{d90_b['net_r']:+.2f}R")
    pm4.metric("Rule-Followed vs Broken", f"{rf_b['win_rate_pct']:.1f}% / {rb_b['win_rate_pct']:.1f}%", f"{rf_b['net_r']:+.1f}R vs {rb_b['net_r']:+.1f}R")
    pm5.metric("Emotional Skips", f"{emo_skips}", "LIVE only" if live_only else "ALL rows")

    # 3-State Execution Breakdown (State A vs State B vs State C)
    state_stats_rows = personal_state_stats_live if live_only else personal_state_stats_all
    if state_stats_rows:
        st.markdown("#### Performance by Execution State (State A vs. State B vs. State C)")
        state_table = [
            {
                "State": r["label"],
                "Code": r["setup_state"],
                "Trades": r["total_trades"],
                "Avg R:R": f"{r['avg_rr']:.2f}:1" if r["avg_rr"] > 0 else "N/A",
                "All-Time WR": f"{r['all_time']['win_rate_pct']:.1f}% ({r['all_time']['wins']}W/{r['all_time']['losses']}L)",
                "All-Time Net R": f"{r['all_time']['net_r']:+.2f}R",
                "90d WR": f"{r['last_90d']['win_rate_pct']:.1f}% ({r['last_90d']['wins']}W/{r['last_90d']['losses']}L)",
                "90d Net R": f"{r['last_90d']['net_r']:+.2f}R",
            }
            for r in state_stats_rows
        ]
        st.dataframe(pd.DataFrame(state_table), use_container_width=True, hide_index=True)

    filtered_trades = (
        [t for t in personal_trades if str(t.get("source") or "LIVE").upper() == "LIVE"]
        if live_only
        else personal_trades
    )

    if filtered_trades:
        j_df = pd.DataFrame(filtered_trades)
        if "timestamp" in j_df.columns:
            j_df["timestamp"] = j_df["timestamp"].apply(_to_ist_str)
        st.dataframe(j_df, use_container_width=True, hide_index=True)
    elif live_only:
        st.info(
            f"No **live** trades logged yet for **{current_user_name}**. "
            "Tap buttons on incoming Telegram alerts (or send `/log`) to record live trades, "
            f"or switch to **Include Historical Backtest ({bt_count})** above to inspect the baseline."
        )
    else:
        st.info(
            f"No personal trades logged yet for **{current_user_name}**. "
            "Tap buttons on incoming Telegram alerts or send `/log` in Telegram to begin tracking."
        )


with tab_backtest:
    st.markdown("### Backtest Lab (`backtesting.py`)")
    _at = personal_stats["all_time"]
    st.info(
        f"**Note:** This lab runs a live `backtesting.py` simulation over recent 15m candles (up to 2,400 bars). "
        f"Your verified historical baseline (**{personal_stats['total_trades']} trades | "
        f"{_at['win_rate_pct']:.1f}% WR | {_at['net_r']:+.2f}R**) is in the "
        f"**`📒 My Journal ({current_user_name})`** tab."
    )
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        bt_symbol = st.selectbox("Backtest Symbol", all_symbols, index=0, key="bt_sym")
    with b2:
        bt_mode = st.selectbox("Model", ["INTRADAY", "SWING"], index=0, key="bt_mode")
    with b3:
        bt_rr = st.number_input("Target R:R Ratio", min_value=1.0, max_value=10.0, value=2.0, step=0.5)
    with b4:
        bt_cash = st.number_input("Initial Cash ($)", min_value=1000.0, max_value=1_000_000.0, value=10000.0, step=1000.0)

    p1, p2, p3, p4 = st.columns(4)
    with p1:
        bt_atr = st.slider("Displacement ATR Mult", min_value=1.0, max_value=2.5, value=1.5, step=0.1)
    with p2:
        bt_body = st.slider("Body-to-Range Ratio", min_value=0.45, max_value=0.85, value=0.65, step=0.05)
    with p3:
        bt_mss = st.checkbox("Require MSS Body Close", value=False)
    with p4:
        st.write("")
        run_bt = st.button("▶ Run Backtest", type="primary", use_container_width=True)

    if run_bt:
        with st.spinner(f"Backtesting {bt_symbol} ({bt_mode})..."):
            bt_res = strategy_backtester.run_smc_backtest(
                symbol=bt_symbol,
                mode=bt_mode,
                atr_mult=bt_atr,
                body_ratio=bt_body,
                rr_ratio=bt_rr,
                require_mss=bt_mss,
                initial_cash=bt_cash,
            )
        if "error" in bt_res:
            st.error(bt_res["error"])
        else:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Win Rate", f"{bt_res['win_rate_pct']}%")
            m2.metric("Profit Factor", f"{bt_res['profit_factor']}")
            m3.metric("Max Drawdown", f"{bt_res['max_drawdown_pct']}%")
            m4.metric("Total Return", f"{bt_res['return_pct']}%")
            m5.metric("Trades / Signals", f"{bt_res['num_trades']} / {bt_res['signals_detected']}")

            st.caption(
                f"Source: `{bt_res.get('data_source', 'unknown')}` | "
                f"Bars tested: `{bt_res.get('bars_tested', 0)}` (`{bt_res.get('ltf_tf', '15m')}`)"
            )
            skip_reasons = bt_res.get("skip_reasons") or {}
            if skip_reasons:
                reason_str = ", ".join(f"{k}: {v}" for k, v in skip_reasons.items())
                st.warning(f"Skipped signal(s) — {reason_str}")

            eq = bt_res.get("equity_curve")
            if eq is not None and not eq.empty:
                st.markdown("#### Equity Curve (IST)")
                eq_display = eq.copy()
                if isinstance(eq_display.index, pd.DatetimeIndex):
                    idx_utc = eq_display.index.tz_localize("UTC") if eq_display.index.tz is None else eq_display.index.tz_convert("UTC")
                    eq_display.index = idx_utc.tz_convert(IST).strftime("%Y-%m-%d %H:%M:%S IST")
                st.line_chart(eq_display)

            trades = bt_res.get("trades")
            if trades is not None and not trades.empty:
                st.markdown("#### Trade Log (IST)")
                st.dataframe(_format_df_timestamps_ist(trades), use_container_width=True)
            else:
                st.info("No trades triggered with these exact filter settings. Try lowering ATR multiplier or unchecking Require MSS.")

    st.divider()
    st.markdown("### Scanner Watchlist (`watchlist.json`)")
    wc1, wc2 = st.columns([2, 1])
    with wc1:
        wl_text = st.text_area(
            "One symbol per line (used by `alert_worker.py`):",
            value="\n".join(watchlist),
            height=130,
        )
        if st.button("💾 Save Watchlist"):
            updated = strategy_backtester.save_watchlist(wl_text.splitlines())
            st.success(f"Saved {len(updated)} symbols to watchlist.json: {', '.join(updated)}")
    with wc2:
        st.markdown("#### Telegram Alert Check")
        st.caption("Tests Bot API delivery with ISP timeout retries.")
        if st.button("📨 Test Telegram Connection", use_container_width=True):
            with st.spinner("Sending test message via api.telegram.org..."):
                ok, detail = alert_worker.test_telegram_connection()
            if ok:
                st.success(f"Connected! {detail}")
            else:
                st.error(f"Failed: {detail}")


# ------------------------------------------------------------------------------
# Strategy Copilot Sidebar
# ------------------------------------------------------------------------------

with st.sidebar:
    st.markdown(f"### 👤 {current_user_name}")
    st.caption(f"Isolated ID: `{current_user_id}` | Total Trades: `{personal_stats['total_trades']}`")
    if st.button("🚪 Logout", key="sidebar_logout_btn", use_container_width=True):
        st.session_state["auth_user"] = None
        st.session_state["copilot_chats"] = {}
        st.rerun()

    st.divider()
    st.markdown("### 🤖 Strategy Copilot")
    st.caption(f"Grounded in live `{symbol}` ({mode}) SMC data & `{current_user_name}`'s stats.")

    if st.button("📨 Test Telegram Connection", key="sidebar_tg_test", use_container_width=True):
        with st.spinner("Testing Telegram..."):
            ok, detail = alert_worker.test_telegram_connection()
        if ok:
            st.success(f"Sent! {detail}")
        else:
            st.error(detail)

    st.divider()

    chat_key = f"{symbol}|{mode}"
    chat_history: List[Dict[str, str]] = st.session_state["copilot_chats"].get(chat_key, [])[-6:]

    for msg in chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.text_input(
        "Ask about this chart structure:",
        key=f"copilot_input_{symbol}_{mode}",
        placeholder="Why is this setup WAIT?",
    )
    btn_ask, btn_clear = st.columns([2, 1])
    with btn_ask:
        ask_clicked = st.button("Ask Copilot", use_container_width=True)
    with btn_clear:
        clear_clicked = st.button("Clear Chat", use_container_width=True, disabled=not chat_history)

    if clear_clicked:
        st.session_state["copilot_chats"][chat_key] = []
        st.rerun()

    if ask_clicked and user_q.strip():
        prior_history = list(chat_history)
        question_text = user_q.strip()
        with st.spinner("Analyzing live structure..."):
            reply = ai_engine.ask_copilot(
                question=question_text,
                smc_json=smc,
                verdict_json=active_verdict,
                mode=mode,
                chat_history=prior_history,
                user_context={
                    "user_id": current_user_id,
                    "user_name": current_user_name,
                    "all_time": personal_stats["all_time"],
                    "last_90d": personal_stats["last_90d"],
                    "discipline": personal_stats["discipline"],
                },
            )
        updated_history = (
            prior_history
            + [
                {"role": "user", "content": question_text},
                {"role": "assistant", "content": reply},
            ]
        )[-6:]
        st.session_state["copilot_chats"][chat_key] = updated_history
        st.rerun()
