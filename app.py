import importlib

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

import quant_core as qc

qc = importlib.reload(qc)

st.set_page_config(page_title="台股客觀數據審核面板", layout="wide")

# --- 側邊欄 ---
st.sidebar.header("系統參數設定")

def _github_cfg_from_secrets() -> dict:
    try:
        return {
            "token": st.secrets.get("GITHUB_TOKEN", "") or "",
            "repo": st.secrets.get("GITHUB_REPO", "") or "",
            "branch": st.secrets.get("WATCHLIST_BRANCH", "") or "",
            "path": st.secrets.get("WATCHLIST_GITHUB_PATH", "") or "",
        }
    except Exception:
        return {}


github_cfg = qc.load_github_config(_github_cfg_from_secrets())

if "watchlist_editor" not in st.session_state:
    saved_entries = qc.load_watchlist_entries(github_cfg)
    st.session_state.watchlist_editor = qc.format_watchlist(saved_entries).strip("\n") or "6217"

candidate_code = st.sidebar.text_input(
    "新增監測股別",
    placeholder="輸入股票代號，例如 2330",
)
if st.sidebar.button("＋ 加入候選", use_container_width=True):
    candidate_code = candidate_code.strip()
    current_entries = qc.parse_watchlist_entries(st.session_state.watchlist_editor)
    current_codes = [entry["code"] for entry in current_entries]
    if not candidate_code:
        st.sidebar.warning("請先輸入股票代號")
    elif candidate_code in current_codes:
        st.sidebar.info(f"{candidate_code} 已在清單中")
    else:
        current_entries.append({"code": candidate_code, "note": "", "added": ""})
        st.session_state.watchlist_editor = qc.format_watchlist(current_entries).strip("\n")
        st.session_state.active_stock = candidate_code

watchlist_raw = st.sidebar.text_area(
    "自選清單（每行一個代號，可加註記）",
    key="watchlist_editor",
    height=160,
    help="例如 1590 對照組：看好 @2026-12-10。按儲存後寫入 GitHub persistent-data，註記會保留。",
)
watchlist_codes = qc.parse_watchlist(watchlist_raw)
if not watchlist_codes:
    watchlist_codes = ["6217"]
if st.session_state.get("active_stock") not in watchlist_codes:
    st.session_state.active_stock = watchlist_codes[0]
st.sidebar.caption(f"目前候選：{len(watchlist_codes)} 檔")
if st.sidebar.button("💾 儲存自選清單", type="primary", use_container_width=True):
    ok, info = qc.save_watchlist_durable(cfg=github_cfg, text=watchlist_raw)
    if ok:
        st.sidebar.success(info)
    else:
        st.sidebar.error(info)
st.sidebar.caption("永久儲存：GitHub `persistent-data` 分支（不隨 Cloud 重啟消失）")
lookback_years = st.sidebar.selectbox("歷史驗證回溯年數", options=[1, 2, 3], index=0)
fwd_days = st.sidebar.selectbox("綠燈／離場／對照觀察天數", options=[5, 10, 20], index=1)
brew_window = st.sidebar.selectbox("醞釀→綠燈觀察窗（交易日）", options=[5, 10, 20], index=1)
peer_horizon = st.sidebar.selectbox("歷史路徑天數", options=[10, 20, 40], index=1)
gap_tol = st.sidebar.slider("同條件乖離容差（％點）", min_value=3.0, max_value=15.0, value=8.0, step=1.0)
if "manual_disp_ids" in st.session_state:
    st.session_state.manual_disp_ids = [
        code for code in st.session_state.manual_disp_ids if code in watchlist_codes
    ]
manual_disposition_ids = st.sidebar.multiselect(
    "手動標記處置／注意／分盤（依代號）",
    options=watchlist_codes,
    key="manual_disp_ids",
    help="每一檔獨立標記，不會套用到其他代號",
)
manual_disposition_set = set(manual_disposition_ids)
risk_pct = st.sidebar.number_input("風險提示：單筆風險佔資金％", min_value=0.5, max_value=5.0, value=1.0, step=0.5)
capital = st.sidebar.number_input(
    "部位試算資金（元）",
    min_value=10_000.0,
    max_value=1_000_000_000.0,
    value=1_000_000.0,
    step=50_000.0,
    help="只用於 ATR 停損張數試算，不影響燈號",
)

_default_token = ""
try:
    _default_token = st.secrets.get("FINMIND_TOKEN", "") or ""
except Exception:
    _default_token = ""
api_token = st.sidebar.text_input("FinMind API Token", value=_default_token, type="password")
st.sidebar.markdown("---")
st.sidebar.info("FinMind 為日資料。盤中畫面與推播顯示的是最近一個已公告交易日，不是即時報價。完整當日資料多在 15:30 後。")
st.sidebar.caption("進場綠燈不變｜同條件對照比對同一組三關｜持倉與自選寫入 persistent-data 分支")

stock_id = st.segmented_control(
    "監測股別分頁",
    options=watchlist_codes,
    key="active_stock",
    selection_mode="single",
    help="切換候選股後，下方整個審核畫布會同步更新",
)


@st.cache_data(ttl=3600)
def cached_bundle(sid, start, end, token, _schema="bundle_v2"):
    return qc.load_stock_bundle(sid, start, end, token)


@st.cache_data(ttl=3600)
def cached_price(sid, start, end, token, _schema="price_v1"):
    return qc.load_price_history(sid, start, end, token)


@st.cache_data(ttl=3600)
def cached_disp(sid, start, end, token, manual):
    return qc.disposition_status(sid, start, end, token, manual)


@st.cache_data(ttl=3600)
def cached_fundamentals(sid, start, end, token, _schema="fund_v1"):
    revenue = qc.fetch_data("TaiwanStockMonthRevenue", sid, start, end, token)
    financials = qc.fetch_data("TaiwanStockFinancialStatements", sid, start, end, token)
    return revenue, qc._fetch_error(revenue) or "", financials, qc._fetch_error(financials) or ""


@st.cache_data(ttl=600)
def cached_notify_state(_schema="notify_v1"):
    try:
        return qc.load_notify_state(github_cfg)
    except Exception:
        return {}


watchlist_entries = qc.parse_watchlist_entries(watchlist_raw)
watchlist_notes = {entry["code"]: entry.get("note") or "" for entry in watchlist_entries}
watchlist_added = {entry["code"]: entry.get("added") or "" for entry in watchlist_entries}

st.title(f"📊 {stock_id} 客觀交易訊號審核")
if watchlist_notes.get(stock_id):
    added_label = f"｜加入日 {watchlist_added[stock_id]}" if watchlist_added.get(stock_id) else ""
    st.caption(f"{watchlist_notes[stock_id]}{added_label}")
if not api_token:
    st.warning("👈 請先輸入 FinMind API Token")
    st.stop()

start_date, end_date = qc.date_range(lookback_years)

with st.spinner("數據抓取與客觀運算中…"):
    usable, bundle_errs = cached_bundle(stock_id, start_date, end_date, api_token)
    if usable is None:
        detail = "；".join(bundle_errs) if bundle_errs else "請確認 Token／代號"
        st.error(f"獲取資料失敗：{detail}")
        st.stop()
    disp = cached_disp(stock_id, start_date, end_date, api_token, stock_id in manual_disposition_set)
    mkt, mkt_errs = cached_price("0050", start_date, end_date, api_token)
    market_weak = False
    market_note = "0050 價格不足"
    if mkt_errs:
        market_note += "（" + "；".join(mkt_errs) + "）"
    if mkt is not None and len(mkt):
        m_latest = mkt.iloc[-1]
        market_weak = bool(m_latest["close"] < m_latest["20MA"])
        market_note = (
            f"0050 {qc.fmt_num(m_latest['close'])}/{qc.fmt_num(m_latest['20MA'])}"
            + (" → 偏弱" if market_weak else " → 未弱")
            + f"｜資料日 {pd.Timestamp(m_latest['date']).strftime('%Y-%m-%d')}"
        )

latest = usable.iloc[-1]
latest_3 = usable.tail(3)
gate1 = bool(latest["gate1"] == 1)
gate2 = bool(latest["gate2"] == 1)
gate3 = bool(latest["gate3"] == 1)
price_ok = bool(latest["price_ok"] == 1)
vol_ok = bool(latest["vol_ok"] == 1)
x1 = bool(latest["xgate1"] == 1)
x2 = bool(latest["xgate2"] == 1)
x3 = bool(latest["xgate3"] == 1)
close_v = float(latest["close"])
ma_v = float(latest["20MA"])
ma_gap = float(latest["ma_gap_pct"])
vol_v = float(latest["Volume_張"])
thr_v = float(latest["vol_threshold"])
vol_ratio = float(latest["vol_ratio"]) if pd.notna(latest["vol_ratio"]) else np.nan

st.subheader(
    f"資料日：{latest['date'].strftime('%Y-%m-%d')}（FinMind 最近已公告交易日，非盤中即時）"
)
b1, b2 = st.columns(2)
with b1:
    if disp["active"]:
        st.error(f"🚫 處置／注意：**生效中**（{disp['detail']}）→ 綠燈降為僅觀察")
    else:
        st.success(f"✅ 處置／注意：未生效（{disp['detail']}）")
with b2:
    if market_weak:
        st.warning(f"📉 大盤：{market_note} → 綠燈建議僅觀察")
    else:
        st.info(f"📈 大盤：{market_note}")

# ===== 進場 =====
st.markdown("## 進場監測")
c1, c2, c3 = st.columns(3)
c1.metric("第一關：籌碼沉澱", "✅ 達標" if gate1 else "❌ 未達標", "融資連三日減少" if gate1 else "融資未連減")
c2.metric("第二關：法人進場", "✅ 達標" if gate2 else "❌ 未達標", "外資或投信連三日買超" if gate2 else "法人未連買")
c3.metric("第三關：技術確認", "✅ 達標" if gate3 else "❌ 未達標", "帶量站上月線" if gate3 else "量能或均線未達標")

pass_count = int(latest["pass_count"])
raw_green = pass_count == 3
observe_only = raw_green and (disp["active"] or market_weak)
if raw_green and not observe_only:
    st.success("🟢 **綠燈：三關全過，可評估計畫性操作。**")
elif observe_only:
    st.warning("🟡 **結構三關過，但處置或大盤弱 → 僅觀察。**")
elif pass_count == 2:
    st.warning("🟡 **黃燈：兩關滿足，醞釀中。**")
else:
    st.error("🔴 **紅燈：條件未齊。**")
if int(latest["brewing"]) == 1 and not gate3:
    st.info("⏳ 達標前預警：第三關醞釀中（門檻未放寬）")


def _assess_turnaround(panel, sid: str) -> dict:
    fund_start, fund_end = qc.date_range(max(int(lookback_years), 2))
    revenue, rev_err, financials, fin_err = cached_fundamentals(sid, fund_start, fund_end, api_token)
    if rev_err:
        revenue = pd.DataFrame()
    if fin_err:
        financials = pd.DataFrame()
    report = qc.assess_turnaround(panel, revenue, financials)
    baseline = qc.turnaround_baseline(
        cached_notify_state(),
        sid,
        report.get("data_date") or "",
    )
    return qc.apply_turnaround_changes(report, baseline)


def _turnaround_table(report: dict) -> pd.DataFrame:
    rows = []
    for item in report.get("signals") or []:
        status = item["status"]
        if item.get("newly_on"):
            status += "｜今日新亮"
        elif item.get("newly_off"):
            status += "｜今日熄滅"
        rows.append(
            {
                "類型": "翻身訊號",
                "名稱": item["name"],
                "狀態": status,
                "數值": item.get("value") or "無資料",
                "資料日": item.get("date") or "—",
                "說明": item.get("reason") or "無資料",
            }
        )
    for item in report.get("red_flags") or []:
        status = item["status"]
        if item.get("newly_on"):
            status += "｜今日新紅旗"
        elif item.get("newly_off"):
            status += "｜今日解除"
        rows.append(
            {
                "類型": "紅旗",
                "名稱": item["name"],
                "狀態": status,
                "數值": item.get("value") or "無資料",
                "資料日": item.get("date") or "—",
                "說明": item.get("reason") or "無資料",
            }
        )
    return pd.DataFrame(rows)


selected_report = _assess_turnaround(usable, stock_id)
st.markdown("## 收盤後翻身檢查")
st.caption("五個翻身訊號與三個紅旗都列出。缺資料顯示「無資料」，不影響進場燈。")
t1, t2, t3 = st.columns(3)
t1.metric("翻身訊號", f"{selected_report['passed']}/5")
t2.metric("紅旗", str(selected_report["red_count"]))
t3.metric("新紅旗", str(selected_report.get("new_red_count") or 0))
st.info(f"白話結論：{selected_report['conclusion']}")
with st.expander(f"{stock_id} 全部訊號與紅旗說明", expanded=True):
    st.dataframe(_turnaround_table(selected_report), hide_index=True, use_container_width=True)
    st.caption(qc.RESEARCH_FOOTER)

# ===== 區段高低定位（與進場燈分離）=====
st.markdown("## 區段高低定位（與進場燈分開）")
st.caption(
    "規則寫死、不模稜兩可。進場燈只答「結構是否確認」；本區只答「現在偏高還偏低」。"
    "兩者禁止互相替代：低點 ≠ 綠燈，綠燈 ≠ 低點。"
)
pos = qc.position_context(latest, pass_count)
p1, p2, p3, p4 = st.columns(4)
p1.metric(
    "60日收盤分位",
    f"{qc.fmt_num(pos['pct60'], 1)}%" if pos["pct60"] is not None else "—",
    pos["zone60"],
)
p2.metric(
    "120日收盤分位",
    f"{qc.fmt_num(pos['pct120'], 1)}%" if pos["pct120"] is not None else "—",
    pos["zone120"],
)
p3.metric("對月線乖離帶", pos["gap_band"], f"{qc.fmt_num(pos['gap'])}%｜{pos['gap_rule']}")
p4.metric(
    "距60日高／低",
    f"{qc.fmt_num(pos['dist_high60_pct'])}% / +{qc.fmt_num(pos['dist_low60_pct'])}%",
    "相對60日高點／低點",
)

rule_tbl = pd.DataFrame(
    [
        {"指標": "60日分位", "門檻（寫死）": "<20 偏低｜20～80 中性｜>80 偏高", "今日": f"{qc.fmt_num(pos['pct60'], 1)}% → {pos['zone60']}"},
        {"指標": "120日分位", "門檻（寫死）": "<20 偏低｜20～80 中性｜>80 偏高", "今日": f"{qc.fmt_num(pos['pct120'], 1)}% → {pos['zone120']}"},
        {"指標": "20MA乖離", "門檻（寫死）": "≤-10 深低｜-10~0 月下｜0~10 月上｜>10 遠高", "今日": f"{qc.fmt_num(pos['gap'])}% → {pos['gap_band']}"},
        {"指標": "主定位", "門檻（寫死）": "以60日為主，120日作一致／分歧註記", "今日": pos["primary_zone"]},
    ]
)
st.dataframe(rule_tbl, hide_index=True, use_container_width=True)

split_tbl = pd.DataFrame(
    [
        {"維度": "進場結構燈", "今日判定": pos["struct"], "答什麼": "三關是否確認（可當進場參考與否）"},
        {"維度": "區段高低位", "今日判定": pos["primary_zone"], "答什麼": "60/120日分位落在低／中／高哪一格"},
        {"維度": "月線位置帶", "今日判定": pos["gap_band"], "答什麼": "價格相對20MA的固定帶位"},
        {"維度": "合成讀法（非買賣建議）", "今日判定": pos["combo"], "答什麼": "兩維交叉後的唯一敘述，避免自行腦補"},
    ]
)
st.dataframe(split_tbl, hide_index=True, use_container_width=True)

# Force a single unambiguous banner
if pass_count < 3 and "偏低" in pos["primary_zone"]:
    st.warning(
        f"定位結論：**{pos['primary_zone']}** ＋ **{pos['struct']}** → {pos['combo']}"
    )
elif pass_count == 3 and "偏高" in pos["primary_zone"]:
    st.info(
        f"定位結論：**{pos['primary_zone']}** ＋ **{pos['struct']}** → {pos['combo']}"
    )
else:
    st.success(
        f"定位結論：**{pos['primary_zone']}** ＋ **{pos['struct']}** → {pos['combo']}"
    )

st.markdown("### 進場｜數據對映")
g1, g2, g3 = st.columns(3)
with g1:
    st.caption("融資變化＝融資餘額增減（今日餘額 − 昨日餘額，含現金償還）")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "日期": r["date"].strftime("%Y-%m-%d"),
                    "融資變化": qc.fmt_num(r["margin_change"], 0),
                    "當日": "✅ <0" if r["margin_change"] < 0 else "❌ ≥0",
                }
                for _, r in latest_3.iterrows()
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
with g2:
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "日期": r["date"].strftime("%Y-%m-%d"),
                    "外資": qc.fmt_num(r["foreign_net"], 0),
                    "投信": qc.fmt_num(r["trust_net"], 0),
                }
                for _, r in latest_3.iterrows()
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
with g3:
    st.write(f"收盤 {qc.fmt_num(close_v)}／20MA {qc.fmt_num(ma_v)}／乖離 {qc.fmt_num(ma_gap)}%")
    if price_ok:
        st.success(f"均線已過｜+{qc.fmt_num(ma_gap)}%")
    else:
        st.error(f"均線未過｜仍差約 {qc.fmt_num(abs(ma_gap))}%（約 {qc.fmt_num(ma_v - close_v)} 元）")
    st.write(f"量 {qc.fmt_num(vol_v, 0)}／門檻 {qc.fmt_num(thr_v, 0)}／量比 {qc.fmt_num(vol_ratio)}")
    if vol_ok:
        st.success(f"量能已過｜{qc.fmt_num(vol_ratio)}")
    else:
        st.error(f"量能未過｜量比仍差 {qc.fmt_num(1.5 - vol_ratio)}")

# ===== K線 =====
st.markdown("---")
st.markdown("## K線")
_price_for_candle = usable.copy()
_price_for_candle["date"] = pd.to_datetime(_price_for_candle["date"])
_candle = qc.build_candlestick_figure(_price_for_candle, title=f"{stock_id} K線")
if _candle is None:
    st.warning("K線無資料：缺少開、高、低、收，無法畫K線")
else:
    st.plotly_chart(
        _candle,
        width="stretch",
        theme=None,
        config={"scrollZoom": True, "displaylogo": False},
    )
    st.caption(
        "紅K＝收盤高於或等於開盤，綠K＝收盤低於開盤。"
        "預設近 120 個交易日，可滾輪縮放、拖曳平移；非交易日不留空。成交量單位為張。"
    )

# ===== 收盤價期間對照 =====
st.markdown("---")
st.markdown("## 收盤價期間對照")
period_choice = st.radio(
    "選擇期間",
    options=["近7日", "近1月", "自訂日期"],
    horizontal=True,
    help="近7日／近1月以交易日計；自訂可選起迄日",
)
price_view = usable.copy()
price_view["date"] = pd.to_datetime(price_view["date"])
latest_day = pd.Timestamp(latest["date"]).normalize()

if period_choice == "近7日":
    sliced = price_view.tail(7)
elif period_choice == "近1月":
    sliced = price_view.tail(22)
else:
    min_d = price_view["date"].min().date()
    max_d = price_view["date"].max().date()
    default_start = max((latest_day - pd.Timedelta(days=6)).date(), min_d)
    custom_range = st.date_input(
        "自訂日期區間",
        value=(default_start, max_d),
        min_value=min_d,
        max_value=max_d,
    )
    if isinstance(custom_range, (list, tuple)) and len(custom_range) == 2:
        d0, d1 = pd.Timestamp(custom_range[0]), pd.Timestamp(custom_range[1])
        if d0 > d1:
            d0, d1 = d1, d0
        sliced = price_view[(price_view["date"] >= d0) & (price_view["date"] <= d1)]
    else:
        sliced = price_view.tail(7)
        st.info("請選完整起迄日；暫以近7日顯示")

if sliced.empty:
    st.warning("此期間無交易日資料")
else:
    day_nums = [int(d.day) for d in sliced["date"]]
    st.caption(
        f"期間日號：{day_nums[0]}～{day_nums[-1]}（"
        + "、".join(str(n) for n in day_nums)
        + "）｜共 {0} 個交易日".format(len(sliced))
    )
    table_df = pd.DataFrame(
        {
            "日期": [d.strftime("%Y-%m-%d") for d in sliced["date"]],
            "日": day_nums,
            "收盤價": [round(float(v), 2) for v in sliced["close"]],
            "20MA": [
                round(float(v), 2) if pd.notna(v) else None for v in sliced["20MA"]
            ],
            "量(張)": [
                round(float(v), 0) if pd.notna(v) else None for v in sliced["Volume_張"]
            ],
        }
    )
    st.dataframe(table_df, hide_index=True, use_container_width=True)
    st.caption(f"{stock_id}｜{period_choice}收盤與月線對照表")

# ===== 離場 =====
st.markdown("---")
st.markdown("## 離場監測")
e1, e2, e3 = st.columns(3)
e1.metric("離場① 融資連增", "✅" if x1 else "—", "觸發" if x1 else "未觸發")
e2.metric("離場② 法人連賣", "✅" if x2 else "—", "觸發" if x2 else "未觸發")
e3.metric("離場③ 跌破月線", "✅" if x3 else "—", "觸發" if x3 else "未觸發")
xp = int(latest["x_pass"])
if xp == 3:
    st.error("🔴 離場紅燈：可評估出清／大減")
elif xp == 2:
    st.warning("🟡 離場黃燈：建議減碼或收緊停損")
else:
    st.success("🟢 離場結構未明顯破壞（非進場訊號）")

atr = float(latest["ATR14"]) if pd.notna(latest["ATR14"]) else np.nan
st.markdown("### 部位風控提示")
if not np.isnan(atr) and atr > 0:
    stop_dist = atr * 1.5
    risk_budget = float(capital) * (risk_pct / 100)
    shares = risk_budget / stop_dist
    st.caption(
        f"ATR≈{qc.fmt_num(atr)}｜1.5×ATR停損距≈{qc.fmt_num(stop_dist)}｜"
        f"示意停損價≈{qc.fmt_num(close_v - stop_dist)}｜"
        f"資金 {capital:,.0f} 元、風險 {risk_pct}% ≈ {qc.fmt_num(shares, 0)} 股"
        f"（{qc.fmt_num(shares/1000, 2)} 張）"
    )

# ===== 實際組 × 歷史對照 =====
st.markdown("---")
st.markdown("## 實際組 × 同條件歷史對照")
st.caption(
    f"同條件＝歷史上 G1／G2／G3 各自與今日相同"
    f"（{'過' if gate1 else '未過'}／{'過' if gate2 else '未過'}／{'過' if gate3 else '未過'}），"
    f"且乖離差在 ±{gap_tol} 個百分點內。"
    "連續達標日合併成一個事件（以該段第一天為觸發日）。"
    f"後 {fwd_days} 日統計只採用已走完的窗口。"
)

# simulate today as entry — same gate set, not merely the same pass count
sim_pc = pass_count
sim_gap = ma_gap
peer_idx_raw = qc.find_peer_indices(
    usable,
    sim_pc,
    sim_gap,
    gap_tol=gap_tol,
    exclude_date=latest["date"],
    gate1=1 if gate1 else 0,
    gate2=1 if gate2 else 0,
    gate3=1 if gate3 else 0,
)
peer_idx = qc.dedupe_clustered_triggers(peer_idx_raw)
loose_idx = qc.dedupe_clustered_triggers(
    qc.find_peer_indices(usable, sim_pc, sim_gap, gap_tol=gap_tol, exclude_date=latest["date"])
)
path_df = qc.peer_forward_paths(usable, peer_idx, horizon=max(peer_horizon, fwd_days))
summary = qc.summarize_peer_paths(path_df)
stats = qc.peer_stats_at_horizon(path_df, fwd_days)
trigger_tbl = qc.peer_trigger_events(usable, peer_idx, horizons=(5, 10, 20))

# lookback lamp census (independent of today's peer filter)
n_green = int((usable["green"] == 1).sum())
n_yellow = int((usable["yellow"] == 1).sum())
n_days = int(len(usable))

s1, s2, s3, s4 = st.columns(4)
s1.metric(
    "同三關事件",
    f"{len(peer_idx)} 件",
    f"達標日 {len(peer_idx_raw)}｜已完成{fwd_days}日 {stats.get('n', 0)}｜未完成 {stats.get('n_incomplete', 0)}",
)
s2.metric(
    f"觸發後{fwd_days}日上漲率",
    f"{stats['up_rate'] * 100:.1f}%" if stats.get("up_rate") is not None else "—",
    "只計已走完",
)
s3.metric(
    f"觸發後{fwd_days}日下跌率",
    f"{stats['down_rate'] * 100:.1f}%" if stats.get("down_rate") is not None else "—",
    "只計已走完",
)
s4.metric(f"觸發後{fwd_days}日中位%", qc.fmt_num(stats.get("median")), "未完成不代入")

# ---- 一眼結論（系統代為彙整）----
st.markdown("### 一眼結論（系統自動彙整）")
gate_label = f"{'✅' if gate1 else '❌'}{'✅' if gate2 else '❌'}{'✅' if gate3 else '❌'}"
st.info(
    f"今日三關 **{gate_label}**（{pass_count}/3）。"
    f"同條件要求歷史樣本的 G1、G2、G3 各自與今日相同，不是只比過關數量，"
    f"所以表內每一筆的三關狀態都是 {gate_label}。"
    f" 連續達標日已合併：{len(peer_idx_raw)} 個達標日 → {len(peer_idx)} 個事件。"
    f" 回溯區間內：綠燈 **{n_green}** 筆／黃燈 **{n_yellow}** 筆／交易日 {n_days}。"
)
completed_n = int(stats.get("n") or 0)
incomplete_n = int(stats.get("n_incomplete") or 0)
if completed_n < qc.MIN_PEER_SAMPLES:
    loose_note = ""
    if len(loose_idx) > len(peer_idx):
        loose_note = (
            f" 若只比關數 {pass_count}/3、不要求同一組關卡，另有 {len(loose_idx)} 個事件，"
            "那些樣本沒有併入上方統計。"
        )
    if completed_n == 0 and incomplete_n:
        st.warning(
            f"同三關事件有 {len(peer_idx)} 件，但後 {fwd_days} 日都尚未走完，"
            "不把最後一個可得報酬當成完整天期。"
            + loose_note
        )
    elif completed_n == 0:
        st.warning("目前沒有足夠的同三關歷史樣本，無法判斷後續走向。" + loose_note)
    else:
        st.warning(
            f"同三關且已走完 {fwd_days} 日的樣本只有 {completed_n} 筆，"
            f"少於 {qc.MIN_PEER_SAMPLES} 筆，統計不穩定，只供參考。"
            + loose_note
        )

if stats.get("n", 0) > 0:
    up_rate = stats.get("up_rate")
    down_rate = stats.get("down_rate")
    med = stats.get("median")
    p25 = float(summary.loc[summary["day"] == min(fwd_days, int(summary["day"].max())), "p25"].iloc[0]) if (
        not summary.empty and (summary["day"] <= fwd_days).any()
    ) else None
    # fallback p25 at nearest day
    if p25 is None and not summary.empty:
        near = summary.iloc[(summary["day"] - fwd_days).abs().argsort()[:1]]
        p25 = float(near["p25"].iloc[0]) if len(near) else None

    if up_rate is not None and med is not None:
        if up_rate >= 0.6 and med > 0 and (p25 is None or p25 > -5):
            trend_txt = "歷史同條件後偏向上（上漲率較高、中位為正）"
            st.success(f"走向判斷：**{trend_txt}**")
        elif down_rate is not None and down_rate >= 0.6 and med < 0:
            trend_txt = "歷史同條件後偏向下（下跌率較高、中位為負）"
            st.error(f"走向判斷：**{trend_txt}**")
        else:
            trend_txt = "歷史同條件後偏震盪／方向不明"
            st.warning(f"走向判斷：**{trend_txt}**")
    else:
        trend_txt = "樣本後續資料不足"
        st.warning(f"走向判斷：**{trend_txt}**")

    # auto then-vs-now aggregate
    if not trigger_tbl.empty:
        gap_med = trigger_tbl["乖離%"].median(skipna=True)
        vol_med = trigger_tbl["量比"].median(skipna=True)
        close_med = trigger_tbl["觸發收盤"].median(skipna=True)
        auto_cmp = pd.DataFrame(
            [
                {
                    "項目": "關數／三關",
                    "歷史同條件中位／典型": f"{gate_label}（與今日同一組三關）",
                    "今日": f"{pass_count}/3 {gate_label}",
                    "解讀": "同條件鎖定 G1／G2／G3 各自相同，不是只鎖關數",
                },
                {
                    "項目": "乖離%",
                    "歷史同條件中位／典型": qc.fmt_num(gap_med),
                    "今日": qc.fmt_num(ma_gap),
                    "解讀": (
                        "今日乖離接近歷史典型"
                        if pd.notna(gap_med) and abs(ma_gap - float(gap_med)) <= gap_tol
                        else "今日乖離偏離歷史典型，套用時宜打折"
                    ),
                },
                {
                    "項目": "量比",
                    "歷史同條件中位／典型": qc.fmt_num(vol_med),
                    "今日": qc.fmt_num(vol_ratio),
                    "解讀": (
                        "量能接近歷史典型"
                        if pd.notna(vol_med) and pd.notna(vol_ratio) and abs(float(vol_ratio) - float(vol_med)) <= 0.3
                        else "量能與歷史典型差距較大"
                    ),
                },
                {
                    "項目": f"後{fwd_days}日報酬",
                    "歷史同條件中位／典型": f"中位 {qc.fmt_num(med)}%｜漲率 {(up_rate or 0)*100:.0f}%｜跌率 {(down_rate or 0)*100:.0f}%",
                    "今日": "尚未走完",
                    "解讀": trend_txt,
                },
                {
                    "項目": "收盤價水準",
                    "歷史同條件中位／典型": qc.fmt_num(close_med),
                    "今日": qc.fmt_num(close_v),
                    "解讀": "價格絕對值僅供定位，主要看乖離／量比／後續％",
                },
            ]
        )
        st.dataframe(auto_cmp, hide_index=True, use_container_width=True)
        st.caption(
            "讀法：先看「走向判斷」→ 再看乖離／量比是否接近歷史典型 → "
            "需要細節時才下拉選單筆事件。不必把全部事件逐筆對完。"
        )

# chart: peers band + optional actuals
chart_df = None
chart_src = summary[summary["day"] <= peer_horizon] if not summary.empty else summary
if not chart_src.empty:
    chart_df = chart_src.set_index("day")[["p25", "median", "p75"]]
    chart_df.columns = ["歷史P25%", "歷史中位%", "歷史P75%"]

# open positions for this stock; remote sync once per session, then the local cache
if not st.session_state.get("positions_remote_synced"):
    positions, pos_msg = qc.load_positions(cfg=github_cfg, sync_remote=True)
    st.session_state.positions_remote_synced = True
    st.session_state.positions_sync_msg = pos_msg
else:
    positions, _pos_msg = qc.load_positions(cfg=github_cfg, sync_remote=False)
    pos_msg = st.session_state.get("positions_sync_msg") or ""
if pos_msg:
    st.caption(pos_msg)
open_pos = [p for p in positions if p.get("stock_id") == stock_id and p.get("status", "open") == "open"]

overlay_cols = {}
for p in open_pos:
    ap = qc.actual_path_from_entry(usable, p["entry_date"], float(p["entry_price"]), horizon=peer_horizon)
    if not ap.empty:
        overlay_cols[f"實際 {p['id']}({p['entry_date']})"] = ap.set_index("day")["ret_pct"]

st.markdown("### 歷史觸發事件表（對應上方次數）")
if trigger_tbl.empty:
    st.caption("無觸發樣本。")
    selected_event = None
else:
    event_tbl = trigger_tbl.reset_index(drop=True).copy()
    event_tbl.insert(0, "序號", np.arange(1, len(event_tbl) + 1))
    col_ret = f"後{fwd_days}日%"
    if col_ret in event_tbl.columns:
        valid = event_tbl[col_ret].dropna()
        missing_n = int(event_tbl[col_ret].isna().sum())
        up_n = int((valid > 0).sum())
        down_n = int((valid < 0).sum())
        flat_n = int((valid == 0).sum())
        st.write(
            f"事件 **{len(event_tbl)}** 件（連續達標已合併）。"
            f"後 {fwd_days} 日已走完 **{len(valid)}** 件：漲 **{up_n}**／跌 **{down_n}**／平 **{flat_n}**。"
            f"尚未走完 **{missing_n}** 件，報酬留空，不計入上漲率與中位數。"
        )
    st.dataframe(event_tbl, hide_index=True, use_container_width=True)
    st.caption("每一列＝歷史上一次與今日條件吻合的觸發；可在下方選一筆與今日對照。")

    labels = [
        f"#{int(r['序號'])}｜{r['觸發日']}｜收{r['觸發收盤']}｜乖離{r['乖離%']}%｜量比{r['量比']}"
        for _, r in event_tbl.iterrows()
    ]
    pick = st.selectbox(
        "選擇觸發事件（對照今日數值差異）",
        options=labels,
        index=0,
        help="選取後顯示當時條件與今日差異",
    )
    selected_event = event_tbl.iloc[labels.index(pick)]

    # overlay selected historical path
    sel_date = pd.Timestamp(selected_event["觸發日"]).normalize()
    pos_matches = np.flatnonzero(
        pd.to_datetime(usable["date"]).dt.normalize().to_numpy() == sel_date.to_datetime64()
    )
    if len(pos_matches):
        sel_pos = int(pos_matches[0])
        single_path = qc.peer_forward_paths(usable, np.array([sel_pos]), horizon=peer_horizon)
        if not single_path.empty:
            overlay_cols[f"選中 #{int(selected_event['序號'])}({selected_event['觸發日']})"] = (
                single_path.set_index("day")["ret_pct"]
            )

    st.markdown("#### 選中事件 × 今日對照")
    def _cell(v):
        if v is None or (isinstance(v, float) and (np.isnan(v) if isinstance(v, float) else False)):
            return "—"
        try:
            if pd.isna(v):
                return "—"
        except Exception:
            pass
        return str(v)

    gap_then = selected_event["乖離%"]
    vol_then = selected_event["量比"]
    compare_rows = [
        {
            "項目": "觸發日／基準日",
            "當時觸發": _cell(selected_event["觸發日"]),
            "今日現況": latest["date"].strftime("%Y-%m-%d"),
            "差異": "—",
        },
        {
            "項目": "收盤",
            "當時觸發": _cell(selected_event["觸發收盤"]),
            "今日現況": _cell(round(close_v, 2)),
            "差異": _cell(round(close_v - float(selected_event["觸發收盤"]), 2)),
        },
        {
            "項目": "關數",
            "當時觸發": f"{int(selected_event['關數'])}/3",
            "今日現況": f"{pass_count}/3",
            "差異": _cell(pass_count - int(selected_event["關數"])),
        },
        {
            "項目": "G1／G2／G3",
            "當時觸發": f"{selected_event['G1']}{selected_event['G2']}{selected_event['G3']}",
            "今日現況": f"{'✅' if gate1 else '❌'}{'✅' if gate2 else '❌'}{'✅' if gate3 else '❌'}",
            "差異": "—",
        },
        {
            "項目": "乖離%",
            "當時觸發": _cell(gap_then),
            "今日現況": _cell(round(ma_gap, 2)),
            "差異": _cell(round(ma_gap - float(gap_then), 2)) if gap_then is not None else "—",
        },
        {
            "項目": "量比",
            "當時觸發": _cell(vol_then),
            "今日現況": _cell(round(vol_ratio, 2) if pd.notna(vol_ratio) else None),
            "差異": _cell(round(float(vol_ratio) - float(vol_then), 2))
            if vol_then is not None and pd.notna(vol_ratio)
            else "—",
        },
        {
            "項目": "醞釀",
            "當時觸發": _cell(selected_event.get("醞釀") or "—"),
            "今日現況": "Y" if int(latest["brewing"]) == 1 else "—",
            "差異": "—",
        },
        {
            "項目": f"後{fwd_days}日%",
            "當時觸發": _cell(selected_event.get(col_ret)),
            "今日現況": "尚未發生",
            "差異": "—",
        },
    ]
    st.dataframe(pd.DataFrame(compare_rows), hide_index=True, use_container_width=True)

if chart_df is not None:
    plot = chart_df.copy()
    for name, ser in overlay_cols.items():
        plot = plot.join(ser.rename(name), how="outer")
    st.line_chart(plot)
    st.caption(
        "路徑＝每個同三關事件（連續段的第一天）之後的報酬分布（相對觸發日收盤）。"
        "縱軸％｜橫軸＝觸發後第 N 個交易日。尾端樣本變少，是因為較近的事件還沒走完，不是把最後報酬往後填。"
    )
else:
    st.info("同條件歷史樣本不足，無法畫路徑。可放寬乖離容差或拉長回溯年數。")

# 今日條件快照（方便對照表內觸發值）
st.markdown("### 今日觸發基準（用來匹配上表）")
st.write(
    f"關數 **{pass_count}/3**｜G1 {'✅' if gate1 else '❌'} G2 {'✅' if gate2 else '❌'} G3 {'✅' if gate3 else '❌'}"
    f"｜乖離 **{qc.fmt_num(ma_gap)}%**｜量比 **{qc.fmt_num(vol_ratio)}**"
    f"｜收盤 **{qc.fmt_num(close_v)}**｜容差 ±{gap_tol}% 點"
)
# register actual position
st.markdown("### 登記實際進場（寫入 GitHub `persistent-data`，與自選清單同一套永久庫）")
with st.form("add_pos"):
    fc1, fc2, fc3 = st.columns(3)
    entry_price = fc1.number_input("進場均價", min_value=0.01, value=float(close_v), step=0.5)
    lots = fc2.number_input("張數", min_value=0.0, value=10.0, step=1.0)
    entry_date = fc3.date_input("進場日", value=pd.Timestamp(latest["date"]).date())
    notes = st.text_input("備註（例：對照朋友單／自有資金）", value="")
    factors = st.multiselect(
        "當下記錄的候選因子（盈虧後調參用）",
        options=[
            "三關黃燈",
            "三關綠燈",
            "第三關醞釀",
            "深跌乖離",
            "量縮進場",
            "融資買進",
            "出關預期",
            "消息驅動對照",
            "大盤偏弱仍進",
            "處置／注意期",
        ],
        default=(["三關黃燈", "第三關醞釀"] if pass_count == 2 else [])
        + (["深跌乖離"] if ma_gap < -10 else [])
        + (["量縮進場"] if pd.notna(vol_ratio) and vol_ratio < 1 else []),
    )
    submitted = st.form_submit_button("登記實際組")
    if submitted:
        # use nearest row on/after entry_date for snapshot; price from form
        ed = pd.Timestamp(entry_date)
        rows = usable[usable["date"] >= ed]
        row = rows.iloc[0] if not rows.empty else latest
        rec = qc.snapshot_from_row(stock_id, row, entry_price, lots, notes, factors)
        rec["entry_date"] = ed.strftime("%Y-%m-%d")
        rec, ok, info = qc.add_position(rec, cfg=github_cfg)
        if ok:
            st.session_state.positions_flash = ("ok", f"已登記 {rec['id']}｜{stock_id} {lots}張 @ {entry_price}。{info}")
        else:
            st.session_state.positions_flash = ("warn", info)
        st.session_state.positions_remote_synced = True
        st.rerun()

flash = st.session_state.pop("positions_flash", None)
if flash:
    if flash[0] == "ok":
        st.success(flash[1])
    else:
        st.warning(flash[1])

if positions:
    st.markdown("### 持倉清單")
    show = []
    for p in positions:
        mt = None
        if p.get("status", "open") == "open" and p.get("stock_id") == stock_id:
            mt = (close_v / float(p["entry_price"]) - 1) * 100
        show.append(
            {
                "id": p.get("id"),
                "代號": p.get("stock_id"),
                "進場日": p.get("entry_date"),
                "均價": p.get("entry_price"),
                "張": p.get("lots"),
                "關數": p.get("entry_gates", {}).get("pass_count"),
                "因子": ",".join(p.get("factors") or []),
                "狀態": p.get("status", "open"),
                "現況報酬%": round(mt, 2) if mt is not None else p.get("realized_ret_pct"),
                "備註": p.get("notes", ""),
            }
        )
    st.dataframe(pd.DataFrame(show), hide_index=True, use_container_width=True)

    close_id = st.selectbox("平倉／結案（寫入結果供調參）", options=[""] + [p["id"] for p in positions if p.get("status") == "open"])
    if close_id:
        cx1, cx2 = st.columns(2)
        exit_px = cx1.number_input("平倉價", min_value=0.01, value=float(close_v), key="exit_px")
        if cx2.button("確認平倉"):
            ok, info = qc.close_position(close_id, exit_price=exit_px, cfg=github_cfg)
            if ok:
                st.session_state.positions_flash = ("ok", f"已結案。{info}")
            else:
                st.session_state.positions_flash = ("warn", info)
            st.session_state.positions_remote_synced = True
            st.rerun()

# ===== 歷史驗證（總覽）=====
st.markdown("---")
st.markdown("## 歷史驗證（規則統計）")
hist = usable.copy()
hist["fwd_ret"] = (hist["close"].shift(-fwd_days) / hist["close"] - 1) * 100
green_days = hist[hist["green"] == 1]
exit_days = hist[hist["exit_red"] == 1]
y2g_hits, y2g_n = qc.conversion_rate(hist["yellow"], hist["green"], brew_window)
b2g_hits, b2g_n = qc.conversion_rate(hist["brewing"], hist["green"], brew_window)
green_fwd = green_days.dropna(subset=["fwd_ret"])
exit_fwd = exit_days.dropna(subset=["fwd_ret"])
m1, m2, m3, m4 = st.columns(4)
m1.metric("綠燈出現率", qc.pct(len(green_days), len(hist)))
m2.metric(f"黃→綠({brew_window}日)", qc.pct(y2g_hits, y2g_n))
m3.metric(f"醞釀→綠({brew_window}日)", qc.pct(b2g_hits, b2g_n))
m4.metric(
    f"綠燈後{fwd_days}日上漲率",
    qc.pct(int((green_fwd["fwd_ret"] > 0).sum()), len(green_fwd)),
    f"平均 {qc.fmt_num(green_fwd['fwd_ret'].mean() if len(green_fwd) else np.nan)}%",
)
n1, n2 = st.columns(2)
n1.metric("離場紅出現率", qc.pct(len(exit_days), len(hist)))
n2.metric(
    f"離場紅後{fwd_days}日下跌率",
    qc.pct(int((exit_fwd["fwd_ret"] < 0).sum()), len(exit_fwd)),
    f"平均 {qc.fmt_num(exit_fwd['fwd_ret'].mean() if len(exit_fwd) else np.nan)}%",
)

st.markdown("### 事件回測（綠燈進、離場紅燈出）")
st.caption(
    "進場：進場綠燈由未亮轉為亮起的第一天，以收盤買進。"
    "出場：持有期間出現離場紅燈（三關全觸發）的當天，以收盤賣出。"
    "手續費單邊 0.1425%，賣出另計證交稅 0.3%。"
    "門檻與畫面上的燈號相同；這裡只把歷史燈號做成一段複利試算，期末若仍持有會強制結算，但不計入勝率。"
)
bt = qc.event_backtest(usable)
b1, b2, b3, b4 = st.columns(4)
b1.metric("訊號出場筆數", f"{bt['n_trades']} 筆", f"期末結算 {bt['n_force_settled']} 筆")
b2.metric(
    "勝率（訊號出場）",
    f"{bt['win_rate'] * 100:.1f}%" if bt.get("win_rate") is not None else "—",
)
b3.metric("平均報酬（訊號出場）", f"{qc.fmt_num(bt.get('avg_return_pct'))}%")
b4.metric(
    "策略總報酬",
    f"{qc.fmt_num(bt.get('total_return_pct'))}%",
    f"最大回撤 {qc.fmt_num(bt.get('max_drawdown_pct'))}%",
)
h1, h2 = st.columns(2)
h1.metric(
    "同期買進持有",
    f"{qc.fmt_num(bt.get('bh_total_return_pct'))}%",
    f"最大回撤 {qc.fmt_num(bt.get('bh_max_drawdown_pct'))}%",
)
h2.metric(
    "報酬差（策略 − 買進持有）",
    f"{qc.fmt_num((bt.get('total_return_pct') or 0) - (bt.get('bh_total_return_pct') or 0))}%",
)
if bt.get("dates") and bt.get("equity") and bt.get("bh_equity"):
    bt_chart = pd.DataFrame(
        {"策略權益": bt["equity"], "買進持有": bt["bh_equity"]},
        index=pd.to_datetime(bt["dates"]),
    )
    st.line_chart(bt_chart)
    st.caption("權益起點為 1。持有期間用收盤市值，賣出當日才扣手續費與證交稅。買進持有在最後一根同樣扣費後結算。")
if bt.get("trades"):
    trade_view = pd.DataFrame(bt["trades"])
    trade_view["出場方式"] = trade_view["signal_exit"].map({True: "離場紅燈", False: "期末結算"})
    trade_view = trade_view.rename(
        columns={
            "entry_date": "進場日",
            "exit_date": "出場日",
            "entry_price": "進場價",
            "exit_price": "出場價",
            "ret_pct": "報酬%",
        }
    )
    st.dataframe(
        trade_view[["進場日", "出場日", "進場價", "出場價", "報酬%", "出場方式"]],
        hide_index=True,
        use_container_width=True,
    )
else:
    st.caption("這段歷史沒有綠燈轉亮的進場事件。")

# ===== 自選掃描 =====
st.markdown("---")
st.markdown("## 自選清單掃描")
codes = qc.parse_watchlist(watchlist_raw)
scan_rows = []
scan_reports = {}
scan_panels = {}
light_counts = {"綠": 0, "黃": 0, "紅": 0, "僅觀察": 0, "資料失敗": 0}
with st.spinner("掃描自選…"):
    for code in codes:
        note = watchlist_notes.get(code, "")
        u, scan_errs = cached_bundle(code, start_date, end_date, api_token)
        if u is None:
            light_counts["資料失敗"] += 1
            row = {
                "代號": code,
                "狀態": "失敗",
                "原因": "；".join(scan_errs) if scan_errs else "無資料",
                "備註": note,
            }
            panel = None
        else:
            scan_panels[code] = u
            panel = u
            L = u.iloc[-1]
            pc = int(L["pass_count"])
            xp = int(L["x_pass"])
            dstat = cached_disp(code, start_date, end_date, api_token, code in manual_disposition_set)
            entry_label = "綠" if pc == 3 else ("黃" if pc == 2 else "紅")
            if pc == 3 and (dstat["active"] or market_weak):
                entry_label = "僅觀察"
            light_counts[entry_label] += 1
            pz = qc.position_context(L, pc)
            row = {
                "代號": code,
                "收盤": round(float(L["close"]), 2),
                "進場燈": entry_label,
                "進場關": pc,
                "區段定位": pz["primary_zone"],
                "60日分位": round(pz["pct60"], 1) if pz["pct60"] is not None else None,
                "月線帶": pz["gap_band"],
                "合成讀法": pz["combo"],
                "醞釀": "Y" if int(L["brewing"]) == 1 else "",
                "離場燈": "離場紅" if xp == 3 else ("離場黃" if xp == 2 else "OK"),
                "離場關": xp,
                "乖離%": round(float(L["ma_gap_pct"]), 2),
                "量比": round(float(L["vol_ratio"]), 2) if pd.notna(L["vol_ratio"]) else None,
                "處置": "Y" if dstat["active"] else "",
                "備註": note,
            }
        report = _assess_turnaround(panel, code)
        scan_reports[code] = report
        row["翻身"] = f"{report['passed']}/5"
        row["紅旗"] = report["red_count"]
        row["白話結論"] = report["conclusion"]
        scan_rows.append(row)

control_rows = [
    {
        "note": watchlist_notes.get(code, ""),
        "day_pct": qc.return_today(scan_panels.get(code)),
        "since_pct": qc.return_since(scan_panels.get(code), watchlist_added.get(code, "")),
    }
    for code in codes
]
overview = qc.format_daily_overview(
    qc.market_state_sentence(mkt),
    light_counts,
    scan_reports,
    qc.control_group_sentence(control_rows),
)
st.markdown("### 今日總覽")
st.text(overview)
st.caption(qc.RESEARCH_FOOTER)
st.dataframe(pd.DataFrame(scan_rows), hide_index=True, use_container_width=True)
st.markdown("### 各檔說明")
for code in codes:
    report = scan_reports[code]
    note = watchlist_notes.get(code, "")
    label = f"{code} {note}".strip()
    with st.expander(f"{label}｜{report['summary']}｜{report['conclusion']}", expanded=False):
        st.dataframe(_turnaround_table(report), hide_index=True, use_container_width=True)
        st.caption(qc.RESEARCH_FOOTER)

st.markdown("---")
st.markdown("## 定時監測與推播")
st.markdown(
    """
1. 推播通道見 `.streamlit/secrets.toml`（Gmail／Telegram／Discord）
2. **13:00 盤中快照**（台北）：交易日檢查一次，進場綠／黃／僅觀察、離場黃／紅或醞釀狀態有變化才推
3. **20:30 收盤後分析**（台北）：法人與融資資料出來後，推今日總覽與每檔翻身／紅旗；訊號有亮或今天有變化才寫原因
4. 週末不排程。證交所休市由交易日曆略過，不推播
5. 推播內的「資料日」是 FinMind 最近已公告的交易日，不是即時報價
6. 持倉、自選、推播去重與昨日翻身狀態寫在 GitHub `persistent-data`
7. 本機測試：`python scripts/daily_notify.py --slot close --dry-run`
8. 排程：`powershell -ExecutionPolicy Bypass -File scripts/register_windows_task.ps1`
"""
)
