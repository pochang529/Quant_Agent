"""Shared Quant_Agent logic: data, gates, peers, positions, alerts."""
from __future__ import annotations

import base64
import json
import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
POSITIONS_PATH = DATA_DIR / "positions.json"
STATE_PATH = DATA_DIR / "notify_state.json"
WATCHLIST_PATH = DATA_DIR / "watchlist.txt"
DEFAULT_WATCHLIST = ["6217"]
# Separate branch so Streamlit Cloud (tracking main) does not redeploy on every save.
WATCHLIST_GITHUB_BRANCH = "persistent-data"
WATCHLIST_GITHUB_PATH = "data/watchlist.txt"
POSITIONS_GITHUB_PATH = "data/positions.json"
NOTIFY_STATE_GITHUB_PATH = "data/notify_state.json"
DEFAULT_GITHUB_REPO = "pochang529/Quant_Agent"
# Completed same-gate samples below this are too thin for a stable peer read.
MIN_PEER_SAMPLES = 5
# Taiwan cash-equity costs. These are not strategy thresholds.
FEE_RATE = 0.001425  # 手續費 0.1425%，買賣各計一次
SELL_TAX_RATE = 0.003  # 證券交易稅 0.3%，僅賣出

# Weekday closes from the TWSE holiday schedule (weekends are already excluded).
# 2025–2027：證交所市場開休市日期。含「僅結算、不交易」與補假。
TW_MARKET_HOLIDAYS = frozenset(
    {
        "2025-01-01",
        "2025-01-23",
        "2025-01-24",
        "2025-01-27",
        "2025-01-28",
        "2025-01-29",
        "2025-01-30",
        "2025-01-31",
        "2025-02-28",
        "2025-04-03",
        "2025-04-04",
        "2025-05-01",
        "2025-05-30",
        "2025-09-29",
        "2025-10-06",
        "2025-10-10",
        "2025-10-24",
        "2025-12-25",
        "2026-01-01",
        "2026-02-12",
        "2026-02-13",
        "2026-02-16",
        "2026-02-17",
        "2026-02-18",
        "2026-02-19",
        "2026-02-20",
        "2026-02-27",
        "2026-04-03",
        "2026-04-06",
        "2026-05-01",
        "2026-06-19",
        "2026-09-25",
        "2026-09-28",
        "2026-10-09",
        "2026-10-26",
        "2026-12-25",
        "2027-01-01",
        "2027-02-02",
        "2027-02-03",
        "2027-02-04",
        "2027-02-05",
        "2027-02-08",
        "2027-02-09",
        "2027-02-10",
        "2027-03-01",
        "2027-04-05",
        "2027-04-06",
        "2027-04-30",
        "2027-06-09",
        "2027-09-15",
        "2027-09-28",
        "2027-10-11",
        "2027-10-25",
        "2027-12-24",
        "2027-12-31",
    }
)
_TRADING_DATE_CACHE: dict[tuple[str, str], set[str]] = {}


def fmt_num(x, digits=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    try:
        if pd.isna(x):
            return "—"
    except Exception:
        pass
    return f"{float(x):,.{digits}f}"


def pct(n, d):
    if d == 0:
        return "—"
    return f"{n / d * 100:.1f}%"


def conversion_rate(flags: pd.Series, target: pd.Series, window: int) -> tuple[int, int]:
    idx = np.flatnonzero(flags.to_numpy() == 1)
    arr = target.to_numpy()
    hits = 0
    for i in idx:
        end = min(i + window, len(arr) - 1)
        if arr[i + 1 : end + 1].any():
            hits += 1
    return hits, len(idx)


def _empty_fetch(message: str) -> pd.DataFrame:
    df = pd.DataFrame()
    df.attrs["fetch_error"] = message
    return df


def _redact_secret(text: str, secret: str) -> str:
    if secret and secret in text:
        return text.replace(secret, "***")
    return text


def fetch_data(dataset, data_id, start, end, token):
    """Return a DataFrame. Failures are empty frames with attrs['fetch_error'] set."""
    label = f"{dataset}/{data_id or '-'}"
    if not token:
        return _empty_fetch(f"{label}：缺少 FinMind token")
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset": dataset,
        "start_date": start,
        "end_date": end,
        "token": token,
    }
    # Trading-date and other reference sets reject or ignore an empty data_id.
    if data_id:
        params["data_id"] = data_id
    try:
        response = requests.get(url, params=params, timeout=60)
    except Exception as exc:
        detail = _redact_secret(str(exc), token)
        return _empty_fetch(f"{label} 連線失敗：{detail}")
    try:
        resp = response.json()
    except Exception:
        snippet = _redact_secret((response.text or "")[:180], token)
        return _empty_fetch(f"{label} HTTP {response.status_code}：回應不是 JSON（{snippet}）")
    if response.status_code >= 400 or resp.get("msg") != "success":
        detail = resp.get("msg") or resp.get("message") or str(resp)[:180]
        detail = _redact_secret(str(detail), token)
        return _empty_fetch(f"{label} HTTP {response.status_code}：{detail}")
    return pd.DataFrame(resp.get("data") or [])


def _fetch_error(df: pd.DataFrame) -> str | None:
    err = df.attrs.get("fetch_error")
    return str(err) if err else None


def fetch_disposition(stock, start, end, token):
    return fetch_data("TaiwanStockDispositionSecuritiesPeriod", stock, start, end, token)


def margin_balance_change(margin: pd.DataFrame) -> pd.Series:
    """當日融資餘額變動，對齊券商顯示的餘額增減。

    優先使用 今日餘額 − 昨日餘額（已含現金償還與其他餘額調整）。
    缺餘額時改以 融資買進 − 融資賣出 − 現金償還。
    連三日減少／連增的門檻不變，只修正變動的定義。
    """
    idx = margin.index

    def num(col: str, default: float = np.nan) -> pd.Series:
        if col not in margin.columns:
            return pd.Series(default, index=idx, dtype="float64")
        return pd.to_numeric(margin[col], errors="coerce")

    buy = num("MarginPurchaseBuy")
    sell = num("MarginPurchaseSell")
    if "MarginPurchaseCashRepayment" in margin.columns:
        cash = num("MarginPurchaseCashRepayment").fillna(0.0)
    else:
        cash = pd.Series(0.0, index=idx, dtype="float64")
    formula = buy - sell - cash

    has_balance = (
        "MarginPurchaseTodayBalance" in margin.columns
        and "MarginPurchaseYesterdayBalance" in margin.columns
    )
    if not has_balance:
        return formula
    today = num("MarginPurchaseTodayBalance")
    yesterday = num("MarginPurchaseYesterdayBalance")
    balance = today - yesterday
    return balance.where(today.notna() & yesterday.notna(), formula)


def build_panel(df_price, df_inst, df_margin):
    price = df_price.copy()
    price["date"] = pd.to_datetime(price["date"])
    price = price.sort_values("date").drop_duplicates("date")
    price["20MA"] = price["close"].rolling(20).mean()
    price["Volume_張"] = price["Trading_Volume"] / 1000
    price["5_Vol_MA"] = price["Volume_張"].rolling(5).mean()
    price["vol_threshold"] = price["5_Vol_MA"] * 1.5
    price["vol_ratio"] = price["Volume_張"] / price["5_Vol_MA"]
    price["ma_gap_pct"] = (price["close"] - price["20MA"]) / price["20MA"] * 100

    prev_close = price["close"].shift(1)
    tr = pd.concat(
        [
            price["max"] - price["min"],
            (price["max"] - prev_close).abs(),
            (price["min"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    price["ATR14"] = tr.rolling(14).mean()
    # Zone positioning (separate from entry gates)
    price["px_pct60"] = price["close"].rolling(60).apply(
        lambda s: float(pd.Series(s).rank(pct=True).iloc[-1] * 100), raw=False
    )
    price["px_pct120"] = price["close"].rolling(120).apply(
        lambda s: float(pd.Series(s).rank(pct=True).iloc[-1] * 100), raw=False
    )
    price["high60"] = price["close"].rolling(60).max()
    price["low60"] = price["close"].rolling(60).min()
    price["dist_high60_pct"] = (price["close"] / price["high60"] - 1) * 100
    price["dist_low60_pct"] = (price["close"] / price["low60"] - 1) * 100

    inst = df_inst.copy()
    inst["date"] = pd.to_datetime(inst["date"])
    foreign = inst[inst["name"] == "Foreign_Investor"].copy()
    foreign["foreign_net"] = foreign["buy"] - foreign["sell"]
    trust = inst[inst["name"] == "Investment_Trust"].copy()
    trust["trust_net"] = trust["buy"] - trust["sell"]

    margin = df_margin.copy()
    margin["date"] = pd.to_datetime(margin["date"])
    margin["margin_change"] = margin_balance_change(margin)

    panel = price.merge(foreign[["date", "foreign_net"]], on="date", how="left")
    panel = panel.merge(trust[["date", "trust_net"]], on="date", how="left")
    panel = panel.merge(margin[["date", "margin_change"]], on="date", how="left")
    panel = panel.sort_values("date").reset_index(drop=True)

    panel["gate1"] = panel["margin_change"].rolling(3).apply(
        lambda s: float(len(s) == 3 and (s < 0).all()), raw=False
    )
    panel["foreign_3ok"] = panel["foreign_net"].rolling(3).apply(
        lambda s: float(len(s) == 3 and (s > 0).all()), raw=False
    )
    panel["trust_3ok"] = panel["trust_net"].rolling(3).apply(
        lambda s: float(len(s) == 3 and (s > 0).all()), raw=False
    )
    panel["gate2"] = ((panel["foreign_3ok"] == 1) | (panel["trust_3ok"] == 1)).astype(float)
    panel["price_ok"] = (panel["close"] > panel["20MA"]).astype(float)
    panel["vol_ok"] = (panel["Volume_張"] > panel["vol_threshold"]).astype(float)
    panel["gate3"] = ((panel["price_ok"] == 1) & (panel["vol_ok"] == 1)).astype(float)
    panel["pass_count"] = panel[["gate1", "gate2", "gate3"]].sum(axis=1)
    panel["green"] = (panel["pass_count"] == 3).astype(int)
    panel["yellow"] = (panel["pass_count"] == 2).astype(int)

    near_ma = (panel["ma_gap_pct"] >= -2) & (panel["ma_gap_pct"] < 0)
    vol_warming = (panel["vol_ratio"] >= 1.0) & (panel["vol_ratio"] < 1.5)
    panel["brewing"] = (
        ((panel["gate1"] == 1) & (panel["gate2"] == 1) & (panel["gate3"] == 0))
        | ((panel["gate1"] == 1) & (panel["gate2"] == 1) & near_ma & vol_warming)
    ).astype(int)

    panel["xgate1"] = panel["margin_change"].rolling(3).apply(
        lambda s: float(len(s) == 3 and (s > 0).all()), raw=False
    )
    panel["x_foreign_3"] = panel["foreign_net"].rolling(3).apply(
        lambda s: float(len(s) == 3 and (s < 0).all()), raw=False
    )
    panel["x_trust_3"] = panel["trust_net"].rolling(3).apply(
        lambda s: float(len(s) == 3 and (s < 0).all()), raw=False
    )
    panel["xgate2"] = ((panel["x_foreign_3"] == 1) | (panel["x_trust_3"] == 1)).astype(float)
    panel["xgate3"] = (panel["close"] < panel["20MA"]).astype(float)
    panel["x_pass"] = panel[["xgate1", "xgate2", "xgate3"]].sum(axis=1)
    panel["exit_red"] = (panel["x_pass"] == 3).astype(int)
    panel["exit_yellow"] = (panel["x_pass"] == 2).astype(int)
    return panel


def classify_zone_percentile(pct: float | None) -> tuple[str, str]:
    """Hard thresholds for 60/120d close percentile. Returns (label, rule)."""
    if pct is None or (isinstance(pct, float) and np.isnan(pct)):
        return "資料不足", "需滿窗口交易日"
    if pct < 20:
        return "區段偏低", "分位 < 20"
    if pct > 80:
        return "區段偏高", "分位 > 80"
    return "區段中性", "分位 20～80"


def classify_ma_gap_band(gap: float | None) -> tuple[str, str]:
    """Hard thresholds vs 20MA gap %. Returns (label, rule)."""
    if gap is None or (isinstance(gap, float) and np.isnan(gap)):
        return "資料不足", "無 20MA"
    if gap <= -10:
        return "深低於月線", "乖離 ≤ -10%"
    if gap < 0:
        return "月線下方", "-10% < 乖離 < 0"
    if gap <= 10:
        return "月線上方", "0 ≤ 乖離 ≤ 10%"
    return "遠高於月線", "乖離 > 10%"


def position_context(row: pd.Series, pass_count: int) -> dict:
    """
    Zone high/low context — independent from entry green light.
    Absolute rules only; no buy/sell advice.
    """
    pct60 = float(row["px_pct60"]) if "px_pct60" in row and pd.notna(row["px_pct60"]) else None
    pct120 = float(row["px_pct120"]) if "px_pct120" in row and pd.notna(row["px_pct120"]) else None
    gap = float(row["ma_gap_pct"]) if pd.notna(row.get("ma_gap_pct")) else None
    dist_hi = float(row["dist_high60_pct"]) if "dist_high60_pct" in row and pd.notna(row["dist_high60_pct"]) else None
    dist_lo = float(row["dist_low60_pct"]) if "dist_low60_pct" in row and pd.notna(row["dist_low60_pct"]) else None

    zone60, zone60_rule = classify_zone_percentile(pct60)
    zone120, zone120_rule = classify_zone_percentile(pct120)
    gap_band, gap_rule = classify_ma_gap_band(gap)

    # Primary zone uses 60d; 120d is secondary confirm
    primary = zone60
    if zone60 == "區段偏低" and zone120 == "區段偏低":
        primary = "區段偏低（短長窗一致）"
    elif zone60 == "區段偏高" and zone120 == "區段偏高":
        primary = "區段偏高（短長窗一致）"
    elif zone60.startswith("區段") and zone120.startswith("區段") and zone60 != zone120 and zone120 != "資料不足":
        primary = f"{zone60}（長窗{zone120.replace('區段', '')}）"

    # Structure lamp (entry) vs location — fixed dictionary, no soft language
    if pass_count == 3:
        struct = "進場綠燈（結構已確認）"
    elif pass_count == 2:
        struct = "進場黃燈（結構未確認）"
    else:
        struct = "進場紅燈（結構未確認）"

    lowish = "偏低" in primary
    highish = "偏高" in primary
    below_ma = gap is not None and gap < 0
    above_ma = gap is not None and gap >= 0

    if pass_count < 3 and lowish and below_ma:
        combo = "低檔＋未確認＝只作觀察錨點，不是進場參考"
    elif pass_count < 3 and highish:
        combo = "偏高＋未確認＝不具進場參考，也非低檔敘事"
    elif pass_count == 3 and highish:
        combo = "結構確認發生在區段偏高＝確認偏中後段，不是谷底訊號"
    elif pass_count == 3 and lowish:
        combo = "結構確認且區段仍偏低＝確認偏早段（少見，以分位為準）"
    elif pass_count == 3 and above_ma:
        combo = "結構確認＋月線上＝趨勢確認態，高低另看分位"
    elif pass_count < 3 and above_ma and not highish:
        combo = "月線附近但關數未齊＝尚未進入進場參考"
    else:
        combo = "結構與高低分列判讀：綠燈≠低點，低點≠綠燈"

    return {
        "pct60": pct60,
        "pct120": pct120,
        "zone60": zone60,
        "zone60_rule": zone60_rule,
        "zone120": zone120,
        "zone120_rule": zone120_rule,
        "primary_zone": primary,
        "gap": gap,
        "gap_band": gap_band,
        "gap_rule": gap_rule,
        "dist_high60_pct": dist_hi,
        "dist_low60_pct": dist_lo,
        "struct": struct,
        "combo": combo,
    }


def load_price_history(sid, start_date, end_date, token) -> tuple[pd.DataFrame | None, list[str]]:
    """Price and 20MA only. Used for the 0050 regime check, which must not require chips."""
    df_price = fetch_data("TaiwanStockPrice", sid, start_date, end_date, token)
    errors: list[str] = []
    err = _fetch_error(df_price)
    if err:
        errors.append(err)
    if df_price.empty or "close" not in df_price.columns or "date" not in df_price.columns:
        if not errors:
            errors.append(f"{sid} 無價格資料")
        return None, errors
    price = df_price.copy()
    price["date"] = pd.to_datetime(price["date"])
    price = price.sort_values("date").drop_duplicates("date")
    price["close"] = pd.to_numeric(price["close"], errors="coerce")
    price["20MA"] = price["close"].rolling(20).mean()
    usable = price.dropna(subset=["close", "20MA"]).copy()
    if usable.empty:
        errors.append(f"{sid} 價格不足以計算 20MA")
        return None, errors
    return usable, errors


def load_stock_bundle(sid, start_date, end_date, token) -> tuple[pd.DataFrame | None, list[str]]:
    errors: list[str] = []
    df_price = fetch_data("TaiwanStockPrice", sid, start_date, end_date, token)
    df_inst = fetch_data("TaiwanStockInstitutionalInvestorsBuySell", sid, start_date, end_date, token)
    df_margin = fetch_data("TaiwanStockMarginPurchaseShortSale", sid, start_date, end_date, token)
    for frame in (df_price, df_inst, df_margin):
        err = _fetch_error(frame)
        if err:
            errors.append(err)
    missing = []
    if df_price.empty:
        missing.append("價格")
    if df_inst.empty:
        missing.append("法人買賣")
    if df_margin.empty:
        missing.append("融資融券")
    if missing:
        if not errors:
            errors.append(f"{sid} 缺少{'、'.join(missing)}")
        return None, errors
    try:
        panel = build_panel(df_price, df_inst, df_margin)
    except Exception as exc:
        errors.append(f"{sid} 運算失敗：{exc}")
        return None, errors
    usable = panel.dropna(
        subset=["20MA", "5_Vol_MA", "margin_change", "foreign_net", "trust_net"]
    ).copy()
    if usable.empty:
        errors.append(f"{sid} 有效交易日不足（均線或籌碼欄位為空）")
        return None, errors
    return usable, errors


def disposition_status(sid, start_date, end_date, token, manual_flag=False):
    df = fetch_disposition(sid, start_date, end_date, token)
    api_hit = False
    period_end = None
    detail = ""
    ended = pd.DataFrame()
    if not df.empty and "period_start" in df.columns:
        df = df.copy()
        df["period_start"] = pd.to_datetime(df["period_start"], errors="coerce")
        df["period_end"] = pd.to_datetime(df["period_end"], errors="coerce")
        today = pd.Timestamp(datetime.today().date())
        active = df[(df["period_start"] <= today) & (df["period_end"] >= today)]
        if not active.empty:
            api_hit = True
            row = active.iloc[-1]
            period_end = row["period_end"]
            detail = f"API：處置中至 {period_end.strftime('%Y-%m-%d')}"
        ended = df.dropna(subset=["period_end"]).sort_values("period_end")

    active_now = bool(manual_flag or api_hit)
    source = []
    if manual_flag:
        source.append("手動標記")
    if api_hit:
        source.append("FinMind處置表")
    if not source:
        source.append("未偵測（免費方案可能無處置API）")
    return {
        "active": active_now,
        "api_hit": api_hit,
        "period_end": period_end,
        "detail": detail or "／".join(source),
        "history": ended,
    }


def date_range(lookback_years: int):
    end_date = datetime.today().strftime("%Y-%m-%d")
    start_date = (datetime.today() - timedelta(days=lookback_years * 365 + 60)).strftime("%Y-%m-%d")
    return start_date, end_date


# ----- positions -----
def _ensure_data_dir():
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _positions_text(positions: list[dict]) -> str:
    return json.dumps({"positions": positions}, ensure_ascii=False, indent=2) + "\n"


def _read_positions_local() -> list[dict]:
    _ensure_data_dir()
    if not POSITIONS_PATH.exists():
        return []
    try:
        raw = json.loads(POSITIONS_PATH.read_text(encoding="utf-8"))
        items = raw.get("positions", [])
        return items if isinstance(items, list) else []
    except Exception:
        return []


def _write_positions_local(positions: list[dict]):
    _ensure_data_dir()
    POSITIONS_PATH.write_text(_positions_text(positions), encoding="utf-8")


def _position_stamp(row: dict) -> str:
    return str(row.get("updated_at") or row.get("closed_at") or row.get("created_at") or "")


def _merge_positions(local: list[dict], remote: list[dict]) -> list[dict]:
    """Union by id. A newer local stamp wins so a failed remote write is not dropped."""
    merged: dict[str, dict] = {}
    order: list[str] = []
    for source in (remote, local):
        for row in source:
            pid = str(row.get("id") or "")
            if not pid:
                continue
            if pid not in merged:
                order.append(pid)
                merged[pid] = row
                continue
            if _position_stamp(row) > _position_stamp(merged[pid]):
                merged[pid] = row
    return [merged[i] for i in order]


def load_positions(cfg: dict | None = None, *, sync_remote: bool = True) -> tuple[list[dict], str]:
    """
    Positions follow the watchlist: GitHub persistent-data is the source of truth,
    local data/positions.json is only a cache. Returns (positions, warning).
    """
    local = _read_positions_local()
    if not sync_remote:
        return local, ""
    status, text, detail = fetch_github_text(POSITIONS_GITHUB_PATH, cfg)
    if status == "error":
        extra = f"：{detail}" if detail else ""
        return local, f"讀取遠端持倉失敗，改用本機快取{extra}"
    if status == "missing":
        if local:
            ok, info = push_github_text(
                POSITIONS_GITHUB_PATH,
                _positions_text(local),
                "chore: persist positions",
                cfg,
            )
            if ok:
                return local, ""
            return local, f"遠端尚無持倉檔，本機有資料但尚未永久化：{info}"
        return [], ""
    try:
        raw = json.loads(text or "")
        remote = raw.get("positions", [])
        if not isinstance(remote, list):
            remote = []
    except Exception:
        return local, "遠端持倉格式錯誤，改用本機快取"
    merged = _merge_positions(local, remote)
    _write_positions_local(merged)
    remote_key = json.dumps(remote, ensure_ascii=False, sort_keys=True)
    merged_key = json.dumps(merged, ensure_ascii=False, sort_keys=True)
    if merged_key != remote_key:
        ok, info = push_github_text(
            POSITIONS_GITHUB_PATH,
            _positions_text(merged),
            "chore: persist positions",
            cfg,
        )
        if not ok:
            return merged, f"持倉已與本機合併，但尚未永久化：{info}"
    return merged, ""


def save_positions(positions: list[dict], cfg: dict | None = None) -> tuple[bool, str]:
    _write_positions_local(positions)
    ok, info = push_github_text(
        POSITIONS_GITHUB_PATH,
        _positions_text(positions),
        "chore: persist positions",
        cfg,
    )
    if ok:
        return True, f"已永久儲存 {len(positions)} 筆持倉（{info}）"
    return False, (
        f"本機已暫存 {len(positions)} 筆持倉，但尚未永久化：{info}。"
        "請在 Streamlit secrets / 環境變數加入 GITHUB_TOKEN（repo Contents 寫入權限）。"
    )


def add_position(record: dict, cfg: dict | None = None) -> tuple[dict, bool, str]:
    positions, _msg = load_positions(cfg)
    record = dict(record)
    record.setdefault("id", str(uuid.uuid4())[:8])
    now = datetime.now().isoformat(timespec="seconds")
    record.setdefault("created_at", now)
    record["updated_at"] = now
    record.setdefault("status", "open")
    positions.append(record)
    ok, info = save_positions(positions, cfg)
    return record, ok, info


def close_position(
    pos_id: str,
    exit_price: float | None = None,
    note: str = "",
    cfg: dict | None = None,
) -> tuple[bool, str]:
    positions, _msg = load_positions(cfg)
    now = datetime.now().isoformat(timespec="seconds")
    for p in positions:
        if p.get("id") == pos_id:
            p["status"] = "closed"
            p["closed_at"] = now
            p["updated_at"] = now
            if exit_price is not None:
                p["exit_price"] = exit_price
                ep = float(p.get("entry_price") or 0)
                if ep:
                    p["realized_ret_pct"] = (exit_price / ep - 1) * 100
            if note:
                p["close_note"] = note
    return save_positions(positions, cfg)


def snapshot_from_row(stock_id: str, row: pd.Series, entry_price: float, lots: float, notes: str, factors: list[str]):
    return {
        "stock_id": stock_id,
        "entry_date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
        "entry_price": float(entry_price),
        "lots": float(lots),
        "shares": float(lots) * 1000,
        "notes": notes,
        "factors": factors,
        "entry_gates": {
            "g1": bool(row["gate1"] == 1),
            "g2": bool(row["gate2"] == 1),
            "g3": bool(row["gate3"] == 1),
            "pass_count": int(row["pass_count"]),
            "brewing": bool(row["brewing"] == 1),
            "x_pass": int(row["x_pass"]),
        },
        "ma_gap_pct": float(row["ma_gap_pct"]) if pd.notna(row["ma_gap_pct"]) else None,
        "vol_ratio": float(row["vol_ratio"]) if pd.notna(row["vol_ratio"]) else None,
    }


# ----- peer historical paths -----
def _gate_flag(value) -> float:
    try:
        return 1.0 if float(value) == 1.0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def find_peer_indices(
    hist: pd.DataFrame,
    pass_count: int,
    ma_gap_pct: float,
    gap_tol: float = 8.0,
    exclude_date=None,
    gate1: float | None = None,
    gate2: float | None = None,
    gate3: float | None = None,
) -> np.ndarray:
    """Same gate set (G1/G2/G3 each equal) plus MA-gap tolerance.

    Matching only the number of gates passed treats G1+G2, G1+G3 and G2+G3 as
    the same state. Pass gate1/gate2/gate3 to require the same three-gate set.
    When any gate is omitted, fall back to pass_count (looser, for notices only).
    """
    if gate1 is not None and gate2 is not None and gate3 is not None:
        mask = (
            (hist["gate1"] == _gate_flag(gate1))
            & (hist["gate2"] == _gate_flag(gate2))
            & (hist["gate3"] == _gate_flag(gate3))
        )
    else:
        mask = hist["pass_count"] == pass_count
    if ma_gap_pct is not None and not (isinstance(ma_gap_pct, float) and np.isnan(ma_gap_pct)):
        mask = mask & ((hist["ma_gap_pct"] - ma_gap_pct).abs() <= gap_tol)
    if exclude_date is not None:
        mask = mask & (hist["date"] != pd.Timestamp(exclude_date))
    return np.flatnonzero(mask.to_numpy())


def dedupe_clustered_triggers(peer_idx: np.ndarray) -> np.ndarray:
    """Collapse consecutive qualifying bars into one event.

    Overlapping forward windows from a multi-day streak are the same episode.
    The event date is the first bar of each run.
    """
    if peer_idx is None or len(peer_idx) == 0:
        return np.array([], dtype=int)
    ordered = np.unique(np.sort(np.asarray(peer_idx, dtype=int)))
    keep = [int(ordered[0])]
    previous = int(ordered[0])
    for raw in ordered[1:]:
        current = int(raw)
        if current > previous + 1:
            keep.append(current)
        previous = current
    return np.asarray(keep, dtype=int)


def peer_forward_paths(hist: pd.DataFrame, peer_idx: np.ndarray, horizon: int = 20) -> pd.DataFrame:
    """Long dataframe of forward returns from each event close.

    Paths stop at the last available bar. They do not repeat the last return
    out to `horizon`; horizon stats must drop those incomplete windows.
    """
    closes = hist["close"].to_numpy(dtype=float)
    rows = []
    for j, raw_i in enumerate(peer_idx):
        i = int(raw_i)
        if i < 0 or i >= len(closes):
            continue
        base = closes[i]
        if not np.isfinite(base) or base == 0:
            continue
        max_h = len(closes) - 1 - i
        h = min(int(horizon), max_h)
        for d in range(0, h + 1):
            px = closes[i + d]
            if not np.isfinite(px):
                continue
            rows.append(
                {
                    "peer_id": j,
                    "day": d,
                    "ret_pct": (px / base - 1) * 100,
                }
            )
    return pd.DataFrame(rows)


def summarize_peer_paths(path_df: pd.DataFrame) -> pd.DataFrame:
    if path_df.empty:
        return pd.DataFrame(columns=["day", "p25", "median", "p75", "count"])
    g = path_df.groupby("day")["ret_pct"]
    out = pd.DataFrame(
        {
            "day": g.median().index,
            "median": g.median().values,
            "p25": g.quantile(0.25).values,
            "p75": g.quantile(0.75).values,
            "count": g.count().values,
        }
    )
    return out


def actual_path_from_entry(hist: pd.DataFrame, entry_date: str, entry_price: float, horizon: int = 20) -> pd.DataFrame:
    """Mark-to-market path of an actual position vs entry_price."""
    ed = pd.Timestamp(entry_date)
    sub = hist[hist["date"] >= ed].head(horizon + 1).copy()
    if sub.empty:
        return pd.DataFrame(columns=["day", "ret_pct"])
    sub = sub.reset_index(drop=True)
    sub["day"] = np.arange(len(sub))
    sub["ret_pct"] = (sub["close"] / float(entry_price) - 1) * 100
    return sub[["day", "ret_pct", "date", "close"]]


def peer_stats_at_horizon(path_df: pd.DataFrame, horizon: int) -> dict:
    """Statistics at exactly `horizon` trading days.

    A peer that has not finished N days is counted in n_incomplete and is not
    given a substitute return from its last bar.
    """
    empty = {
        "n": 0,
        "n_incomplete": 0,
        "up_rate": None,
        "avg": None,
        "median": None,
        "down_rate": None,
    }
    if path_df is None or path_df.empty:
        return empty
    peers = int(path_df["peer_id"].nunique())
    exact = path_df[path_df["day"] == horizon].drop_duplicates("peer_id")
    rets = exact["ret_pct"]
    n = int(len(rets))
    return {
        "n": n,
        "n_incomplete": int(peers - n),
        "up_rate": float((rets > 0).mean()) if n else None,
        "avg": float(rets.mean()) if n else None,
        "median": float(rets.median()) if n else None,
        "down_rate": float((rets < 0).mean()) if n else None,
    }


def peer_trigger_events(
    hist: pd.DataFrame,
    peer_idx: np.ndarray,
    horizons: tuple[int, ...] = (5, 10, 20),
) -> pd.DataFrame:
    """
    每個同條件觸發日的當下數值 + 後續漲跌報酬。
    用於「路徑上看到被觸發的值，並推敲之後漲跌」。
    """
    closes = hist["close"].to_numpy()
    rows = []
    for i in peer_idx:
        if i < 0 or i >= len(hist):
            continue
        row = hist.iloc[i]
        base = float(row["close"])
        if base == 0 or np.isnan(base):
            continue
        item = {
            "觸發日": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            "觸發收盤": round(base, 2),
            "關數": int(row["pass_count"]),
            "G1": "✅" if row["gate1"] == 1 else "❌",
            "G2": "✅" if row["gate2"] == 1 else "❌",
            "G3": "✅" if row["gate3"] == 1 else "❌",
            "乖離%": round(float(row["ma_gap_pct"]), 2) if pd.notna(row["ma_gap_pct"]) else None,
            "量比": round(float(row["vol_ratio"]), 2) if pd.notna(row["vol_ratio"]) else None,
            "醞釀": "Y" if int(row["brewing"]) == 1 else "",
        }
        for h in horizons:
            j = i + h
            if j < len(closes) and not np.isnan(closes[j]):
                ret = (float(closes[j]) / base - 1) * 100
                item[f"後{h}日%"] = round(ret, 2)
            else:
                item[f"後{h}日%"] = None
        # 方向只看第一個要求的天期。尚未走完不拿較短報酬充數。
        dir_ret = item.get(f"後{horizons[0]}日%")
        if dir_ret is None:
            item["方向"] = "未完"
        elif dir_ret > 0:
            item["方向"] = "漲"
        elif dir_ret < 0:
            item["方向"] = "跌"
        else:
            item["方向"] = "平"
        rows.append(item)
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("觸發日", ascending=False)
    return out.reset_index(drop=True)


def round_trip_return_pct(entry_price: float, exit_price: float) -> float:
    """Percent return after 0.1425% commission each side and 0.3% sell tax."""
    cost = float(entry_price) * (1.0 + FEE_RATE)
    proceeds = float(exit_price) * (1.0 - FEE_RATE - SELL_TAX_RATE)
    if cost == 0:
        return 0.0
    return (proceeds / cost - 1.0) * 100.0


def max_drawdown_pct(equity: list[float] | np.ndarray) -> float:
    arr = np.asarray(list(equity), dtype=float)
    if arr.size == 0:
        return 0.0
    peak = np.maximum.accumulate(arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        drawdown = np.where(peak > 0, arr / peak - 1.0, 0.0)
    return float(np.nanmin(drawdown) * 100.0)


def _buy_and_hold_equity(closes: np.ndarray) -> tuple[list[float], float]:
    finite = [(i, float(c)) for i, c in enumerate(closes) if np.isfinite(c) and c > 0]
    if not finite:
        return [], 0.0
    first_i, first = finite[0]
    last_i, last = finite[-1]
    shares = 1.0 / (first * (1.0 + FEE_RATE))
    equity: list[float] = []
    for i, raw in enumerate(closes):
        price = float(raw)
        if not np.isfinite(price) or price <= 0:
            equity.append(equity[-1] if equity else 1.0)
            continue
        if i < first_i:
            equity.append(1.0)
        elif i == last_i:
            equity.append(shares * price * (1.0 - FEE_RATE - SELL_TAX_RATE))
        else:
            equity.append(shares * price)
    total = (equity[-1] - 1.0) * 100.0 if equity else 0.0
    return equity, float(total)


def event_backtest(hist: pd.DataFrame) -> dict:
    """Event backtest: enter when the green light turns on, exit on the exit red light.

    Costs are 0.1425% each side and 0.3% securities transaction tax on the sell.
    Gate thresholds are unchanged. Win rate and average return use signal exits
    only. A still-open trade is force-settled on the last bar for total return
    and drawdown, and is reported separately.
    """
    empty_equity: list[float] = []
    result = {
        "n_trades": 0,
        "n_force_settled": 0,
        "win_rate": None,
        "avg_return_pct": None,
        "total_return_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "bh_total_return_pct": 0.0,
        "bh_max_drawdown_pct": 0.0,
        "open_settled": False,
        "trades": [],
        "equity": empty_equity,
        "bh_equity": empty_equity,
        "dates": [],
    }
    if hist is None or hist.empty or "close" not in hist.columns:
        return result

    closes = pd.to_numeric(hist["close"], errors="coerce").to_numpy(dtype=float)
    n = len(closes)
    green = (
        hist["green"].fillna(0).to_numpy().astype(int)
        if "green" in hist.columns
        else np.zeros(n, dtype=int)
    )
    exit_red = (
        hist["exit_red"].fillna(0).to_numpy().astype(int)
        if "exit_red" in hist.columns
        else np.zeros(n, dtype=int)
    )
    if "date" in hist.columns:
        dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in hist["date"]]
    else:
        dates = [str(i) for i in range(n)]

    cash = 1.0
    shares = 0.0
    entry_i: int | None = None
    equity: list[float] = []
    trades: list[dict] = []

    def _trade(entry_idx: int, exit_idx: int, signal_exit: bool) -> dict:
        entry_px = float(closes[entry_idx])
        exit_px = float(closes[exit_idx])
        return {
            "entry_date": dates[entry_idx],
            "exit_date": dates[exit_idx],
            "entry_price": entry_px,
            "exit_price": exit_px,
            "ret_pct": round_trip_return_pct(entry_px, exit_px),
            "signal_exit": signal_exit,
        }

    for i, raw in enumerate(closes):
        price = float(raw)
        prev_green = int(green[i - 1]) if i else 0
        green_edge = int(green[i]) == 1 and prev_green != 1
        if np.isfinite(price) and price > 0 and shares == 0 and green_edge and int(exit_red[i]) != 1:
            shares = cash / (price * (1.0 + FEE_RATE))
            cash = 0.0
            entry_i = i
        elif np.isfinite(price) and price > 0 and shares > 0 and int(exit_red[i]) == 1 and entry_i is not None:
            cash = shares * price * (1.0 - FEE_RATE - SELL_TAX_RATE)
            trades.append(_trade(entry_i, i, True))
            shares = 0.0
            entry_i = None
        if shares == 0:
            equity.append(cash)
        elif np.isfinite(price) and price > 0:
            equity.append(shares * price)
        else:
            equity.append(equity[-1] if equity else cash)

    open_settled = False
    if shares > 0 and entry_i is not None:
        last = n - 1
        last_px = float(closes[last])
        if not np.isfinite(last_px) or last_px <= 0:
            for j in range(n - 1, -1, -1):
                if np.isfinite(closes[j]) and closes[j] > 0:
                    last = j
                    last_px = float(closes[j])
                    break
        if np.isfinite(last_px) and last_px > 0:
            cash = shares * last_px * (1.0 - FEE_RATE - SELL_TAX_RATE)
            trades.append(_trade(entry_i, last, False))
            shares = 0.0
            equity[-1] = cash
            open_settled = True

    signal = [row for row in trades if row["signal_exit"]]
    n_signal = len(signal)
    wins = sum(1 for row in signal if row["ret_pct"] > 0)
    avg = float(np.mean([row["ret_pct"] for row in signal])) if n_signal else None
    bh_equity, bh_total = _buy_and_hold_equity(closes)
    result.update(
        {
            "n_trades": n_signal,
            "n_force_settled": 1 if open_settled else 0,
            "win_rate": (wins / n_signal) if n_signal else None,
            "avg_return_pct": avg,
            "total_return_pct": float((equity[-1] - 1.0) * 100.0) if equity else 0.0,
            "max_drawdown_pct": max_drawdown_pct(equity),
            "bh_total_return_pct": bh_total,
            "bh_max_drawdown_pct": max_drawdown_pct(bh_equity),
            "open_settled": open_settled,
            "trades": trades,
            "equity": equity,
            "bh_equity": bh_equity,
            "dates": dates,
        }
    )
    return result


# ----- alerts / notify -----
def summarize_alert(sid: str, latest: pd.Series, market_weak: bool, disp_active: bool) -> dict:
    pc = int(latest["pass_count"])
    xp = int(latest["x_pass"])
    raw_green = pc == 3
    observe = raw_green and (disp_active or market_weak)
    if observe:
        entry = "僅觀察"
    elif pc == 3:
        entry = "綠燈"
    elif pc == 2:
        entry = "黃燈"
    else:
        entry = "紅燈"
    if xp == 3:
        exit_l = "離場紅"
    elif xp == 2:
        exit_l = "離場黃"
    else:
        exit_l = "離場OK"
    return {
        "stock_id": sid,
        "date": pd.Timestamp(latest["date"]).strftime("%Y-%m-%d"),
        "close": float(latest["close"]),
        "entry": entry,
        "exit": exit_l,
        "pass_count": pc,
        "x_pass": xp,
        "brewing": bool(latest["brewing"] == 1),
        "ma_gap_pct": float(latest["ma_gap_pct"]) if pd.notna(latest["ma_gap_pct"]) else None,
        "vol_ratio": float(latest["vol_ratio"]) if pd.notna(latest["vol_ratio"]) else None,
        "disp_active": disp_active,
        "market_weak": market_weak,
    }


def _data_date_line(items: list[dict]) -> str:
    dates: list[str] = []
    for item in items:
        day = item.get("date")
        if day and str(day) not in dates:
            dates.append(str(day))
    if len(dates) == 1:
        return f"資料日：{dates[0]}（FinMind 最近已公告交易日，非盤中即時報價）"
    if not dates:
        return "資料日：—（FinMind 日資料，非即時報價）"
    return "資料日：各檔不同（見下列；FinMind 日資料，非盤中即時報價）"


def _alert_detail_lines(items: list[dict]) -> list[str]:
    lines = []
    for a in items:
        brew = "｜醞釀" if a.get("brewing") else ""
        disp = "｜處置中" if a.get("disp_active") else ""
        mkt = "｜大盤弱" if a.get("market_weak") else ""
        err = f"｜{a['error']}" if a.get("error") else ""
        close_s = fmt_num(a.get("close")) if a.get("close") is not None else "—"
        lines.append(
            f"{a['stock_id']}｜資料日{a.get('date') or '—'}｜收{close_s}｜進場{a['entry']}({a['pass_count']}/3)"
            f"｜{a['exit']}({a['x_pass']}/3)｜乖離{fmt_num(a.get('ma_gap_pct'))}%"
            f"｜量比{fmt_num(a.get('vol_ratio'))}{brew}{disp}{mkt}{err}"
        )
    return lines


def format_alert_message(
    items: list[dict],
    title: str = "Quant_Agent 定時監測",
    app_url: str = "",
) -> str:
    lines = [
        f"【{title}】推播時間 {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        _data_date_line(items),
        "",
    ]
    lines.extend(_alert_detail_lines(items))
    lines.append("")
    if app_url:
        # 純文字通道（Telegram 等）仍需網址；Gmail 另走 HTML 短連結文字
        lines.append(f"觀看完整數據：{app_url}")
    return "\n".join(lines)


def format_alert_html(
    items: list[dict],
    title: str = "Quant_Agent 定時監測",
    app_url: str = "",
) -> str:
    """Gmail HTML：只顯示可點的『觀看完整數據』，不露出長網址。"""
    lines = [
        f"【{title}】推播時間 {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        _data_date_line(items),
        "",
    ]
    lines.extend(_alert_detail_lines(items))
    body = _html_escape("\n".join(lines))
    parts = [
        f"<div style='font-family:Arial,sans-serif;font-size:14px;line-height:1.5'>"
        f"<pre style='font-family:Consolas,monospace;white-space:pre-wrap;margin:0 0 16px 0'>{body}</pre>"
    ]
    if app_url:
        parts.append(
            f"<p style='margin:0'>"
            f"<a href=\"{_html_escape(app_url)}\" "
            f"style=\"color:#1a73e8;font-size:16px;font-weight:700;text-decoration:underline\">"
            f"觀看完整數據</a></p>"
        )
    else:
        parts.append("<p style='color:#c5221f'>尚未設定 APP_URL</p>")
    parts.append("</div>")
    return "".join(parts)


def _html_escape(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def send_telegram(token: str, chat_id: str, text: str) -> tuple[bool, str]:
    if not token or not chat_id:
        return False, "缺少 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID"
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(url, json={"chat_id": chat_id, "text": text}, timeout=30)
        if r.ok:
            return True, "telegram ok"
        return False, r.text[:300]
    except Exception as e:
        return False, str(e)


def send_discord(webhook: str, text: str) -> tuple[bool, str]:
    if not webhook:
        return False, "缺少 DISCORD_WEBHOOK_URL"
    try:
        r = requests.post(webhook, json={"content": text[:1900]}, timeout=30)
        if r.ok or r.status_code == 204:
            return True, "discord ok"
        return False, r.text[:300]
    except Exception as e:
        return False, str(e)


def send_gmail(
    user: str,
    app_password: str,
    to_addr: str,
    text: str,
    subject: str = "Quant_Agent 定時監測",
    html: str | None = None,
) -> tuple[bool, str]:
    """Gmail SMTP。須使用「應用程式密碼」，不可用一般登入密碼。"""
    import smtplib
    from email.mime.multipart import MIMEMultipart
    from email.mime.text import MIMEText

    if not user or not app_password or not to_addr:
        return False, "缺少 GMAIL_USER / GMAIL_APP_PASSWORD / GMAIL_TO"
    app_password = app_password.replace(" ", "")
    if html:
        msg = MIMEMultipart("alternative")
        msg.attach(MIMEText(text, "plain", "utf-8"))
        msg.attach(MIMEText(html, "html", "utf-8"))
    else:
        msg = MIMEText(text, _charset="utf-8")
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = to_addr
    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
            server.starttls()
            server.login(user, app_password)
            server.sendmail(user, [to_addr], msg.as_string())
        return True, "gmail ok"
    except Exception as e:
        return False, str(e)


def _read_notify_local() -> dict:
    _ensure_data_dir()
    if not STATE_PATH.exists():
        return {}
    try:
        raw = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _write_notify_local(state: dict):
    _ensure_data_dir()
    STATE_PATH.write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _notify_text(state: dict) -> str:
    return json.dumps(state, ensure_ascii=False, indent=2) + "\n"


def load_notify_state(cfg: dict | None = None) -> dict:
    """Dedupe state lives on persistent-data so Actions cache eviction cannot replay a push."""
    local = _read_notify_local()
    status, text, _sha = fetch_github_text(NOTIFY_STATE_GITHUB_PATH, cfg)
    if status == "ok" and text:
        try:
            remote = json.loads(text)
        except Exception:
            remote = None
        if isinstance(remote, dict):
            local_stamp = str(local.get("saved_at") or "")
            remote_stamp = str(remote.get("saved_at") or "")
            if local_stamp > remote_stamp:
                push_github_text(
                    NOTIFY_STATE_GITHUB_PATH,
                    _notify_text(local),
                    "chore: persist notify state",
                    cfg,
                )
                return local
            _write_notify_local(remote)
            return remote
    if status == "missing" and local:
        push_github_text(
            NOTIFY_STATE_GITHUB_PATH,
            _notify_text(local),
            "chore: persist notify state",
            cfg,
        )
    return local


def save_notify_state(state: dict, cfg: dict | None = None) -> tuple[bool, str]:
    payload = dict(state)
    payload["saved_at"] = datetime.now().isoformat(timespec="seconds")
    _write_notify_local(payload)
    return push_github_text(
        NOTIFY_STATE_GITHUB_PATH,
        _notify_text(payload),
        "chore: persist notify state",
        cfg,
    )


def parse_watchlist(text: str) -> list[str]:
    codes = []
    for line in text.replace("\ufeff", "").replace(",", "\n").splitlines():
        code = line.strip().lstrip("\ufeff")
        if code and not code.startswith("#") and code not in codes:
            codes.append(code)
    return codes


def _read_secrets_map() -> dict[str, str]:
    secrets = ROOT / ".streamlit" / "secrets.toml"
    out: dict[str, str] = {}
    if not secrets.exists():
        return out
    for line in secrets.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def load_github_config(overrides: dict | None = None) -> dict:
    secrets = _read_secrets_map()
    cfg = {
        "token": os.environ.get("GITHUB_TOKEN", "") or secrets.get("GITHUB_TOKEN", ""),
        "repo": os.environ.get("GITHUB_REPO", "")
        or secrets.get("GITHUB_REPO", "")
        or DEFAULT_GITHUB_REPO,
        "branch": os.environ.get("WATCHLIST_BRANCH", "")
        or secrets.get("WATCHLIST_BRANCH", "")
        or WATCHLIST_GITHUB_BRANCH,
        "path": os.environ.get("WATCHLIST_PATH", "")
        or secrets.get("WATCHLIST_GITHUB_PATH", "")
        or WATCHLIST_GITHUB_PATH,
    }
    if overrides:
        for key, value in overrides.items():
            if value:
                cfg[key] = value
    return cfg


def _github_headers(token: str) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _github_repo_branch(cfg: dict | None) -> tuple[str, str, str]:
    resolved = load_github_config(cfg)
    repo = resolved.get("repo") or DEFAULT_GITHUB_REPO
    branch = resolved.get("branch") or WATCHLIST_GITHUB_BRANCH
    token = resolved.get("token") or ""
    return repo, branch, token


def fetch_github_text(path: str, cfg: dict | None = None) -> tuple[str, str | None, str | None]:
    """Return (status, text, sha). status is ok, missing, or error.

    `path` is explicit so positions and notify state do not reuse the watchlist path.
    """
    repo, branch, token = _github_repo_branch(cfg)
    headers = _github_headers(token)
    api = f"https://api.github.com/repos/{repo}/contents/{path}"
    try:
        resp = requests.get(api, headers=headers, params={"ref": branch}, timeout=30)
    except Exception as exc:
        return "error", None, f"連線失敗：{exc}"
    if resp.status_code == 200:
        try:
            payload = resp.json()
            raw = base64.b64decode(payload.get("content", "")).decode("utf-8")
            return "ok", raw, payload.get("sha")
        except Exception as exc:
            return "error", None, f"內容解析失敗：{exc}"
    if resp.status_code == 404:
        raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"
        try:
            raw_resp = requests.get(raw_url, headers=headers, timeout=30)
        except Exception:
            return "missing", None, None
        if raw_resp.status_code == 200 and raw_resp.text.strip():
            return "ok", raw_resp.text, None
        return "missing", None, None
    return "error", None, f"HTTP {resp.status_code}: {resp.text[:240]}"


def push_github_text(path: str, text: str, message: str, cfg: dict | None = None) -> tuple[bool, str]:
    repo, branch, token = _github_repo_branch(cfg)
    if not token:
        return False, "缺少 GITHUB_TOKEN，無法永久寫入"
    headers = _github_headers(token)
    api = f"https://api.github.com/repos/{repo}/contents/{path}"
    sha = None
    try:
        existing = requests.get(api, headers=headers, params={"ref": branch}, timeout=30)
        if existing.status_code == 200:
            sha = existing.json().get("sha")
    except Exception as exc:
        return False, f"讀取遠端檔案失敗：{exc}"
    content = base64.b64encode(text.encode("utf-8")).decode("ascii")
    payload = {"message": message, "content": content, "branch": branch}
    if sha:
        payload["sha"] = sha
    try:
        resp = requests.put(api, headers=headers, json=payload, timeout=30)
        if resp.status_code in (200, 201):
            return True, f"已永久寫入 {repo}@{branch}:{path}"
        return False, f"GitHub 寫入失敗 HTTP {resp.status_code}: {resp.text[:240]}"
    except Exception as exc:
        return False, f"GitHub 寫入例外：{exc}"


def _watchlist_text(codes: list[str]) -> str:
    normalized = parse_watchlist("\n".join(codes))
    return "\n".join(normalized) + ("\n" if normalized else "")


def save_watchlist_file(codes: list[str]):
    """Local cache only. Streamlit Cloud disk is ephemeral — use save_watchlist_durable."""
    _ensure_data_dir()
    WATCHLIST_PATH.write_text(_watchlist_text(codes), encoding="utf-8")


def load_watchlist_file() -> list[str]:
    """Compatibility wrapper: durable load (GitHub SSOT → local → default)."""
    return load_watchlist_durable()


def fetch_watchlist_from_github(cfg: dict | None = None) -> list[str]:
    cfg = cfg or load_github_config()
    repo = cfg.get("repo") or DEFAULT_GITHUB_REPO
    branch = cfg.get("branch") or WATCHLIST_GITHUB_BRANCH
    path = cfg.get("path") or WATCHLIST_GITHUB_PATH
    token = cfg.get("token") or ""
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    # Prefer Contents API (works for public repos without token; private needs token).
    api = f"https://api.github.com/repos/{repo}/contents/{path}"
    try:
        resp = requests.get(api, headers=headers, params={"ref": branch}, timeout=30)
        if resp.status_code == 200:
            payload = resp.json()
            raw = base64.b64decode(payload.get("content", "")).decode("utf-8")
            codes = parse_watchlist(raw)
            if codes:
                return codes
    except Exception:
        pass

    raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{path}"
    try:
        resp = requests.get(raw_url, headers=headers, timeout=30)
        if resp.status_code == 200 and resp.text.strip():
            return parse_watchlist(resp.text)
    except Exception:
        pass
    return []


def push_watchlist_to_github(codes: list[str], cfg: dict | None = None) -> tuple[bool, str]:
    cfg = cfg or load_github_config()
    token = cfg.get("token") or ""
    if not token:
        return False, "缺少 GITHUB_TOKEN，無法永久寫入"
    repo = cfg.get("repo") or DEFAULT_GITHUB_REPO
    branch = cfg.get("branch") or WATCHLIST_GITHUB_BRANCH
    path = cfg.get("path") or WATCHLIST_GITHUB_PATH
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    api = f"https://api.github.com/repos/{repo}/contents/{path}"
    sha = None
    try:
        existing = requests.get(api, headers=headers, params={"ref": branch}, timeout=30)
        if existing.status_code == 200:
            sha = existing.json().get("sha")
        elif existing.status_code not in (404, 200):
            # Branch may not exist yet; continue and let PUT create via branch param.
            pass
    except Exception as exc:
        return False, f"讀取遠端清單失敗：{exc}"

    content = base64.b64encode(_watchlist_text(codes).encode("utf-8")).decode("ascii")
    payload = {
        "message": "chore: persist watchlist",
        "content": content,
        "branch": branch,
    }
    if sha:
        payload["sha"] = sha
    try:
        resp = requests.put(api, headers=headers, json=payload, timeout=30)
        if resp.status_code in (200, 201):
            return True, f"已永久寫入 {repo}@{branch}"
        return False, f"GitHub 寫入失敗 HTTP {resp.status_code}: {resp.text[:240]}"
    except Exception as exc:
        return False, f"GitHub 寫入例外：{exc}"


def load_watchlist_durable(cfg: dict | None = None) -> list[str]:
    """
    Permanent source of truth:
    1) GitHub persistent-data branch (survives Streamlit Cloud restarts)
    2) local data/watchlist.txt (local/dev cache)
    3) default 6217
    """
    cfg = cfg or load_github_config()
    remote = fetch_watchlist_from_github(cfg)
    if remote:
        save_watchlist_file(remote)  # refresh local cache
        return remote

    _ensure_data_dir()
    if WATCHLIST_PATH.exists():
        local = parse_watchlist(WATCHLIST_PATH.read_text(encoding="utf-8"))
        if local:
            return local

    save_watchlist_file(DEFAULT_WATCHLIST)
    return list(DEFAULT_WATCHLIST)


def save_watchlist_durable(codes: list[str], cfg: dict | None = None) -> tuple[bool, str]:
    """Save local cache + durable GitHub copy. Permanent until user removes codes."""
    normalized = parse_watchlist("\n".join(codes))
    if not normalized:
        normalized = list(DEFAULT_WATCHLIST)
    save_watchlist_file(normalized)
    ok, info = push_watchlist_to_github(normalized, cfg=cfg)
    if ok:
        return True, f"已永久儲存 {len(normalized)} 檔（{info}）"
    # Local-only fallback: warn clearly so Cloud overnight loss is visible.
    return False, (
        f"本機已暫存 {len(normalized)} 檔，但尚未永久化：{info}。"
        "請在 Streamlit secrets / 環境變數加入 GITHUB_TOKEN（repo Contents 寫入權限）。"
    )


def _as_taipei(now: datetime | None) -> datetime:
    try:
        from zoneinfo import ZoneInfo

        tz = ZoneInfo("Asia/Taipei")
    except Exception:
        tz = None
    if now is None:
        return datetime.now(tz) if tz else datetime.now()
    if tz is None:
        return now
    if now.tzinfo is None:
        return now.replace(tzinfo=tz)
    return now.astimezone(tz)


def fetch_tw_trading_dates(start: str, end: str, token: str) -> set[str] | None:
    """FinMind TaiwanStockTradingDate. None means the lookup failed (use the local calendar)."""
    if not token:
        return None
    key = (start, end)
    cached = _TRADING_DATE_CACHE.get(key)
    if cached is not None:
        return cached
    df = fetch_data("TaiwanStockTradingDate", "", start, end, token)
    if _fetch_error(df):
        return None
    if df.empty or "date" not in df.columns:
        dates: set[str] = set()
    else:
        parsed = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        dates = {day for day in parsed.tolist() if isinstance(day, str) and day != "NaT"}
    _TRADING_DATE_CACHE[key] = dates
    return dates


def explain_tw_trading_day(now: datetime | None = None, token: str | None = None) -> tuple[bool, str]:
    """Weekends, TWSE holidays, and — when a token is present — FinMind's trading calendar.

    A successful FinMind reply wins over the built-in list. A failed reply falls
    back to that list so a holiday is still skipped when the API is down.
    """
    local = _as_taipei(now)
    if local.weekday() >= 5:
        return False, "週末"
    day = local.strftime("%Y-%m-%d")
    if token:
        dates = fetch_tw_trading_dates(day, day, token)
        if dates is not None:
            if day in dates:
                return True, "交易日（FinMind 交易日曆）"
            return False, "休市（FinMind 交易日曆）"
    if day in TW_MARKET_HOLIDAYS:
        return False, "休市（內建台股行事曆）"
    return True, "交易日（內建台股行事曆）"


def is_tw_trading_day(now: datetime | None = None, token: str | None = None) -> bool:
    ok, _why = explain_tw_trading_day(now, token=token)
    return ok


def explain_tw_market_session(now: datetime | None = None, token: str | None = None) -> tuple[bool, str]:
    """台股一般交易：交易日 09:00–13:30（Asia/Taipei）。休市日不計。"""
    local = _as_taipei(now)
    is_open, why = explain_tw_trading_day(local, token=token)
    if not is_open:
        return False, f"非台股交易日（{why}）"
    minutes = local.hour * 60 + local.minute
    if (9 * 60) <= minutes <= (13 * 60 + 30):
        return True, "盤中"
    return False, "非台股盤中時段（交易日 09:00–13:30 台北）"


def is_tw_market_session(now: datetime | None = None, token: str | None = None) -> bool:
    ok, _why = explain_tw_market_session(now, token=token)
    return ok


def is_trigger_alert(alert: dict) -> bool:
    """設定值觸發：進場綠／黃／僅觀察、離場黃／紅、醞釀中。"""
    if alert.get("entry") in ("綠燈", "黃燈", "僅觀察"):
        return True
    if alert.get("exit") in ("離場黃", "離場紅"):
        return True
    if alert.get("brewing"):
        return True
    if alert.get("entry") == "資料失敗":
        return True
    return False
