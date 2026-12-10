"""Core rules without network: gates, lights, zones, peers, costs, calendar."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import quant_core as qc


def _dates(n: int, start: str = "2024-01-02") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def make_panel(
    n: int = 40,
    closes=None,
    volumes=None,
    foreign_net=None,
    trust_net=None,
    margin_buy=None,
    margin_sell=None,
    margin_cash=None,
    margin_today=None,
    margin_yday=None,
) -> pd.DataFrame:
    dates = _dates(n)
    closes = np.asarray(100 + np.arange(n) if closes is None else closes, dtype=float)
    volumes = np.asarray(np.full(n, 1_000_000.0) if volumes is None else volumes, dtype=float)
    foreign_net = np.asarray(np.zeros(n) if foreign_net is None else foreign_net, dtype=float)
    trust_net = np.asarray(np.zeros(n) if trust_net is None else trust_net, dtype=float)
    price = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "close": closes,
            "max": closes + 1,
            "min": closes - 1,
            "Trading_Volume": volumes,
        }
    )
    inst_rows = []
    for i, day in enumerate(dates):
        fn = float(foreign_net[i])
        tn = float(trust_net[i])
        inst_rows.append(
            {
                "date": day.strftime("%Y-%m-%d"),
                "name": "Foreign_Investor",
                "buy": max(fn, 0.0),
                "sell": max(-fn, 0.0),
            }
        )
        inst_rows.append(
            {
                "date": day.strftime("%Y-%m-%d"),
                "name": "Investment_Trust",
                "buy": max(tn, 0.0),
                "sell": max(-tn, 0.0),
            }
        )
    margin = {"date": dates.strftime("%Y-%m-%d")}
    if margin_buy is not None:
        margin["MarginPurchaseBuy"] = margin_buy
    if margin_sell is not None:
        margin["MarginPurchaseSell"] = margin_sell
    if margin_cash is not None:
        margin["MarginPurchaseCashRepayment"] = margin_cash
    if margin_today is not None:
        margin["MarginPurchaseTodayBalance"] = margin_today
    if margin_yday is not None:
        margin["MarginPurchaseYesterdayBalance"] = margin_yday
    return qc.build_panel(price, pd.DataFrame(inst_rows), pd.DataFrame(margin))


def _balances(n: int, daily_change: list[float]) -> tuple[list[float], list[float]]:
    """Yesterday/today balances. daily_change is aligned to the last len(daily_change) days."""
    changes = [0.0] * (n - len(daily_change)) + list(daily_change)
    yesterday = []
    today = []
    balance = 10_000.0
    for change in changes:
        yesterday.append(balance)
        balance = balance + change
        today.append(balance)
    return yesterday, today


def test_margin_balance_change_prefers_published_balance():
    margin = pd.DataFrame(
        {
            "MarginPurchaseBuy": [500, 500],
            "MarginPurchaseSell": [0, 0],
            "MarginPurchaseCashRepayment": [0, 0],
            "MarginPurchaseYesterdayBalance": [1000, 900],
            "MarginPurchaseTodayBalance": [900, 700],
        }
    )
    change = qc.margin_balance_change(margin)
    assert change.tolist() == [-100, -200]


def test_margin_formula_subtracts_cash_repayment_when_balance_missing():
    margin = pd.DataFrame(
        {
            "MarginPurchaseBuy": [500],
            "MarginPurchaseSell": [100],
            "MarginPurchaseCashRepayment": [450],
        }
    )
    assert qc.margin_balance_change(margin).iloc[0] == pytest.approx(-50)

    no_cash = pd.DataFrame({"MarginPurchaseBuy": [10], "MarginPurchaseSell": [3]})
    assert qc.margin_balance_change(no_cash).iloc[0] == pytest.approx(7)


def test_gate1_follows_balance_not_buy_minus_sell():
    n = 40
    yday, today = _balances(n, [-100, -80, -50])
    # Buy minus sell is positive, which used to look like margin increased.
    panel = make_panel(
        n=n,
        margin_buy=[500] * n,
        margin_sell=[0] * n,
        margin_cash=[0] * n,
        margin_today=today,
        margin_yday=yday,
    )
    last = panel.iloc[-1]
    assert panel["margin_change"].iloc[-3:].tolist() == pytest.approx([-100, -80, -50])
    assert last["gate1"] == 1
    assert last["xgate1"] == 0


def test_exit_gate_follows_balance_increase():
    n = 40
    yday, today = _balances(n, [40, 60, 80])
    # Cash repayment exceeds buy, so buy-sell-cash is negative while the balance rose.
    panel = make_panel(
        n=n,
        closes=200 - np.arange(n),
        foreign_net=np.array([0.0] * (n - 3) + [-20, -20, -20]),
        margin_buy=[10] * n,
        margin_sell=[0] * n,
        margin_cash=[500] * n,
        margin_today=today,
        margin_yday=yday,
    )
    last = panel.iloc[-1]
    assert panel["margin_change"].iloc[-3:].tolist() == pytest.approx([40, 60, 80])
    assert last["xgate1"] == 1
    assert last["xgate2"] == 1
    assert last["xgate3"] == 1
    assert last["exit_red"] == 1
    assert last["gate1"] == 0


def test_entry_lights_and_brewing():
    n = 40
    yday, today = _balances(n, [-10, -10, -10])
    foreign = np.array([0.0] * (n - 3) + [30, 30, 30])
    volumes = np.full(n, 1_000_000.0)
    volumes[-3:] = 20_000_000.0
    green = make_panel(
        n=n,
        volumes=volumes,
        foreign_net=foreign,
        margin_buy=[0] * n,
        margin_sell=[0] * n,
        margin_today=today,
        margin_yday=yday,
    )
    last = green.iloc[-1]
    assert last["gate1"] == 1
    assert last["gate2"] == 1
    assert last["gate3"] == 1
    assert last["green"] == 1
    assert last["yellow"] == 0
    assert int(last["pass_count"]) == 3

    flat_volume = make_panel(
        n=n,
        foreign_net=foreign,
        margin_buy=[0] * n,
        margin_sell=[0] * n,
        margin_today=today,
        margin_yday=yday,
    )
    brew = flat_volume.iloc[-1]
    assert brew["gate3"] == 0
    assert brew["yellow"] == 1
    assert brew["brewing"] == 1
    assert brew["green"] == 0


def test_zone_thresholds_and_position_context():
    assert qc.classify_zone_percentile(19.9)[0] == "區段偏低"
    assert qc.classify_zone_percentile(20)[0] == "區段中性"
    assert qc.classify_zone_percentile(80)[0] == "區段中性"
    assert qc.classify_zone_percentile(80.1)[0] == "區段偏高"
    assert qc.classify_zone_percentile(None)[0] == "資料不足"

    assert qc.classify_ma_gap_band(-10)[0] == "深低於月線"
    assert qc.classify_ma_gap_band(-0.01)[0] == "月線下方"
    assert qc.classify_ma_gap_band(0)[0] == "月線上方"
    assert qc.classify_ma_gap_band(10)[0] == "月線上方"
    assert qc.classify_ma_gap_band(10.01)[0] == "遠高於月線"

    high = qc.position_context(
        pd.Series({"px_pct60": 90.0, "px_pct120": 88.0, "ma_gap_pct": 12.0, "dist_high60_pct": -1.0, "dist_low60_pct": 30.0}),
        3,
    )
    assert "偏高" in high["primary_zone"]
    assert high["struct"] == "進場綠燈（結構已確認）"
    assert "偏高" in high["combo"]

    low = qc.position_context(
        pd.Series({"px_pct60": 10.0, "px_pct120": 15.0, "ma_gap_pct": -4.0, "dist_high60_pct": -20.0, "dist_low60_pct": 2.0}),
        1,
    )
    assert "未確認" in low["combo"]
    assert "偏低" in low["primary_zone"]


def test_peers_match_gate_set_not_pass_count():
    hist = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=6),
            "close": [10, 11, 12, 13, 14, 15],
            "pass_count": [2, 2, 2, 3, 1, 2],
            "gate1": [1, 1, 0, 1, 1, 1],
            "gate2": [1, 0, 1, 1, 0, 1],
            "gate3": [0, 1, 1, 1, 0, 0],
            "ma_gap_pct": [1.0, 1.0, 1.0, 30.0, 1.0, 1.0],
            "vol_ratio": [1, 1, 1, 1, 1, 1],
            "brewing": [1, 0, 0, 0, 0, 1],
        }
    )
    same = qc.find_peer_indices(
        hist, 2, 1.0, gap_tol=8, exclude_date="2024-01-01", gate1=1, gate2=1, gate3=0
    )
    # Row 0 is today. Row 5 is the only other G1+G2. Row 1 and row 2 are other 2/3 combos.
    assert list(same) == [5]
    loose = qc.find_peer_indices(hist, 2, 1.0, gap_tol=8, exclude_date="2024-01-01")
    assert set(loose.tolist()) == {1, 2, 5}
    far = qc.find_peer_indices(hist, 3, 1.0, gap_tol=8, gate1=1, gate2=1, gate3=1)
    assert list(far) == []


def test_clustered_triggers_and_incomplete_horizons():
    assert list(qc.dedupe_clustered_triggers(np.array([5, 0, 1, 2, 8, 9, 2]))) == [0, 5, 8]
    assert list(qc.dedupe_clustered_triggers(np.array([], dtype=int))) == []

    closes = [100, 90, 90, 90, 80, 100, 200, 300]
    hist = pd.DataFrame(
        {
            "date": pd.date_range("2024-03-01", periods=len(closes), freq="B"),
            "close": closes,
            "pass_count": [2] * len(closes),
            "gate1": [1] * len(closes),
            "gate2": [1] * len(closes),
            "gate3": [0] * len(closes),
            "ma_gap_pct": [0.0] * len(closes),
            "vol_ratio": [1.0] * len(closes),
            "brewing": [0] * len(closes),
        }
    )
    # Index 0 completes a 3-day window (down). Index 5 cannot.
    raw = np.array([0, 1, 2, 5])
    events = qc.dedupe_clustered_triggers(raw)
    assert list(events) == [0, 5]
    paths = qc.peer_forward_paths(hist, events, horizon=3)
    assert paths.loc[paths["peer_id"] == 1, "day"].max() < 3
    stats = qc.peer_stats_at_horizon(paths, 3)
    assert stats["n"] == 1
    assert stats["n_incomplete"] == 1
    assert stats["up_rate"] == 0
    assert stats["median"] < 0

    events_tbl = qc.peer_trigger_events(hist, np.array([5]), horizons=(5, 10))
    assert events_tbl.iloc[0]["方向"] == "未完"
    assert pd.isna(events_tbl.iloc[0]["後5日%"])


def test_conversion_rate_looks_forward_only():
    hits, n = qc.conversion_rate(pd.Series([1, 1, 0, 0, 0]), pd.Series([0, 0, 0, 1, 0]), 3)
    assert (hits, n) == (2, 2)
    hits, n = qc.conversion_rate(pd.Series([1, 0]), pd.Series([1, 0]), 3)
    assert (hits, n) == (0, 1)
    hits, n = qc.conversion_rate(pd.Series([0, 0, 0, 1]), pd.Series([0, 0, 0, 0]), 5)
    assert (hits, n) == (0, 1)


def test_event_backtest_fees_win_rate_and_buy_hold():
    fee = qc.FEE_RATE
    tax = qc.SELL_TAX_RATE
    expected = (110 * (1 - fee - tax)) / (100 * (1 + fee)) - 1
    hist = pd.DataFrame(
        {
            "date": pd.date_range("2024-04-01", periods=4, freq="B"),
            "close": [100.0, 100.0, 110.0, 110.0],
            "green": [0, 1, 1, 0],
            "exit_red": [0, 0, 0, 1],
        }
    )
    result = qc.event_backtest(hist)
    assert result["n_trades"] == 1
    assert result["win_rate"] == 1
    assert result["open_settled"] is False
    assert result["trades"][0]["ret_pct"] == pytest.approx(expected * 100)
    assert result["total_return_pct"] == pytest.approx(expected * 100)
    assert result["avg_return_pct"] == pytest.approx(expected * 100)

    shares = 1.0 / (100 * (1 + fee))
    equity = [1.0, shares * 100, shares * 110, shares * 110 * (1 - fee - tax)]
    assert result["equity"] == pytest.approx(equity)
    assert result["max_drawdown_pct"] == pytest.approx(qc.max_drawdown_pct(equity))

    held = pd.DataFrame(
        {
            "date": pd.date_range("2024-05-01", periods=3, freq="B"),
            "close": [100.0, 100.0, 130.0],
            "green": [0, 1, 1],
            "exit_red": [0, 0, 0],
        }
    )
    open_trade = qc.event_backtest(held)
    assert open_trade["n_trades"] == 0
    assert open_trade["win_rate"] is None
    assert open_trade["n_force_settled"] == 1
    assert open_trade["total_return_pct"] > 0

    conflict = pd.DataFrame(
        {
            "date": pd.date_range("2024-06-03", periods=1, freq="B"),
            "close": [100.0],
            "green": [1],
            "exit_red": [1],
        }
    )
    assert qc.event_backtest(conflict)["n_trades"] == 0
    flat = qc.round_trip_return_pct(100, 100)
    assert flat < 0
    assert flat == pytest.approx(((1 - fee - tax) / (1 + fee) - 1) * 100)


def test_trading_day_holidays_and_finmind_override(monkeypatch):
    new_year = datetime(2026, 1, 1, 10, 0)
    assert qc.is_tw_trading_day(new_year) is False
    ok, why = qc.explain_tw_trading_day(new_year)
    assert ok is False and "休市" in why

    resume = datetime(2026, 1, 2, 10, 30)
    assert qc.is_tw_trading_day(resume) is True
    assert qc.is_tw_market_session(resume) is True
    assert qc.is_tw_market_session(datetime(2026, 1, 1, 10, 0)) is False
    assert qc.is_tw_trading_day(datetime(2026, 2, 16, 11, 0)) is False
    assert qc.is_tw_trading_day(datetime(2026, 1, 3, 11, 0)) is False

    calls = []

    def boom(start, end, token):
        calls.append(token)
        return {"2026-01-03"}

    monkeypatch.setattr(qc, "fetch_tw_trading_dates", boom)
    ok, why = qc.explain_tw_trading_day(datetime(2026, 1, 3, 10, 0), token="tok")
    assert ok is False and why == "週末" and calls == []

    monkeypatch.setattr(qc, "fetch_tw_trading_dates", lambda start, end, token: set())
    ok, why = qc.explain_tw_trading_day(datetime(2026, 1, 5, 10, 0), token="tok")
    assert ok is False and "FinMind" in why

    monkeypatch.setattr(qc, "fetch_tw_trading_dates", lambda start, end, token: {"2026-01-01"})
    ok, why = qc.explain_tw_trading_day(datetime(2026, 1, 1, 10, 0), token="tok")
    assert ok is True and "FinMind" in why

    monkeypatch.setattr(qc, "fetch_tw_trading_dates", lambda start, end, token: None)
    ok, why = qc.explain_tw_trading_day(datetime(2026, 1, 1, 10, 0), token="tok")
    assert ok is False and "內建" in why


def test_fetch_errors_and_price_only_market(monkeypatch):
    df = qc.fetch_data("TaiwanStockPrice", "2330", "2024-01-01", "2024-01-31", "")
    assert df.empty
    assert "缺少" in df.attrs["fetch_error"]

    class Resp:
        status_code = 401
        text = "nope"

        def json(self):
            return {"msg": "invalid token secret-token", "status": 401}

    monkeypatch.setattr(qc.requests, "get", lambda *args, **kwargs: Resp())
    failed = qc.fetch_data("TaiwanStockPrice", "2330", "2024-01-01", "2024-01-31", "secret-token")
    assert failed.empty
    assert "invalid token" in failed.attrs["fetch_error"]
    assert "secret-token" not in failed.attrs["fetch_error"]

    def only_price(dataset, data_id, start, end, token):
        if dataset != "TaiwanStockPrice":
            raise AssertionError(dataset)
        dates = _dates(25)
        return pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "close": 100 + np.arange(25)})

    monkeypatch.setattr(qc, "fetch_data", only_price)
    price, errs = qc.load_price_history("0050", "2024-01-01", "2024-06-01", "tok")
    assert errs == []
    assert price is not None and len(price) >= 1
    assert "20MA" in price.columns

    def broken(dataset, data_id, start, end, token):
        return qc._empty_fetch(f"{dataset}/{data_id} 連線失敗：timeout")

    monkeypatch.setattr(qc, "fetch_data", broken)
    panel, errs = qc.load_stock_bundle("2330", "2024-01-01", "2024-06-01", "tok")
    assert panel is None
    assert any("TaiwanStockPrice/2330" in err for err in errs)
    assert any("TaiwanStockMarginPurchaseShortSale/2330" in err for err in errs)


def test_alert_message_labels_data_date():
    msg = qc.format_alert_message(
        [
            {
                "stock_id": "2330",
                "date": "2026-01-05",
                "close": 100,
                "entry": "資料失敗",
                "exit": "-",
                "pass_count": 0,
                "x_pass": 0,
                "brewing": False,
                "ma_gap_pct": None,
                "vol_ratio": None,
                "error": "價格 HTTP 500",
            }
        ],
        title="測試",
    )
    assert "資料日：2026-01-05" in msg
    assert "非盤中即時" in msg
    assert "價格 HTTP 500" in msg
    assert "2330｜資料日2026-01-05" in msg


def _isolate_storage(monkeypatch, tmp_path):
    monkeypatch.setattr(qc, "DATA_DIR", tmp_path)
    monkeypatch.setattr(qc, "POSITIONS_PATH", tmp_path / "positions.json")
    monkeypatch.setattr(qc, "STATE_PATH", tmp_path / "notify_state.json")


def test_positions_and_notify_state_roundtrip_remote(monkeypatch, tmp_path):
    _isolate_storage(monkeypatch, tmp_path)
    store: dict[str, str] = {}

    def fake_fetch(path, cfg=None):
        if path in store:
            return "ok", store[path], "sha"
        return "missing", None, None

    def fake_push(path, text, message, cfg=None):
        store[path] = text
        return True, f"已永久寫入 example@persistent-data:{path}"

    monkeypatch.setattr(qc, "fetch_github_text", fake_fetch)
    monkeypatch.setattr(qc, "push_github_text", fake_push)
    cfg = {"token": "x", "repo": "o/r", "branch": "persistent-data"}

    record, ok, info = qc.add_position({"stock_id": "2330", "entry_price": 500.0, "lots": 1}, cfg=cfg)
    assert ok
    assert "永久" in info
    assert store and qc.POSITIONS_GITHUB_PATH in store
    (tmp_path / "positions.json").unlink()
    loaded, warn = qc.load_positions(cfg)
    assert warn == ""
    assert loaded[0]["id"] == record["id"]
    assert loaded[0]["stock_id"] == "2330"

    ok, info = qc.save_notify_state({"fingerprint": "2330:紅燈"}, cfg)
    assert ok
    assert qc.NOTIFY_STATE_GITHUB_PATH in store
    (tmp_path / "notify_state.json").unlink()
    state = qc.load_notify_state(cfg)
    assert state["fingerprint"] == "2330:紅燈"
    assert "saved_at" in state


def test_save_positions_without_token_stays_local(monkeypatch, tmp_path):
    _isolate_storage(monkeypatch, tmp_path)
    monkeypatch.setattr(
        qc,
        "load_github_config",
        lambda overrides=None: {
            "token": "",
            "repo": "o/r",
            "branch": "persistent-data",
            "path": "data/watchlist.txt",
        },
    )

    def boom(*args, **kwargs):
        raise AssertionError("network")

    monkeypatch.setattr(qc.requests, "get", boom)
    monkeypatch.setattr(qc.requests, "put", boom)
    ok, info = qc.save_positions([{"id": "a", "stock_id": "6217"}], cfg={"token": ""})
    assert ok is False
    assert "GITHUB_TOKEN" in info
    assert (tmp_path / "positions.json").exists()


def _statements(rows):
    out = []
    for day, eps, revenue, gross in rows:
        out.append({"date": day, "type": "EPS", "value": eps, "origin_name": "基本每股盈餘"})
        out.append({"date": day, "type": "Revenue", "value": revenue, "origin_name": "營業收入"})
        out.append({"date": day, "type": "GrossProfit", "value": gross, "origin_name": "營業毛利"})
    return pd.DataFrame(out)


def _price_panel(n=8, close=None, ma=None, vol=None, gate1=None, gate2=None):
    close = np.full(n, 100.0) if close is None else np.asarray(close, dtype=float)
    ma = np.full(n, 100.0) if ma is None else np.asarray(ma, dtype=float)
    vol = np.full(n, 1.0) if vol is None else np.asarray(vol, dtype=float)
    frame = pd.DataFrame(
        {
            "date": pd.bdate_range("2026-11-02", periods=n),
            "close": close,
            "20MA": ma,
            "vol_ratio": vol,
        }
    )
    if gate1 is not None:
        frame["gate1"] = gate1
        frame["gate2"] = 0 if gate2 is None else gate2
        frame["foreign_net"] = 10
        frame["trust_net"] = 0
        frame["margin_change"] = -5
    return frame


def test_reason_templates_use_plain_numbers():
    decline = qc.render_reason("rev_decline_on", n=2, detail="10 月 −11%、11 月 −10%")
    assert decline == "紅旗：營收連 2 個月衰退（10 月 −11%、11 月 −10%），代表生意在變小"
    reclaim = qc.render_reason(
        "reclaim_on", close="104", ma="102", ma_prev="100", ratio="1.8", date="2026-12-10"
    )
    assert "收盤 104 站上月線 102，且月線開始上彎" in reclaim
    assert "代表短線買方轉強" in reclaim
    assert "2026-12-10" in reclaim
    assert qc.REASON_TEMPLATES["conclusion_weak"] == "體質偏弱，不宜攤平，先觀察"
    assert qc.REASON_TEMPLATES["conclusion_strengthening"] == "轉強跡象增加，可列入重點觀察"
    assert qc.RESEARCH_FOOTER == "僅供研究參考，非投資建議"


def test_plain_conclusion_rules():
    weak = {"passed": 1, "red_count": 3, "new_red_count": 1, "known_signals": 5, "known_reds": 3}
    strong = {"passed": 3, "red_count": 1, "new_red_count": 0, "known_signals": 5, "known_reds": 3}
    mixed = {"passed": 4, "red_count": 1, "new_red_count": 1, "known_signals": 5, "known_reds": 3}
    quiet = {"passed": 1, "red_count": 1, "new_red_count": 0, "known_signals": 5, "known_reds": 3}
    empty = {"passed": 0, "red_count": 0, "new_red_count": 0, "known_signals": 0, "known_reds": 0}
    assert qc.plain_conclusion(weak) == "體質偏弱，不宜攤平，先觀察"
    assert qc.plain_conclusion(strong) == "轉強跡象增加，可列入重點觀察"
    assert "新紅旗" in qc.plain_conclusion(mixed)
    assert qc.plain_conclusion(quiet) == "訊號與紅旗都不突出，維持觀察即可"
    assert qc.plain_conclusion(empty) == "資料不足，先看已公布的數字，暫不解讀方向"


def test_revenue_yoy_and_decline_red_flag():
    revenue = pd.DataFrame(
        {
            "date": ["2026-10-01", "2026-11-01"],
            "revenue": [100, 90],
            "revenue_year": [-11, -10],
        }
    )
    report = qc.assess_turnaround(None, revenue, None)
    signal = report["signals"][0]
    flag = report["red_flags"][0]
    assert signal["status"] == "未過"
    assert signal["date"] == "2026-11-01"
    assert "−10%" in signal["reason"]
    assert flag["on"] is True
    assert flag["reason"] == "紅旗：營收連 2 個月衰退（10 月 −11%、11 月 −10%），代表生意在變小"
    assert report["summary"] == "翻身訊號 0/5、紅旗 1"
    assert report["conclusion"] == "體質偏弱，不宜攤平，先觀察"

    growing = pd.DataFrame({"date": ["2026-11-01"], "revenue_year": [8]})
    grown = qc.assess_turnaround(None, growing, None)
    assert grown["signals"][0]["passed"] is True
    assert "生意比去年同月更大" in grown["signals"][0]["reason"]
    assert grown["red_flags"][0]["on"] is False


def test_reclaim_uses_the_cross_day_volume_and_ma60():
    reclaim = _price_panel(
        close=[98, 99, 99, 100, 101, 104, 105, 104],
        ma=[100, 100, 100, 100, 100.5, 101, 101.5, 102],
        vol=[1, 1, 1, 1, 1.8, 0.8, 0.8, 0.8],
    )
    report = qc.assess_turnaround(reclaim, None, None)
    signal = next(item for item in report["signals"] if item["id"] == "reclaim")
    assert signal["passed"] is True
    assert "收盤 104 站上月線 102，且月線開始上彎" in signal["reason"]
    assert "1.8" in signal["reason"]

    thin = _price_panel(
        close=[98, 99, 99, 100, 101, 104, 105, 104],
        ma=[100, 100, 100, 100, 100.5, 101, 101.5, 102],
        vol=[1, 1, 1, 1, 1.2, 3, 3, 3],
    )
    missed = qc.assess_turnaround(thin, None, None)
    missed_sig = next(item for item in missed["signals"] if item["id"] == "reclaim")
    assert missed_sig["status"] == "未過"
    assert "1.2" in missed_sig["reason"]

    rising = np.concatenate([np.full(69, 100.0), [110.0]])
    ma60_panel = _price_panel(n=70, close=rising, ma=np.full(70, 90.0), vol=np.full(70, 2.0))
    ma60_panel.loc[ma60_panel.index[-6], "20MA"] = 80
    checked = qc.assess_turnaround(ma60_panel, None, None)
    ma60 = next(item for item in checked["signals"] if item["id"] == "ma60")
    assert ma60["passed"] is True
    assert "站上季線" in ma60["reason"]
    assert "多方" in ma60["reason"]


def test_chips_reuse_gate_columns_and_financial_red_flags():
    panel = _price_panel(n=6, gate1=1, gate2=1)
    report = qc.assess_turnaround(panel, None, None)
    chips = next(item for item in report["signals"] if item["id"] == "chips")
    assert chips["passed"] is True
    assert "籌碼從融資轉到法人" in chips["reason"]

    idle = _price_panel(n=6, gate1=0, gate2=0)
    off = qc.assess_turnaround(idle, None, None)
    assert next(item for item in off["signals"] if item["id"] == "chips")["status"] == "未過"

    loss = _statements([("2026-06-30", 1.0, 100, 30), ("2026-09-30", -0.4, 100, 28)])
    lost = qc.assess_turnaround(None, None, loss)
    quarter = next(item for item in lost["red_flags"] if item["id"] == "quarter_loss")
    assert quarter["on"] is True
    assert quarter["reason"] == "紅旗：最新一季 EPS −0.4（2026-09-30），代表該季沒有賺錢"
    fund = next(item for item in lost["signals"] if item["id"] == "fundamental")
    assert fund["status"] == "未過"

    healthier = _statements([("2026-06-30", 0.8, 100, 30), ("2026-09-30", 1.2, 100, 35)])
    better = qc.assess_turnaround(None, None, healthier)
    assert next(item for item in better["signals"] if item["id"] == "fundamental")["passed"] is True
    assert "毛利變好" in better["signals"][3]["reason"]

    fading = _statements(
        [
            ("2026-03-31", 1.0, 100, 40),
            ("2026-06-30", 1.0, 100, 35),
            ("2026-09-30", 1.0, 100, 30),
        ]
    )
    faded = qc.assess_turnaround(None, None, fading)
    drop = next(item for item in faded["red_flags"] if item["id"] == "gm_drop")
    assert drop["on"] is True
    assert "毛利率連 2 季下滑" in drop["reason"]
    assert "利潤在變少" in drop["reason"]


def test_missing_turnaround_inputs_are_explicit():
    report = qc.assess_turnaround(None, None, None)
    assert report["summary"] == "翻身訊號 0/5、紅旗 0"
    assert all(item["status"] == "無資料" for item in report["signals"])
    assert all("無資料" in item["reason"] for item in report["signals"] + report["red_flags"])
    junk = qc.assess_turnaround(pd.DataFrame({"x": [1]}), pd.DataFrame({"y": ["a"]}), "nope")
    assert junk["summary"] == "翻身訊號 0/5、紅旗 0"
    assert "無資料" in junk["signals"][0]["reason"]


def test_push_block_keeps_on_and_changed_reasons_only():
    revenue = pd.DataFrame({"date": ["2026-10-01", "2026-11-01"], "revenue_year": [-11, -10]})
    report = qc.assess_turnaround(None, revenue, None)
    block = qc.format_ticker_block(
        "2409",
        report,
        alert={"date": "2026-12-10", "entry": "紅燈", "exit": "離場OK"},
        note="對照組：不看好",
    )
    assert "生意在變小" in block
    assert "訊號未亮：月營收年增率" not in block
    assert "無資料" not in block
    assert block.endswith("白話結論：" + report["conclusion"])
    qc.apply_turnaround_changes(
        report,
        {"date": "2026-11-01", "signals": {"revenue_yoy": True}, "red_flags": {}},
    )
    changed = qc.format_ticker_block(
        "2409",
        report,
        alert={"date": "2026-12-10", "entry": "紅燈", "exit": "離場OK"},
        note="對照組：不看好",
    )
    assert "今日變化" in changed
    assert "訊號未亮：月營收年增率" in changed
    full = qc.format_ticker_block("2409", report, full=True)
    assert "無資料" in full
    block = changed
    overview = qc.format_daily_overview(
        "0050 收盤 100 在月線 90 之上，近 20 日 +1%，代表大盤短線偏強",
        {"綠燈": 0, "黃燈": 1, "紅燈": 2, "僅觀察": 0, "資料失敗": 0},
        {"2409": report},
        "對照組：看好尚未標記；不看好平均今日 −1%、自加入無資料",
    )
    text = qc.format_close_report(overview, [block], now=datetime(2026, 12, 10, 20, 30))
    assert "【今日總覽】" in text
    assert "燈號：綠 0、黃 1、紅 2" in text
    assert text.strip().endswith("僅供研究參考，非投資建議")
    assert "買賣" not in text


def test_turnaround_snapshot_keeps_yesterdays_baseline():
    report = qc.assess_turnaround(
        None, pd.DataFrame({"date": ["2026-11-01"], "revenue_year": [8]}), None
    )
    state: dict = {}
    qc.store_turnaround_snapshot(state, "1590", "2026-12-10", report)
    assert qc.turnaround_baseline(state, "1590", "2026-12-10") is None
    later = qc.assess_turnaround(
        None, pd.DataFrame({"date": ["2026-12-01"], "revenue_year": [-3]}), None
    )
    qc.store_turnaround_snapshot(state, "1590", "2026-12-11", later)
    baseline = qc.turnaround_baseline(state, "1590", "2026-12-11")
    assert baseline["date"] == "2026-12-10"
    assert baseline["signals"]["revenue_yoy"] is True
    qc.apply_turnaround_changes(later, baseline)
    assert later["signals"][0]["newly_off"] is True
    qc.store_turnaround_snapshot(state, "1590", "2026-12-11", later)
    assert qc.turnaround_baseline(state, "1590", "2026-12-11")["date"] == "2026-12-10"


def test_market_and_control_group_sentences():
    up = pd.DataFrame({"close": np.linspace(100, 120, 25), "20MA": np.linspace(90, 110, 25)})
    assert "之上" in qc.market_state_sentence(up)
    assert "偏強" in qc.market_state_sentence(up)
    down = pd.DataFrame({"close": np.linspace(120, 100, 25), "20MA": np.linspace(130, 110, 25)})
    assert "之下" in qc.market_state_sentence(down)
    assert "偏弱" in qc.market_state_sentence(down)
    assert qc.market_state_sentence(pd.DataFrame({"close": [1, 2]})) == "0050 月線或近 20 日漲跌無資料"
    sentence = qc.control_group_sentence(
        [
            {"note": "對照組：看好", "day_pct": 1.0, "since_pct": 2.0},
            {"note": "對照組：看好", "day_pct": 3.0, "since_pct": 4.0},
            {"note": "對照組：不看好", "day_pct": -1.0, "since_pct": None},
        ]
    )
    assert sentence == "對照組：看好平均今日 +2%、自加入 +3%；不看好平均今日 −1%、自加入 無資料"


def test_watchlist_notes_roundtrip_and_control_merge():
    text = "6217\n1590 對照組：看好 @2026-12-10\n# 註解\n3034|對照組：看好|2026-12-01\n"
    entries = qc.parse_watchlist_entries(text)
    assert [item["code"] for item in entries] == ["6217", "1590", "3034"]
    assert entries[1]["note"] == "對照組：看好"
    assert entries[1]["added"] == "2026-12-10"
    assert entries[2]["added"] == "2026-12-01"
    assert qc.parse_watchlist(text) == ["6217", "1590", "3034"]
    assert qc.parse_watchlist_entries(qc.format_watchlist(entries)) == entries
    merged = qc.merge_watchlist_entries(entries, today="2026-12-10")
    codes = [item["code"] for item in merged]
    assert codes[0] == "6217"
    for code in ("1590", "3034", "2409", "1101"):
        assert codes.count(code) == 1
    assert next(item for item in merged if item["code"] == "2409")["note"] == "對照組：不看好"
    assert next(item for item in merged if item["code"] == "1101")["note"] == "對照組：不看好"
    assert next(item for item in merged if item["code"] == "1590")["added"] == "2026-12-10"
    assert next(item for item in merged if item["code"] == "3034")["added"] == "2026-12-01"
    again = qc.merge_watchlist_entries(merged, today="2026-12-11")
    assert [item["code"] for item in again] == codes
    assert next(item for item in again if item["code"] == "2409")["added"] == "2026-12-10"


def _ohlc(n=150, volume=1_500_000.0, with_open=True):
    dates = pd.bdate_range("2025-01-02", periods=n)
    close = 100 + np.arange(n, dtype=float) * 0.2
    # Even bars close above the open (red). Odd bars close below the open (green).
    open_ = close - np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    frame = pd.DataFrame(
        {
            "date": dates,
            "max": np.maximum(open_, close) + 0.5,
            "min": np.minimum(open_, close) - 0.5,
            "close": close,
            "Trading_Volume": np.full(n, volume),
        }
    )
    if with_open:
        frame["open"] = open_
    return frame


def test_candlestick_taiwan_colors_mas_and_volume():
    frame = _ohlc()
    prepared = qc.prepare_candle_frame(frame)
    assert prepared is not None
    assert len(prepared) == 150
    assert prepared["volume"].iloc[0] == 1500
    assert abs(prepared["ma20"].iloc[-1] - prepared["close"].iloc[-20:].mean()) < 1e-9
    assert abs(prepared["vol20"].iloc[-1] - 1500) < 1e-9
    # Weekends are not inserted; x is only the trading dates we passed.
    assert list(prepared["x"]) == [d.strftime("%Y-%m-%d") for d in frame["date"]]

    fig = qc.build_candlestick_figure(frame, title="6217 K線")
    assert fig is not None
    names = [trace.name for trace in fig.data]
    assert names == ["K線", "5日線", "月線20MA", "季線60MA", "成交量", "均量線"]
    candle = fig.data[0]
    assert candle.increasing.fillcolor == qc.CANDLE_UP_COLOR == "#e53935"
    assert candle.decreasing.fillcolor == qc.CANDLE_DOWN_COLOR == "#2e7d32"
    assert candle.increasing.line.color == qc.CANDLE_UP_COLOR
    assert candle.decreasing.line.color == qc.CANDLE_DOWN_COLOR
    hover = candle.hovertemplate
    for label in ("日期", "開", "高", "低", "收", "成交量"):
        assert label in hover
    volume = fig.data[4]
    assert volume.y[0] == 1500
    assert volume.marker.color[0] == qc.CANDLE_UP_COLOR
    assert volume.marker.color[1] == qc.CANDLE_DOWN_COLOR
    # Default window is the last 120 trading days, contiguous on a category axis.
    assert list(fig.layout.xaxis.range) == [150 - 120 - 0.5, 149.5]
    assert fig.layout.xaxis.type == "category"
    assert fig.layout.xaxis.rangeslider.visible is False


def test_candlestick_missing_ohlc_returns_none():
    assert qc.prepare_candle_frame(None) is None
    assert qc.build_candlestick_figure(pd.DataFrame()) is None
    assert qc.build_candlestick_figure(_ohlc(with_open=False)) is None
    broken = _ohlc(n=5)
    broken.loc[0, "open"] = np.nan
    prepared = qc.prepare_candle_frame(broken)
    assert prepared is not None
    assert len(prepared) == 4
    short = qc.build_candlestick_figure(_ohlc(n=10))
    assert list(short.layout.xaxis.range) == [-0.5, 9.5]
