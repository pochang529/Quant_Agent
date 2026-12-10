"""
每個交易日兩次推播（Asia/Taipei，週末與休市不跑）：
1. 13:00 盤中快照：燈號有變化才推，沿用原本的達標即時格式。
2. 20:30 收盤後分析：總覽＋每檔翻身／紅旗白話說明。
手動 workflow_dispatch 走收盤後分析。去重與昨日訊號寫在 persistent-data。

用法：
  python scripts/daily_notify.py --slot intraday
  python scripts/daily_notify.py --slot close
  python scripts/daily_notify.py --slot close --dry-run
  python scripts/daily_notify.py --force          # 略過休市檢查，送出收盤後分析
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

import quant_core as qc


def _read_secrets_lines():
    secrets = ROOT / ".streamlit" / "secrets.toml"
    if not secrets.exists():
        return []
    text = secrets.read_text(encoding="utf-8-sig")
    return text.splitlines()


def load_token():
    token = os.environ.get("FINMIND_TOKEN", "")
    if token:
        return token
    for line in _read_secrets_lines():
        line = line.strip()
        if line.startswith("FINMIND_TOKEN"):
            parts = line.split("=", 1)
            if len(parts) == 2:
                return parts[1].strip().strip('"').strip("'")
    return ""


def load_push_config():
    cfg = {
        "telegram_token": os.environ.get("TELEGRAM_BOT_TOKEN", ""),
        "telegram_chat": os.environ.get("TELEGRAM_CHAT_ID", ""),
        "discord": os.environ.get("DISCORD_WEBHOOK_URL", ""),
        "gmail_user": os.environ.get("GMAIL_USER", ""),
        "gmail_pass": os.environ.get("GMAIL_APP_PASSWORD", ""),
        "gmail_to": os.environ.get("GMAIL_TO", ""),
        "app_url": os.environ.get("APP_URL", ""),
    }
    for line in _read_secrets_lines():
        line = line.strip()
        if "=" not in line or line.startswith("#"):
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k == "TELEGRAM_BOT_TOKEN":
            cfg["telegram_token"] = v
        elif k == "TELEGRAM_CHAT_ID":
            cfg["telegram_chat"] = v
        elif k == "DISCORD_WEBHOOK_URL":
            cfg["discord"] = v
        elif k == "GMAIL_USER":
            cfg["gmail_user"] = v
        elif k == "GMAIL_APP_PASSWORD":
            cfg["gmail_pass"] = v
        elif k == "GMAIL_TO":
            cfg["gmail_to"] = v
        elif k == "APP_URL":
            cfg["app_url"] = v
    if not cfg["gmail_to"] and cfg["gmail_user"]:
        cfg["gmail_to"] = cfg["gmail_user"]
    return cfg


def _resolve_slot(args) -> str:
    if args.slot:
        return args.slot
    if args.fixed == "close" or args.force:
        return "close"
    return "intraday"


def _empty_frame_on_error(frame: pd.DataFrame) -> pd.DataFrame:
    if qc._fetch_error(frame):
        return pd.DataFrame()
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="略過休市檢查並強制推播")
    parser.add_argument("--ignore-hours", action="store_true", help="相容舊參數；排程已改由 --slot 指定")
    parser.add_argument("--slot", choices=("intraday", "close"), help="intraday=13:00 變化推播，close=20:30 收盤分析")
    parser.add_argument(
        "--fixed",
        choices=("open", "midday", "close"),
        help="相容舊參數；close 等於 --slot close",
    )
    parser.add_argument("--dry-run", action="store_true", help="抓取並列印推播內容，但不送出")
    parser.add_argument("--years", type=int, default=1)
    args = parser.parse_args()
    slot = _resolve_slot(args)

    token = load_token()
    # 週末不打日曆 API。有 token 時休市改查 FinMind 交易日，失敗才退回內建行事曆。
    if not args.force:
        is_open, why = qc.explain_tw_trading_day(token=token or None)
        if not is_open:
            print(f"SKIP: 非台股交易日（{why}），不執行{('收盤分析' if slot == 'close' else '盤中快照')}")
            sys.exit(0)

    if not token:
        print("ERROR: 找不到 FINMIND_TOKEN")
        sys.exit(1)

    push = load_push_config()
    start, end = qc.date_range(args.years)
    fund_start, fund_end = qc.date_range(max(args.years, 2))

    entries = qc.load_watchlist_entries()
    notes = {entry["code"]: entry for entry in entries}
    codes = [entry["code"] for entry in entries]
    positions, pos_warn = qc.load_positions()
    if pos_warn:
        print(f"WARN: {pos_warn}")
    for p in positions:
        if p.get("status", "open") == "open":
            sid = p.get("stock_id")
            if sid and sid not in codes:
                codes.append(sid)

    if not codes:
        print("ERROR: watchlist 與持倉皆空")
        sys.exit(1)
    print(f"WATCHLIST: {', '.join(codes)}")
    print(f"SLOT: {slot}")

    mkt, mkt_errs = qc.load_price_history("0050", start, end, token)
    market_weak = False
    if mkt is not None and len(mkt):
        ml = mkt.iloc[-1]
        market_weak = bool(ml["close"] < ml["20MA"])
        print(f"MARKET: 0050 資料日 {pd.Timestamp(ml['date']).strftime('%Y-%m-%d')} weak={market_weak}")
    elif mkt_errs:
        print("WARN: 0050 價格不足，大盤偏弱改視為否：" + "；".join(mkt_errs))

    alerts = []
    panels = {}
    reports = {}
    for sid in codes:
        u, errs = qc.load_stock_bundle(sid, start, end, token)
        if u is None:
            alerts.append(
                {
                    "stock_id": sid,
                    "date": end,
                    "close": None,
                    "entry": "資料失敗",
                    "exit": "-",
                    "pass_count": 0,
                    "x_pass": 0,
                    "brewing": False,
                    "ma_gap_pct": None,
                    "vol_ratio": None,
                    "disp_active": False,
                    "market_weak": market_weak,
                    "error": "；".join(errs) if errs else "無資料",
                }
            )
        else:
            panels[sid] = u
            latest = u.iloc[-1]
            disp = qc.disposition_status(sid, start, end, token, False)
            alerts.append(qc.summarize_alert(sid, latest, market_weak, disp["active"]))
        if slot == "close":
            revenue = qc.fetch_data("TaiwanStockMonthRevenue", sid, fund_start, fund_end, token)
            financials = qc.fetch_data("TaiwanStockFinancialStatements", sid, fund_start, fund_end, token)
            rev_err = qc._fetch_error(revenue)
            fin_err = qc._fetch_error(financials)
            if rev_err:
                print(f"WARN: {sid} 月營收 {rev_err}")
            if fin_err:
                print(f"WARN: {sid} 財報 {fin_err}")
            reports[sid] = qc.assess_turnaround(
                panels.get(sid),
                _empty_frame_on_error(revenue),
                _empty_frame_on_error(financials),
            )

    state = qc.load_notify_state()
    fingerprint = "|".join(
        f"{a['stock_id']}:{a['entry']}:{a['exit']}:{a.get('brewing')}:{a.get('disp_active')}"
        for a in alerts
    )

    if slot == "close":
        for alert in alerts:
            sid = alert["stock_id"]
            report = reports[sid]
            baseline = qc.turnaround_baseline(state, sid, report.get("data_date") or "")
            qc.apply_turnaround_changes(report, baseline)
        lights: dict[str, int] = {}
        for alert in alerts:
            label = alert.get("entry") or "紅燈"
            lights[label] = lights.get(label, 0) + 1
        control_rows = []
        for sid in codes:
            entry = notes.get(sid) or {}
            panel = panels.get(sid)
            control_rows.append(
                {
                    "note": entry.get("note") or "",
                    "day_pct": qc.return_today(panel),
                    "since_pct": qc.return_since(panel, entry.get("added") or ""),
                }
            )
        overview = qc.format_daily_overview(
            qc.market_state_sentence(mkt),
            lights,
            reports,
            qc.control_group_sentence(control_rows),
        )
        blocks = [
            qc.format_ticker_block(
                alert["stock_id"],
                reports[alert["stock_id"]],
                alert=alert,
                note=(notes.get(alert["stock_id"]) or {}).get("note") or "",
                full=False,
            )
            for alert in alerts
        ]
        title = "Quant_Agent 收盤後分析"
        msg = qc.format_close_report(overview, blocks)
        html = qc.format_close_html(msg, app_url=push.get("app_url", ""))
        msg_gmail = msg
    else:
        title = "Quant_Agent 13:00 盤中快照"
        msg_gmail = qc.format_alert_message(alerts, title=title, app_url="")
        if push.get("app_url"):
            msg_gmail = msg_gmail.rstrip() + "\n\n觀看完整數據（請點信件中的連結）"
        msg = qc.format_alert_message(alerts, title=title, app_url=push.get("app_url", ""))
        html = qc.format_alert_html(alerts, title=title, app_url=push.get("app_url", ""))
        triggered = [a for a in alerts if qc.is_trigger_alert(a)]
        if not args.force:
            if not triggered:
                print("NOTRIGGER: 無觸發條件（綠／黃／僅觀察／離場黃紅／醞釀），不推播")
                print(msg)
                return
            if state.get("fingerprint") == fingerprint:
                print("NOCHANGE: 燈號未變，略過推播")
                print(msg)
                return

    if args.dry_run:
        print("DRYRUN: 已完成資料抓取與推播內容組裝，不實際送出")
        print(msg)
        return

    ok_any = False
    results = []
    if push["telegram_token"] and push["telegram_chat"]:
        ok, info = qc.send_telegram(push["telegram_token"], push["telegram_chat"], msg)
        results.append(info)
        ok_any = ok_any or ok
    if push["discord"]:
        ok, info = qc.send_discord(push["discord"], msg)
        results.append(info)
        ok_any = ok_any or ok
    if push["gmail_user"] and push["gmail_pass"]:
        ok, info = qc.send_gmail(
            push["gmail_user"],
            push["gmail_pass"],
            push["gmail_to"],
            msg_gmail,
            subject=title,
            html=html,
        )
        results.append(info)
        ok_any = ok_any or ok

    has_channel = bool(
        (push["telegram_token"] and push["telegram_chat"])
        or push["discord"]
        or (push["gmail_user"] and push["gmail_pass"])
    )
    if not has_channel:
        print("WARN: 未設定 Telegram／Discord／Gmail，僅列印：")
        print(msg)
        sys.exit(0)

    print(msg)
    print("PUSH:", results)
    if ok_any:
        state["fingerprint"] = fingerprint
        state["last_push"] = msg
        if slot == "close":
            state["last_fixed_close"] = msg
            for sid, report in reports.items():
                qc.store_turnaround_snapshot(state, sid, report.get("data_date") or "", report)
        ok_state, state_info = qc.save_notify_state(state)
        print("STATE:", state_info)
        if not ok_state:
            print("WARN: 去重狀態未寫入 persistent-data，下次可能重複推播")
            sys.exit(3)
    else:
        sys.exit(2)


if __name__ == "__main__":
    main()
