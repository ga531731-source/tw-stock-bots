"""
tw_bots2.py — 進階版（需與 tw_bots.py 放在同一個資料夾）

  python tw_bots2.py                # 實戰版回測：最多持 30 檔 + 滑價 + 0050 對照 + 分時段 → results2.html
  python tw_bots2.py --paper        # 每日模擬盤：盤後執行，隔天開盤價成交 → paper_dashboard.html
  python tw_bots2.py --paper-reset  # 清掉模擬盤，重新開始
  python tw_bots2.py --demo         # 用模擬資料測試回測（不需網路）
  加上 --refresh 可重新下載清單與歷史股價

這是研究/模擬工具，不是投資建議，也不會替你下任何真實訂單。
"""
import os
import sys
import json
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
import tw_bots as tb  # 重用策略、手續費、股票清單、資料載入

# ====== 參數（可自行調整）======
MAX_HOLD = 30            # 每個機器人最多同時持有幾檔（每檔佔 1/30 資金）
SLIPPAGE = 0.003         # 每邊滑價 0.3%（小型股可再調高）
CASH_YIELD = 0.01        # 空手資金年利率 1%
PAPER_FILE = "paper_state.json"
PERIODS = [
    ("2018–2021（含疫情崩盤）", "2018-01-01", "2021-12-31"),
    ("2022 空頭", "2022-01-01", "2022-12-31"),
    ("2023 至今", "2023-01-01", "2100-01-01"),
]


# =====================================================================
# 第 1 部分：實戰版回測（最多 MAX_HOLD 檔 + 滑價）
# =====================================================================
def build_signals(px):
    """每個機器人、每檔股票的持倉訊號（收盤後產生）。"""
    sigs = {}
    for name, fn in tb.BOTS.items():
        if fn is tb.s_buy_hold:
            continue
        cols = {t: fn(px[t].dropna()) for t in px.columns}
        sig = pd.DataFrame(cols).reindex(px.index).ffill().fillna(0).astype(bool)
        sigs[name] = sig
    return sigs


def simulate(px, sig, score, max_hold=MAX_HOLD, slip=SLIPPAGE):
    """
    每天：已持有且訊號仍在 → 續抱；訊號消失 → 賣出；
    有空位 → 從「有訊號且未持有」的股票中，挑 60 日動能最強的補進來。
    每檔固定 1/max_hold 資金，空位當現金。
    """
    r = px.pct_change(fill_method=None).values
    tradable = ~np.isnan(r)
    S = sig.shift(1).fillna(False).values.astype(bool)     # 前一天收盤決定
    SC = score.shift(1).values
    T, n = r.shape
    held = np.zeros(n, bool)
    daily = np.zeros(T)
    n_buys = 0
    for t in range(1, T):
        keep = held & S[t]
        sells = held & ~S[t]
        free = max_hold - int(keep.sum())
        new = np.zeros(n, bool)
        if free > 0:
            cand = np.where(S[t] & ~held & tradable[t])[0]
            if len(cand):
                sc = SC[t][cand]
                sc = np.where(np.isnan(sc), -np.inf, sc)
                new[cand[np.argsort(-sc)[:free]]] = True
        cur = keep | new
        gross = np.where(cur & tradable[t], r[t], 0.0).sum() / max_hold
        nb, ns = int(new.sum()), int(sells.sum())
        cost = (nb * (tb.BUY_FEE + slip) + ns * (tb.SELL_FEE + slip)) / max_hold
        cash_part = (max_hold - int(cur.sum())) / max_hold * CASH_YIELD / 252
        daily[t] = gross - cost + cash_part
        held = cur
        n_buys += nb
    return pd.Series(daily, index=px.index), n_buys


def period_stats(daily, start, end):
    d = daily.loc[start:end]
    if len(d) < 20:
        return None
    eq = (1 + d).cumprod()
    sd = d.std()
    return {"報酬": eq.iloc[-1] - 1,
            "最大回撤": (eq / eq.cummax() - 1).min(),
            "夏普": d.mean() / sd * np.sqrt(252) if sd > 0 else 0.0}


def load_bench(index, demo=False):
    """0050 當作真正的對照組。抓不到就回傳 None。"""
    try:
        if demo:
            rng = np.random.default_rng(7)
            return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(index)))), index=index)
        import yfinance as yf
        df = yf.download("0050.TW", start=tb.START, auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        s = df["Close"].dropna()
        if getattr(s.index, "tz", None) is not None:
            s.index = s.index.tz_localize(None)
        return s
    except Exception as e:
        print(f"[提示] 抓不到 0050 對照組：{e}")
        return None


def run_backtest2(demo=False):
    data = tb.load_demo() if demo else tb.load_real()
    if not data:
        sys.exit("沒有抓到任何資料。")
    px = pd.DataFrame(data).sort_index()
    print(f"\n{px.shape[1]} 檔標的，{px.index[0].date()} ~ {px.index[-1].date()}")
    score = px.ffill().pct_change(60, fill_method=None)
    sigs = build_signals(px)

    dailies, trades = {}, {}
    for name, sig in sigs.items():
        dailies[name], trades[name] = simulate(px, sig, score)

    bench = load_bench(px.index, demo)
    if bench is not None:
        b = bench.reindex(px.index).ffill().dropna()
        dailies["📌 0050 買進持有（真實對照）"] = b.pct_change().fillna(0)
        trades["📌 0050 買進持有（真實對照）"] = 1

    curves, results, periods = {}, {}, {}
    for name, d in dailies.items():
        eq = tb.INIT_CASH * (1 + d).cumprod()
        curves[name] = eq
        results[name] = tb.metrics(eq, d, trades[name])
        periods[name] = [period_stats(d, s, e) for _, s, e in PERIODS]
    return results, curves, periods


def print_backtest2(results, periods):
    df = pd.DataFrame(results).T.sort_values("總報酬", ascending=False)
    show = df.copy()
    for c in ["總報酬", "年化報酬", "最大回撤"]:
        show[c] = (show[c] * 100).map("{:.1f}%".format)
    show["夏普值"] = show["夏普值"].map("{:.2f}".format)
    print(f"\n===== 實戰版排行榜（最多 {MAX_HOLD} 檔、滑價 {SLIPPAGE*100:.1f}%/邊）=====")
    print(show.to_string())
    print("\n===== 分時段（報酬 / 最大回撤）=====")
    for name in df.index:
        parts = []
        for (label, _, _), st in zip(PERIODS, periods[name]):
            parts.append(f"{label}: " + ("—" if st is None else f"{st['報酬']*100:.0f}% / {st['最大回撤']*100:.0f}%"))
        print(f"{name}\n   " + "  |  ".join(parts))
    return df


# ---------------------------------------------------------------------
# HTML 輸出
# ---------------------------------------------------------------------
CSS = """body{font-family:system-ui,"Microsoft JhengHei",sans-serif;max-width:1000px;margin:24px auto;padding:0 12px}
table{border-collapse:collapse;width:100%;margin:12px 0 24px}td,th{border-bottom:1px solid #ddd;padding:7px 8px;text-align:right;font-size:14px}
td:first-child,th:first-child{text-align:left}.note{color:#888;font-size:13px}h3{margin-top:28px}"""


def chart_script(cid, labels, datasets):
    return (f"<script>new Chart(document.getElementById('{cid}'),{{type:'line',"
            f"data:{{labels:{json.dumps(labels)},datasets:{json.dumps(datasets, ensure_ascii=False)}}},"
            f"options:{{animation:false,plugins:{{legend:{{position:'bottom'}}}}}}}});</script>")


def sample_idx(n, target=400):
    step = max(n // target, 1)
    idx = list(range(0, n, step))
    if idx[-1] != n - 1:
        idx.append(n - 1)          # 一定包含最後一天，圖和表格才會對得上
    return idx


def write_results2(df, curves, periods):
    any_curve = next(iter(curves.values()))
    idx = sample_idx(len(any_curve))
    labels = [any_curve.index[i].strftime("%Y-%m-%d") for i in idx]
    datasets = [{"label": n, "data": [round(float(c.values[i])) for i in idx],
                 "borderWidth": 1.5, "pointRadius": 0} for n, c in curves.items()]
    rows1 = ""
    for i, (n, r) in enumerate(df.iterrows(), 1):
        rows1 += (f"<tr><td>{i}. {n}</td><td>{r['總報酬']*100:.1f}%</td><td>{r['年化報酬']*100:.1f}%</td>"
                  f"<td>{r['最大回撤']*100:.1f}%</td><td>{r['夏普值']:.2f}</td><td>{int(r['交易次數'])}</td></tr>")
    head2 = "".join(f"<th>{l}</th>" for l, _, _ in PERIODS)
    rows2 = ""
    for n in df.index:
        cells = ""
        for st in periods[n]:
            cells += "<td>—</td>" if st is None else (
                f"<td>{st['報酬']*100:.0f}% <span class='note'>(回撤 {st['最大回撤']*100:.0f}%, 夏普 {st['夏普']:.2f})</span></td>")
        rows2 += f"<tr><td>{n}</td>{cells}</tr>"
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>台股機器人實戰版</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{CSS}</style>
<h2>台股機器人績效排行榜（實戰版）</h2>
<p class="note">每個機器人最多同時持有 {MAX_HOLD} 檔（每檔 1/{MAX_HOLD} 資金），已計入手續費、證交稅、單邊滑價 {SLIPPAGE*100:.1f}%，空手資金年息 {CASH_YIELD*100:.0f}%。
同時有訊號太多時，挑 60 日動能最強的。</p>
<table><tr><th>機器人</th><th>總報酬</th><th>年化</th><th>最大回撤</th><th>夏普</th><th>買進次數</th></tr>{rows1}</table>
<h3>分時段表現</h3><table><tr><th>機器人</th>{head2}</tr>{rows2}</table>
<h3>資金曲線</h3><canvas id="c" height="120"></canvas>
<p class="note">回測不代表未來績效。清單為現存股票，有存活者偏差；已持有部位每日再平衡為等權重，未計其成本。</p>
{chart_script('c', labels, datasets)}</html>"""
    with open("results2.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\n已產生 results2.html，用瀏覽器打開查看。")


# =====================================================================
# 第 3 部分：每日模擬盤（盤後產生訂單，隔天開盤價成交）
# =====================================================================
def _split_ohlcv(raw, chunk):
    out = {}
    for k in ["Close", "Open", "Volume"]:
        if isinstance(raw.columns, pd.MultiIndex):
            out[k] = raw[k]
        else:
            out[k] = raw[[k]].rename(columns={k: chunk[0]})
    return out


def download_recent(tickers, days=420):
    import yfinance as yf
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    parts = {"Close": [], "Open": [], "Volume": []}
    print(f"下載最近 {days} 天資料：{len(tickers)} 檔（分批，約需數分鐘）...")
    for i in range(0, len(tickers), tb.CHUNK):
        chunk = tickers[i:i + tb.CHUNK]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(chunk, start=start, auto_adjust=True, progress=False,
                                  group_by="column", threads=True)
                break
            except Exception as e:
                print(f"  批次失敗（第 {attempt + 1} 次）：{e}")
                time.sleep(5)
        if raw is None or raw.empty:
            continue
        sp = _split_ohlcv(raw, chunk)
        for k in parts:
            parts[k].append(sp[k])
        print(f"  已完成 {min(i + tb.CHUNK, len(tickers))}/{len(tickers)}")
        time.sleep(1)
    frames = []
    for k in ["Close", "Open", "Volume"]:
        f = pd.concat(parts[k], axis=1)
        f = f.loc[:, ~f.columns.duplicated()]
        if getattr(f.index, "tz", None) is not None:
            f.index = f.index.tz_localize(None)
        frames.append(f.dropna(how="all").sort_index())
    return frames


def new_bot():
    return {"cash": float(tb.INIT_CASH), "positions": {}, "pending": None,
            "equity_hist": {}, "trades": []}


def fill_orders(bot, pend, opn_row, date_s, slip=SLIPPAGE):
    """用成交日的開盤價成交：先賣後買。停牌/沒開盤價的單直接略過。"""
    for t in pend["sells"]:
        pos = bot["positions"].get(t)
        p = opn_row.get(t, np.nan)
        if pos is None or not (p > 0):
            continue
        px_ = float(p) * (1 - slip)
        gross = pos["shares"] * px_
        fee = gross * tb.SELL_FEE
        bot["cash"] += gross - fee
        pnl = gross - fee - pos["shares"] * pos["cost"] * (1 + tb.BUY_FEE)
        bot["trades"].append({"date": date_s, "side": "賣", "ticker": t, "shares": pos["shares"],
                              "price": round(px_, 2), "pnl": round(pnl)})
        del bot["positions"][t]
    for t in pend["buys"]:
        p = opn_row.get(t, np.nan)
        if not (p > 0) or t in bot["positions"]:
            continue
        px_ = float(p) * (1 + slip)
        budget = min(pend["slot"], bot["cash"])
        shares = int(budget // (px_ * (1 + tb.BUY_FEE)))
        if shares <= 0:
            continue
        cost = shares * px_
        bot["cash"] -= cost * (1 + tb.BUY_FEE)
        bot["positions"][t] = {"shares": shares, "cost": px_}
        bot["trades"].append({"date": date_s, "side": "買", "ticker": t, "shares": shares,
                              "price": round(px_, 2), "pnl": None})


def decide(fn, bot, close, elig, asof, equity):
    """依最新收盤算訊號，產生明天開盤要執行的訂單。"""
    held = set(bot["positions"])
    sells, keep, cands = [], set(), []
    for t in close.columns:
        if t not in held and t not in elig:
            continue
        s = close[t].dropna()
        if len(s) < 100 or s.index[-1] != asof:      # 今天沒報價（停牌等）→ 不動作
            if t in held:
                keep.add(t)
            continue
        sig = int(fn(s).iloc[-1])
        if t in held:
            (keep.add(t) if sig else sells.append(t))
        elif sig:
            mom = float(s.iloc[-1] / s.iloc[-61] - 1) if len(s) > 61 else -1e9
            cands.append((mom, t))
    free = MAX_HOLD - len(keep)
    cands.sort(reverse=True)
    buys = [t for _, t in cands[:max(free, 0)]]
    return {"date": asof.strftime("%Y-%m-%d"), "sells": sells, "buys": buys,
            "slot": equity / MAX_HOLD}


def paper_step(state, close, opn, vol, bench_close=None):
    asof = close.index[-1]
    asof_s = asof.strftime("%Y-%m-%d")
    if state.get("last_processed") == asof_s:
        return False
    last = close.ffill().iloc[-1]
    elig = {t for t in close.columns
            if close[t].notna().sum() >= 100 and (close[t] * vol[t]).tail(60).mean() >= tb.MIN_TURNOVER}
    if not state.get("start_date"):
        state["start_date"] = asof_s
    for name, fn in tb.BOTS.items():
        if fn is tb.s_buy_hold:
            continue
        bot = state["bots"].setdefault(name, new_bot())
        pend = bot.get("pending")
        if pend and pend["date"] < asof_s:
            later = close.index[close.index > pd.Timestamp(pend["date"])]
            if len(later):
                fill_orders(bot, pend, opn.loc[later[0]], later[0].strftime("%Y-%m-%d"))
                bot["pending"] = None
        equity = bot["cash"] + sum(
            p["shares"] * (float(last.get(t)) if pd.notna(last.get(t, np.nan)) else p["cost"])
            for t, p in bot["positions"].items())
        bot["equity_hist"][asof_s] = round(equity)
        bot["pending"] = decide(fn, bot, close, elig, asof, equity)
    if bench_close is not None and asof in bench_close.index:
        if not state.get("bench"):
            state["bench"] = {"base": float(bench_close.loc[asof]), "hist": {}}
        b = state["bench"]
        b["hist"][asof_s] = round(tb.INIT_CASH * float(bench_close.loc[asof]) / b["base"])
    state["last_processed"] = asof_s
    return True


def load_state():
    if os.path.exists(PAPER_FILE):
        with open(PAPER_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"start_date": None, "last_processed": None, "bots": {}, "bench": None}


def save_state(state):
    tmp = PAPER_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)
    os.replace(tmp, PAPER_FILE)      # 先寫暫存檔再取代，避免寫到一半當機壞檔


def write_paper_html(state, names):
    nm = lambda t: f"{t.split('.')[0]} {names.get(t, '')}".strip()
    bots = state["bots"]
    dates = sorted({d for b in bots.values() for d in b["equity_hist"]})
    datasets = []
    for n, b in bots.items():
        datasets.append({"label": n, "data": [b["equity_hist"].get(d) for d in dates],
                         "borderWidth": 1.5, "spanGaps": True})
    bh = (state.get("bench") or {}).get("hist")
    if bh:
        datasets.append({"label": "📌 0050 買進持有", "data": [bh.get(d) for d in dates],
                         "borderWidth": 2, "borderDash": [6, 4], "spanGaps": True})
    rows, pend_rows, held_rows, alltr = "", "", "", []
    board = []
    for n, b in bots.items():
        eq = list(b["equity_hist"].values())[-1] if b["equity_hist"] else tb.INIT_CASH
        board.append((eq, n, b))
    for i, (eq, n, b) in enumerate(sorted(board, key=lambda x: -x[0]), 1):
        ret = eq / tb.INIT_CASH - 1
        rows += (f"<tr><td>{i}. {n}</td><td>{eq:,.0f}</td><td>{ret*100:+.2f}%</td>"
                 f"<td>{len(b['positions'])}</td><td>{b['cash']:,.0f}</td><td>{len(b['trades'])}</td></tr>")
        p = b.get("pending")
        if p:
            pend_rows += (f"<tr><td>{n}</td><td style='text-align:left'>買：{'、'.join(nm(t) for t in p['buys']) or '—'}"
                          f"<br>賣：{'、'.join(nm(t) for t in p['sells']) or '—'}</td></tr>")
        held_rows += (f"<tr><td>{n}</td><td style='text-align:left'>"
                      f"{'、'.join(nm(t) for t in b['positions']) or '（空手）'}</td></tr>")
        alltr += [dict(t, bot=n) for t in b["trades"]]
    alltr.sort(key=lambda x: x["date"], reverse=True)
    tr_rows = "".join(
        f"<tr><td>{t['date']}</td><td>{t['bot']}</td><td>{t['side']}</td><td>{nm(t['ticker'])}</td>"
        f"<td>{t['shares']}</td><td>{t['price']}</td><td>{'' if t['pnl'] is None else format(t['pnl'], ',')}</td></tr>"
        for t in alltr[:40])
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>台股機器人模擬盤</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{CSS}</style>
<h2>台股機器人每日模擬盤</h2>
<p class="note">起始日 {state.get('start_date')}，最近更新 {state.get('last_processed')}。每個機器人 {tb.INIT_CASH:,} 模擬資金，最多 {MAX_HOLD} 檔；
盤後產生訂單，隔天開盤價（含滑價 {SLIPPAGE*100:.1f}%、手續費、證交稅）成交。這是前瞻模擬，不會下真實單。</p>
<table><tr><th>機器人</th><th>目前權益</th><th>報酬</th><th>持股數</th><th>現金</th><th>成交筆數</th></tr>{rows}</table>
<canvas id="c" height="110"></canvas>
<h3>明天開盤預計執行</h3><table>{pend_rows}</table>
<h3>目前持股</h3><table>{held_rows}</table>
<h3>最近成交（最多 40 筆）</h3>
<table><tr><th>日期</th><th>機器人</th><th>買賣</th><th>股票</th><th>股數</th><th>成交價</th><th>損益</th></tr>{tr_rows}</table>
<p class="note">資料來自 Yahoo Finance（還原股價，股息以還原價近似）。累積幾個月之後，這份績效才有參考價值。</p>
{chart_script('c', dates, datasets)}</html>"""
    with open("paper_dashboard.html", "w", encoding="utf-8") as f:
        f.write(html)


def run_paper():
    tickers = tb.get_tickers()
    names = {}
    if os.path.exists("stock_list.csv"):
        sl = pd.read_csv("stock_list.csv", dtype=str)
        names = dict(zip(sl["ticker"], sl["name"]))
    close, opn, vol = download_recent(tickers)
    if close.empty:
        sys.exit("下載不到資料，請檢查網路。")
    # 如果現在還沒收盤，今天那根 K 棒是不完整的，要丟掉
    now_tw = datetime.now(timezone.utc) + timedelta(hours=8)
    if close.index[-1].date() == now_tw.date() and now_tw.hour * 60 + now_tw.minute < 14 * 60 + 30:
        print("目前還沒收盤（或資料未完整），忽略今天的資料。")
        close, opn, vol = close.iloc[:-1], opn.iloc[:-1], vol.iloc[:-1]
    bench = load_bench(close.index)
    state = load_state()
    if paper_step(state, close, opn, vol, bench):
        save_state(state)
        write_paper_html(state, names)
        print(f"\n模擬盤已更新到 {state['last_processed']}。用瀏覽器打開 paper_dashboard.html 查看。")
        for n, b in state["bots"].items():
            eq = list(b["equity_hist"].values())[-1]
            p = b["pending"]
            print(f"  {n}: 權益 {eq:,.0f}（{(eq / tb.INIT_CASH - 1) * 100:+.2f}%），持股 {len(b['positions'])}，"
                  f"明天預計 買 {len(p['buys'])} / 賣 {len(p['sells'])}")
    else:
        print(f"已經是最新（{state['last_processed']}），今天沒有新的交易日資料。")


# =====================================================================
if __name__ == "__main__":
    if "--paper-reset" in sys.argv:
        if os.path.exists(PAPER_FILE):
            os.remove(PAPER_FILE)
        print("已清除模擬盤紀錄。")
    elif "--paper" in sys.argv:
        run_paper()
    else:
        res, cur, per = run_backtest2("--demo" in sys.argv)
        board = print_backtest2(res, per)
        write_results2(board, cur, per)