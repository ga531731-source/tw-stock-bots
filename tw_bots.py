"""
台股多機器人回測 + 績效排行榜
用法：
    pip install yfinance pandas numpy lxml requests
    python tw_bots.py            # 抓全部上市櫃股票（排除 ETF）
    python tw_bots.py --refresh  # 重新抓清單與股價

    python tw_bots.py --demo     # 用模擬資料測試（不需網路）
執行後會印出排行榜，並產生 results.html（用瀏覽器打開看資金曲線）。

注意：這是回測，不是投資建議。過去表現不代表未來。
"""
import sys
import json
import numpy as np
import pandas as pd

# ====== 設定 ======
import os
import re
import time
from io import StringIO

START = "2018-01-01"
INIT_CASH = 1_000_000           # 每個機器人的初始資金（模擬）
BUY_FEE = 0.001425              # 買進手續費
SELL_FEE = 0.001425 + 0.003     # 賣出手續費 + 證交稅
MIN_TURNOVER = 5_000_000        # 流動性過濾：近 60 日平均成交金額（台幣）低於此值就排除
MIN_DAYS = 250                  # 至少要有這麼多天的資料
CHUNK = 100                     # 每批下載幾檔
DEMO_N = 1700                   # --demo 模式產生幾檔模擬股票


# ====== 股票清單（上市 + 上櫃，只留「股票」，排除 ETF 等）======
def fetch_stock_list(refresh=False):
    """從證交所 ISIN 頁面抓上市/上櫃清單。
    頁面是依「有價證券別」分段的（股票、ETF、受益憑證、存託憑證、特別股、權證…），
    只保留「股票」那一段，ETF 自然就被排除了。"""
    cache = "stock_list.csv"
    if os.path.exists(cache) and not refresh:
        df = pd.read_csv(cache, dtype=str)
        return df
    import requests
    rows = []
    for mode, suffix, market in [(2, ".TW", "上市"), (4, ".TWO", "上櫃")]:
        url = f"https://isin.twse.com.tw/isin/C_public.jsp?strMode={mode}"
        resp = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        html = resp.content.decode("big5", errors="ignore")
        tbl = pd.read_html(StringIO(html), header=None)[0]
        section = None
        for _, r in tbl.iterrows():
            vals = [str(v) for v in r.values]
            if len(set(vals)) == 1:          # 整列內容相同 = 分段標題列（colspan）
                section = vals[0].strip()
                continue
            if section != "股票":
                continue
            first = vals[0]
            if "\u3000" not in first:
                continue
            code, name = first.split("\u3000", 1)
            code = code.strip()
            if re.fullmatch(r"\d{4}", code) and not code.startswith("00"):
                rows.append({"code": code, "name": name.strip(),
                             "ticker": code + suffix, "market": market})
    df = pd.DataFrame(rows).drop_duplicates("ticker")
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    print(f"股票清單：上市 {int((df.market == '上市').sum())} 檔、"
          f"上櫃 {int((df.market == '上櫃').sum())} 檔（已排除 ETF）")
    return df


def get_tickers():
    # 若同資料夾有 tickers.txt（一行一個代號），優先使用，方便自訂小清單
    if os.path.exists("tickers.txt"):
        codes = [l.strip() for l in open("tickers.txt", encoding="utf-8") if l.strip()]
        return [c if "." in c else c + ".TW" for c in codes]
    return list(fetch_stock_list("--refresh" in sys.argv)["ticker"])


# ====== 資料 ======
def load_real():
    import yfinance as yf
    cache = "price_cache.pkl"
    if os.path.exists(cache) and "--refresh" not in sys.argv:
        print("使用快取資料（要重新下載請加 --refresh）")
        return pd.read_pickle(cache)

    tickers = get_tickers()
    print(f"準備下載 {len(tickers)} 檔，分批進行，約需數分鐘...")
    closes, vols = [], []
    for i in range(0, len(tickers), CHUNK):
        chunk = tickers[i:i + CHUNK]
        for attempt in range(3):
            try:
                raw = yf.download(chunk, start=START, auto_adjust=True,
                                  progress=False, group_by="column", threads=True)
                break
            except Exception as e:
                print(f"  批次失敗（第 {attempt + 1} 次）：{e}")
                time.sleep(5)
        else:
            continue
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            closes.append(raw["Close"])
            vols.append(raw["Volume"])
        else:  # 只有一檔時
            closes.append(raw[["Close"]].rename(columns={"Close": chunk[0]}))
            vols.append(raw[["Volume"]].rename(columns={"Volume": chunk[0]}))
        print(f"  已完成 {min(i + CHUNK, len(tickers))}/{len(tickers)}")
        time.sleep(1)

    close = pd.concat(closes, axis=1)
    vol = pd.concat(vols, axis=1)
    close = close.loc[:, ~close.columns.duplicated()]
    vol = vol.loc[:, ~vol.columns.duplicated()]

    data, dropped = {}, {"資料不足": 0, "流動性不足": 0}
    for t in close.columns:
        c = close[t].dropna()
        if len(c) < MIN_DAYS:
            dropped["資料不足"] += 1
            continue
        turnover = (close[t] * vol[t]).dropna().tail(60).mean()
        if not turnover >= MIN_TURNOVER:
            dropped["流動性不足"] += 1
            continue
        data[t] = c
    print(f"可用標的 {len(data)} 檔；排除：{dropped}")
    pd.to_pickle(data, cache)
    return data


def load_demo():
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2018-01-01", "2025-12-31")
    data = {}
    for i in range(DEMO_N):
        r = rng.normal(0.0003, 0.02, len(idx))
        s = pd.Series(100 * np.exp(np.cumsum(r)), index=idx)
        start = int(rng.integers(0, len(idx) // 2)) if i % 5 == 0 else 0  # 模擬部分股票較晚上市
        data[f"{1000 + i}.TW"] = s.iloc[start:]
    return data


# ====== 策略：回傳「持倉訊號」序列 (1=持有, 0=空手) ======
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def s_buy_hold(c):
    return pd.Series(1, index=c.index)


def s_ma_cross(c, fast=20, slow=60):
    return (c.rolling(fast).mean() > c.rolling(slow).mean()).astype(int)


def s_momentum(c, n=60):
    return (c.pct_change(n) > 0).astype(int)


def s_breakout(c, n=20):
    hi = c.rolling(n).max().shift(1)
    lo = c.rolling(n // 2).min().shift(1)
    pos, out = 0, []
    for p, h, l in zip(c, hi, lo):
        if pd.notna(h) and p > h:
            pos = 1
        elif pd.notna(l) and p < l:
            pos = 0
        out.append(pos)
    return pd.Series(out, index=c.index)


def s_rsi_revert(c):
    r = rsi(c)
    pos, out = 0, []
    for v in r:
        if pd.notna(v):
            if v < 30:
                pos = 1
            elif v > 60:
                pos = 0
        out.append(pos)
    return pd.Series(out, index=c.index)


def s_bollinger(c, n=20, k=2):
    m, s = c.rolling(n).mean(), c.rolling(n).std()
    pos, out = 0, []
    for p, mm, ss in zip(c, m, s):
        if pd.notna(mm):
            if p < mm - k * ss:
                pos = 1
            elif p > mm:
                pos = 0
        out.append(pos)
    return pd.Series(out, index=c.index)


BOTS = {
    "📌 買進持有（對照組）": s_buy_hold,
    "🤖 均線黃金交叉 20/60": s_ma_cross,
    "🚀 動能 60 日": s_momentum,
    "📈 通道突破 20 日": s_breakout,
    "🔄 RSI 超賣反彈": s_rsi_revert,
    "🎯 布林通道均值回歸": s_bollinger,
}


# ====== 回測 ======
def backtest_one(close, signal):
    """收盤出訊號 → 隔天才持有（避免偷看未來）。回傳每日報酬。"""
    pos = signal.shift(1).fillna(0)
    ret = close.pct_change().fillna(0) * pos
    change = pos.diff().fillna(pos.iloc[0])
    cost = np.where(change > 0, BUY_FEE, 0) + np.where(change < 0, SELL_FEE, 0)
    return ret - cost, pos


def metrics(equity, daily, n_trades):
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    total = equity.iloc[-1] / equity.iloc[0] - 1
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1
    mdd = (equity / equity.cummax() - 1).min()
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else 0
    return {
        "總報酬": total, "年化報酬": cagr, "最大回撤": mdd,
        "夏普值": sharpe, "交易次數": int(n_trades),
    }


def run(data):
    """每檔股票用自己的資料各自回測，再把「當天有資料的股票」平均。"""
    idx = sorted(set().union(*[d.index for d in data.values()]))
    results, curves = {}, {}
    for name, fn in BOTS.items():
        rets, trades = {}, 0
        for t, close in data.items():
            sig = fn(close)
            r, pos = backtest_one(close, sig)
            rets[t] = r
            trades += int((pos.diff().fillna(0) > 0).sum())
        daily = pd.DataFrame(rets).reindex(idx).mean(axis=1, skipna=True).fillna(0)
        equity = INIT_CASH * (1 + daily).cumprod()
        results[name] = metrics(equity, daily, trades)
        curves[name] = equity
    print(f"\n共 {len(data)} 檔標的參與回測")
    return results, curves


# ====== 輸出 ======
def print_board(results):
    df = pd.DataFrame(results).T.sort_values("總報酬", ascending=False)
    show = df.copy()
    for c in ["總報酬", "年化報酬", "最大回撤"]:
        show[c] = (show[c] * 100).map("{:.1f}%".format)
    show["夏普值"] = show["夏普值"].map("{:.2f}".format)
    print("\n===== 績效排行榜（依總報酬）=====")
    print(show.to_string())
    return df


def write_html(df, curves):
    step = max(len(next(iter(curves.values()))) // 400, 1)
    labels = [d.strftime("%Y-%m-%d") for d in next(iter(curves.values())).index[::step]]
    datasets = [{"label": n, "data": [round(v) for v in c.values[::step]],
                 "borderWidth": 1.5, "pointRadius": 0} for n, c in curves.items()]
    rows = ""
    for i, (n, r) in enumerate(df.iterrows(), 1):
        rows += (f"<tr><td>{i}</td><td>{n}</td><td>{r['總報酬']*100:.1f}%</td>"
                 f"<td>{r['年化報酬']*100:.1f}%</td><td>{r['最大回撤']*100:.1f}%</td>"
                 f"<td>{r['夏普值']:.2f}</td><td>{int(r['交易次數'])}</td></tr>")
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<title>台股機器人績效排行榜</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>body{{font-family:sans-serif;max-width:960px;margin:24px auto;padding:0 12px}}
table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:right}}
td:nth-child(2),th:nth-child(2){{text-align:left}}</style>
<h2>台股機器人績效排行榜（回測，模擬資金 {INIT_CASH:,}）</h2>
<table><tr><th>名次</th><th>機器人</th><th>總報酬</th><th>年化</th><th>最大回撤</th><th>夏普</th><th>交易次數</th></tr>{rows}</table>
<canvas id="c" height="120"></canvas>
<p style="color:#888">回測不代表未來績效，已計入手續費與證交稅，未計滑價。</p>
<script>new Chart(document.getElementById('c'),{{type:'line',
data:{{labels:{json.dumps(labels)},datasets:{json.dumps(datasets, ensure_ascii=False)}}},
options:{{plugins:{{legend:{{position:'bottom'}}}}}}}});</script></html>"""
    with open("results.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\n已產生 results.html，用瀏覽器打開即可看資金曲線。")


if __name__ == "__main__":
    data = load_demo() if "--demo" in sys.argv else load_real()
    if not data:
        sys.exit("沒有抓到任何資料，請檢查網路或代號。")
    res, cur = run(data)
    board = print_board(res)
    write_html(board, cur)