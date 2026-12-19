"""
tw_bots3.py — 量能 A/B 對照回測（需與 tw_bots.py、tw_bots2.py 放在同一個資料夾）

  python tw_bots3.py            # 真實資料（會用 ohlcv_cache.pkl，沒有就下載）→ results3.html
  python tw_bots3.py --demo     # 模擬資料測試流程
  python tw_bots3.py --refresh  # 重新下載資料

只改「訊號」，撮合/手續費/滑價/30 檔上限/動能排序全部沿用 tw_bots2.simulate，
所以每個變體和原版的差異就是你加的那個條件，一次只改一個變數。
研究工具，不是投資建議。
"""
import os
import sys

import numpy as np
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
import tw_bots as tb
import tw_bots2 as t2

LIQ_TURNOVER = 5e7        # 20 日均成交值門檻：5000 萬
EXIT_HARD = 0.95          # 量能確認出場時的保底：收盤 < 50MA*0.95 無論量大小一律出場


# ---------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------
def _state(enter, leave, index):
    """進場/出場狀態機（和原版 s_high52 同邏輯）。"""
    pos, out = 0, []
    for e, x in zip(np.asarray(enter, bool), np.asarray(leave, bool)):
        if pos == 0 and e:
            pos = 1
        elif pos == 1 and x:
            pos = 0
        out.append(pos)
    return pd.Series(out, index=index)


def _surge(v, vma50, mult, days=5):
    """近 days 日內曾出現 >= mult 倍 50 日均量。"""
    return (v >= mult * vma50).astype(float).rolling(days).max() > 0


def _updown(c, v, n=20):
    """近 n 日上漲日總量 > 下跌日總量。"""
    d = c.diff()
    up = v.where(d > 0, 0.0).rolling(n).sum()
    dn = v.where(d < 0, 0.0).rolling(n).sum()
    return up > dn


def _liq(c, v):
    return (c * v).rolling(20).mean() >= LIQ_TURNOVER


# ---------------------------------------------------------------------
# 策略工廠
# ---------------------------------------------------------------------
def make_high52(surge=None, udvol=False, liq=False, vol_exit=False, near=0.95):
    def fn(c, v):
        hi = c.rolling(250, min_periods=200).max()
        ma50 = c.rolling(50).mean()
        vma50 = v.rolling(50).mean()
        enter = (c >= near * hi) & (c > ma50)
        if surge:
            enter &= _surge(v, vma50, surge)
        if udvol:
            enter &= _updown(c, v)
        if liq:
            enter &= _liq(c, v)
        leave = c < ma50
        if vol_exit:   # 跌破 50MA 且量不萎縮才算有效跌破；深跌（<95%）保底直接出
            leave = ((c < ma50) & (v >= vma50)) | (c < EXIT_HARD * ma50)
        return _state(enter.values, leave.values, c.index)
    return fn


def make_trend(vol_ok=False, udvol=False, liq=False):
    def fn(c, v):
        base = t2.s_trend(c).astype(bool)
        enter = base.copy()
        if vol_ok:    # 近 20 日均量不低於 50 日均量（量能沒有枯竭）
            enter &= v.rolling(20).mean() >= v.rolling(50).mean()
        if udvol:
            enter &= _updown(c, v)
        if liq:
            enter &= _liq(c, v)
        # 進場要過量能濾網，但續抱只看原本的趨勢模板，避免量縮就被洗出去
        return _state(enter.values, (~base).values, c.index)
    return fn


H, T = "🏔️ 52週高點", "📐 趨勢模板"
# (家族, 名稱, 函式, 是否套大盤濾網[0050>200MA])
VARIANTS = [
    (H, "原版", make_high52(), False),
    (H, "+突破量 1.3x", make_high52(surge=1.3), False),
    (H, "+突破量 1.5x", make_high52(surge=1.5), False),
    (H, "+突破量 2.0x", make_high52(surge=2.0), False),
    (H, "+上漲量>下跌量", make_high52(udvol=True), False),
    (H, "+流動性≥5000萬", make_high52(liq=True), False),
    (H, "+量能確認出場", make_high52(vol_exit=True), False),
    (H, "+大盤濾網", make_high52(), True),
    (H, "組合：突破量1.5x+流動性", make_high52(surge=1.5, liq=True), False),
    (H, "組合：突破量1.5x+流動性+大盤濾網", make_high52(surge=1.5, liq=True), True),
    (T, "原版", make_trend(), False),
    (T, "+量能不萎縮", make_trend(vol_ok=True), False),
    (T, "+上漲量>下跌量", make_trend(udvol=True), False),
    (T, "+流動性≥5000萬", make_trend(liq=True), False),
    (T, "+大盤濾網", make_trend(), True),
    (T, "組合：量能不萎縮+流動性", make_trend(vol_ok=True, liq=True), False),
    (T, "組合：量能不萎縮+流動性+大盤濾網", make_trend(vol_ok=True, liq=True), True),
]


def build(fn, C, V):
    cols = {}
    for t in C.columns:
        c = C[t].dropna()
        v = V[t].reindex(c.index).fillna(0.0)
        cols[t] = fn(c, v)
    return pd.DataFrame(cols).reindex(C.index).ffill().fillna(0).astype(bool)


# ---------------------------------------------------------------------
def run(demo=False):
    F = t2.load_demo_ohlcv() if demo else t2.load_real_ohlcv()
    C = F["Close"].sort_index()
    V = F["Volume"].reindex(index=C.index, columns=C.columns)
    print(f"\n{C.shape[1]} 檔標的，{C.index[0].date()} ~ {C.index[-1].date()}")
    score = C.ffill().pct_change(60, fill_method=None)
    bench = t2.load_bench(C.index, demo)
    mkt = None
    if bench is not None:
        mkt = (bench > bench.rolling(200).mean()).reindex(C.index).ffill().fillna(False).astype(bool).values
    else:
        print("[警告] 沒有 0050 資料，大盤濾網變體會一直空手。")

    dailies, trades, fam = {}, {}, {}
    for family, name, fn, use_mkt in VARIANTS:
        full = f"{family}｜{name}"
        print(f"回測中：{full}")
        sig = build(fn, C, V)
        if use_mkt:
            m = mkt if mkt is not None else np.zeros(len(C), bool)
            sig = pd.DataFrame(sig.values & m[:, None], index=sig.index, columns=sig.columns)
        dailies[full], trades[full] = t2.simulate(C, sig, score)
        fam[full] = family
    if bench is not None:
        b = bench.reindex(C.index).ffill().dropna()
        dailies["📌 0050 買進持有"] = b.pct_change().fillna(0)
        trades["📌 0050 買進持有"] = 1

    curves, results, periods = {}, {}, {}
    for name, d in dailies.items():
        eq = tb.INIT_CASH * (1 + d).cumprod()
        curves[name] = eq
        results[name] = tb.metrics(eq, d, trades[name])
        periods[name] = [t2.period_stats(d, s, e) for _, s, e in t2.PERIODS]
    return results, curves, periods, fam


def deltas(df, fam):
    """每個變體相對於同家族「原版」的差異。"""
    base = {f: f"{f}｜原版" for f in (H, T)}
    out = {}
    for n in df.index:
        f = fam.get(n)
        if f is None or n == base[f]:
            out[n] = None
            continue
        b, r = df.loc[base[f]], df.loc[n]
        out[n] = {"報酬": r["總報酬"] - b["總報酬"], "回撤": r["最大回撤"] - b["最大回撤"],
                  "夏普": r["夏普值"] - b["夏普值"], "次數": r["交易次數"] / max(b["交易次數"], 1) - 1}
    return out


def report(results, periods, fam):
    df = pd.DataFrame(results).T
    order = [f"{f}｜{n}" for f, n, _, _ in VARIANTS] + [n for n in df.index if n not in fam]
    df = df.loc[[n for n in order if n in df.index]]
    dl = deltas(df, fam)

    print(f"\n===== 量能 A/B（最多 {t2.MAX_HOLD} 檔、滑價 {t2.SLIPPAGE*100:.1f}%/邊）=====")
    print(f"{'變體':<44}{'總報酬':>9}{'年化':>8}{'最大回撤':>9}{'夏普':>6}{'買進':>7}   vs 原版(Δ夏普 / Δ回撤pp / 交易次數變化)")
    for n, r in df.iterrows():
        d = dl.get(n)
        tail = "" if d is None else f"   {d['夏普']:+.2f} / {d['回撤']*100:+.1f} / {d['次數']*100:+.0f}%"
        print(f"{n:<40}{r['總報酬']*100:>8.0f}%{r['年化報酬']*100:>7.1f}%{r['最大回撤']*100:>8.1f}%"
              f"{r['夏普值']:>6.2f}{int(r['交易次數']):>7}{tail}")
    print("\n===== 分時段（報酬 / 最大回撤）=====")
    for n in df.index:
        parts = []
        for (label, _, _), st in zip(t2.PERIODS, periods[n]):
            parts.append(f"{label}: " + ("—" if st is None else f"{st['報酬']*100:.0f}% / {st['最大回撤']*100:.0f}%"))
        print(f"{n}\n   " + "  |  ".join(parts))
    return df, dl


def write_html(df, dl, curves, periods):
    keep = [n for n in df.index if ("原版" in n or "組合" in n or "0050" in n)]
    any_curve = next(iter(curves.values()))
    idx = t2.sample_idx(len(any_curve))
    labels = [any_curve.index[i].strftime("%Y-%m-%d") for i in idx]
    datasets = [{"label": n, "data": [round(float(curves[n].values[i])) for i in idx],
                 "borderWidth": 1.5, "pointRadius": 0} for n in keep]
    rows = ""
    for n, r in df.iterrows():
        d = dl.get(n)
        dtxt = "" if d is None else (f"{d['夏普']:+.2f} / {d['回撤']*100:+.1f}pp / {d['次數']*100:+.0f}%")
        rows += (f"<tr><td>{n}</td><td>{r['總報酬']*100:.0f}%</td><td>{r['年化報酬']*100:.1f}%</td>"
                 f"<td>{r['最大回撤']*100:.1f}%</td><td>{r['夏普值']:.2f}</td><td>{int(r['交易次數'])}</td><td>{dtxt}</td></tr>")
    head2 = "".join(f"<th>{l}</th>" for l, _, _ in t2.PERIODS)
    rows2 = ""
    for n in df.index:
        cells = "".join("<td>—</td>" if st is None else
                        f"<td>{st['報酬']*100:.0f}% <span class='note'>(回撤 {st['最大回撤']*100:.0f}%, 夏普 {st['夏普']:.2f})</span></td>"
                        for st in periods[n])
        rows2 += f"<tr><td>{n}</td>{cells}</tr>"
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>量能 A/B 回測</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{t2.CSS}</style>
<h2>量能 A/B 對照回測</h2>
<p class="note">一次只改一個條件；撮合、成本、滑價、30 檔上限、60 日動能排序都和 tw_bots2 相同。最後一欄為相對同家族原版的 Δ夏普 / Δ最大回撤 / 買進次數變化。</p>
<table><tr><th>變體</th><th>總報酬</th><th>年化</th><th>最大回撤</th><th>夏普</th><th>買進次數</th><th>vs 原版</th></tr>{rows}</table>
<h3>分時段</h3><table><tr><th>變體</th>{head2}</tr>{rows2}</table>
<h3>資金曲線（原版 vs 組合）</h3><canvas id="c" height="120"></canvas>
<p class="note">回測不代表未來績效。清單為現存股票，有存活者偏差；請看「差異」而非絕對報酬。</p>
{t2.chart_script('c', labels, datasets)}</html>"""
    with open("results3.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\n已產生 results3.html")


if __name__ == "__main__":
    res, cur, per, fam = run("--demo" in sys.argv)
    board, dl = report(res, per, fam)
    write_html(board, dl, cur, per)
