"""
tw_bots7.py — 週線 RSI 策略的歷史回測（2018 ~ 現在），並和既有策略、0050 對照
需與 tw_bots.py、tw_bots2.py ~ tw_bots5.py 放在同一個資料夾。

  python tw_bots7.py            # 真實資料 → results7.html
  python tw_bots7.py --demo     # 模擬資料測試流程
  python tw_bots7.py --refresh  # 重新下載資料

規則（週線 RSI，Wilder 平滑）：
  版本 A「RSI5 > RSI60」：週線 RSI(5) 大於週線 RSI(60) 進場；小於就出場
  版本 B「RSI5 > 60」  ：週線 RSI(5) 大於 60 進場；小於 60 就出場
  每個版本再分兩種判斷時點：
    每日更新   ：每天用「本週目前收盤價」算出這一週的 RSI（和看週線圖、盤中那根 K 棒一樣）
    週五收盤確認：只在每週最後一個交易日收盤後才更新訊號（交易少、較慢）
  都是收盤出訊號，沿用 tw_bots2.simulate 的規則（最多 30 檔、60 日動能排序、手續費、滑價）。
注意：週線 RSI(60) 需要約 60 週（一年多）的歷史才算得出來，所以 RSI60 版本在回測最前面一年左右不會有訊號。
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
import tw_bots3 as t3
import tw_bots4 as t4
import tw_bots5 as t5

THR = 60.0
N_FAST, N_SLOW = 5, 60


# ---------------------------------------------------------------------
# 週線 RSI
# ---------------------------------------------------------------------
def _wstate(c, n):
    """每週(以週五為標籤)收盤、Wilder 平均漲/跌幅。"""
    lab = c.index.to_period("W-FRI").end_time.normalize()
    wc = c.groupby(lab).last()
    d = wc.diff()
    ag = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    al = (-d).clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return lab, wc, ag, al


def _rsi(ag, al):
    tot = ag + al
    return pd.Series(np.where(tot == 0, 50.0, 100 * ag / tot), index=ag.index)


def rsi_weekly(c, n):
    """已完成各週的週線 RSI（index = 週五標籤）。"""
    _, _, ag, al = _wstate(c, n)
    return _rsi(ag, al)


def rsi_forming(c, n):
    """每個交易日：用上週(含)以前已完成的週線狀態 + 本週目前收盤，算出『本週這根 K 棒』的 RSI。
    週最後一個交易日的值等於 rsi_weekly 在該週的值。沒有用到未來資料。"""
    lab, wc, ag, al = _wstate(c, n)
    key = pd.Index(lab)
    prev_close = wc.shift(1).reindex(key).values
    ag0 = ag.shift(1).reindex(key).values
    al0 = al.shift(1).reindex(key).values
    chg = c.values - prev_close
    ag_d = (ag0 * (n - 1) + np.maximum(chg, 0)) / n
    al_d = (al0 * (n - 1) + np.maximum(-chg, 0)) / n
    tot = ag_d + al_d
    return pd.Series(np.where(tot == 0, 50.0, 100 * ag_d / tot), index=c.index)


def make_rsi(mode, forming):
    """mode='cross'：RSI5 > RSI60；mode='thr'：RSI5 > 60。"""
    def fn(c, v):
        if forming:
            f = rsi_forming(c, N_FAST)
            st = (f > rsi_forming(c, N_SLOW)) if mode == "cross" else (f > THR)
            return st.astype(int)
        wf = rsi_weekly(c, N_FAST)
        st = (wf > rsi_weekly(c, N_SLOW)) if mode == "cross" else (wf > THR)
        return st.astype(int).reindex(c.index, method="ffill").fillna(0).astype(int)
    return fn


RSI_VARIANTS = [
    ("週RSI5 > RSI60｜每日更新", make_rsi("cross", True)),
    ("週RSI5 > RSI60｜週五收盤確認", make_rsi("cross", False)),
    ("週RSI5 > 60｜每日更新", make_rsi("thr", True)),
    ("週RSI5 > 60｜週五收盤確認", make_rsi("thr", False)),
]
N_H, N_T, N_OR = "52週高點（原版）", "趨勢模板（原版）", "聯集 OR"


def run(demo=False):
    F = t2.load_demo_ohlcv() if demo else t2.load_real_ohlcv()
    C = F["Close"].sort_index()
    idx, cols = C.index, C.columns
    V = F["Volume"].reindex(index=idx, columns=cols)
    print(f"\n{C.shape[1]} 檔標的，{idx[0].date()} ~ {idx[-1].date()}")
    score = C.ffill().pct_change(60, fill_method=None)
    tier = t4.tier_slip(C, V)
    bench = t2.load_bench(idx, demo)

    sigs = {}
    sh = t3.build(t3.make_high52(), C, V)
    st = t3.build(t3.make_trend(), C, V)
    sigs[N_H], sigs[N_T], sigs[N_OR] = sh, st, sh | st
    for name, fn in RSI_VARIANTS:
        print(f"建立訊號：{name}")
        sigs[name] = t3.build(fn, C, V)
        first = sigs[name].any(axis=1)
        print(f"   第一個有訊號的日期：{first.idxmax().date() if first.any() else '無'}；"
              f"平均同時符合的股票數 {sigs[name].sum(axis=1).mean():.0f}")

    runs, order, pair = {}, [], {}
    for tag, slip in (("", t2.SLIPPAGE), (" @分級滑價", tier)):
        for name, sig in sigs.items():
            full = name + tag
            print(f"回測中：{full}")
            runs[full] = t5.simulate_z(C, sig, score, slip=slip)
            order.append(full)
            if name != N_H:
                pair[full] = N_H + tag

    dailies = {n: runs[n][0] for n in order}
    trades = {n: runs[n][1] for n in order}
    expo = {n: runs[n][2] for n in order}
    if bench is not None:
        bb = bench.reindex(idx).ffill().dropna()
        dailies["📌 0050 買進持有"] = bb.pct_change().fillna(0)
        trades["📌 0050 買進持有"], expo["📌 0050 買進持有"] = 1, 1.0

    curves, results, periods = {}, {}, {}
    for name, d in dailies.items():
        eq = tb.INIT_CASH * (1 + d).cumprod()
        curves[name] = eq
        results[name] = tb.metrics(eq, d, trades[name])
        results[name]["平均投入"] = expo[name]
        periods[name] = [t2.period_stats(d, s, e) for _, s, e in t2.PERIODS]
    return results, curves, periods, pair


def report(results, periods, pair):
    df = pd.DataFrame(results).T
    dl = t5.make_deltas(df, pair)
    print(f"\n===== 週線 RSI 策略 vs 既有策略（最多 {t2.MAX_HOLD} 檔；Δ 相對 {N_H}）=====")
    print(f"{'變體':<34}{'總報酬':>8}{'年化':>7}{'最大回撤':>9}{'夏普':>6}{'平均投入':>8}{'買進':>6}   Δ夏普 / Δ回撤pp   各時段Δ夏普")
    for n, r in df.iterrows():
        d = dl.get(n)
        tail = ""
        if d is not None:
            tail = f"   {d['夏普']:+.2f} / {d['回撤']*100:+.1f}      {t5.period_delta_text(periods, n, pair[n])}"
        print(f"{n:<30}{r['總報酬']*100:>7.0f}%{r['年化報酬']*100:>6.1f}%{r['最大回撤']*100:>8.1f}%{r['夏普值']:>6.2f}"
              f"{r['平均投入']*100:>7.0f}%{int(r['交易次數']):>6}{tail}")
    print("\n===== 分時段（報酬 / 最大回撤）=====")
    for n in df.index:
        parts = [f"{lb}: " + ("—" if s is None else f"{s['報酬']*100:.0f}% / {s['最大回撤']*100:.0f}%")
                 for (lb, _, _), s in zip(t2.PERIODS, periods[n])]
        print(f"{n}\n   " + "  |  ".join(parts))
    return df, dl


def write_html(df, dl, curves, periods, pair):
    ci = next(iter(curves.values()))
    idx = t2.sample_idx(len(ci))
    labels = [ci.index[i].strftime("%Y-%m-%d") for i in idx]
    show = [n for n in df.index if "@" not in n]
    datasets = [{"label": n, "data": [round(float(curves[n].values[i])) for i in idx],
                 "borderWidth": 1.5, "pointRadius": 0} for n in show]
    rows = ""
    for n, r in df.iterrows():
        d = dl.get(n)
        dtxt = ""
        if d is not None:
            dtxt = (f"{d['夏普']:+.2f} / {d['回撤']*100:+.1f}pp<br><span class='note'>"
                    f"各時段Δ夏普 {t5.period_delta_text(periods, n, pair[n])}</span>")
        rows += (f"<tr><td>{n}</td><td>{r['總報酬']*100:.0f}%</td><td>{r['年化報酬']*100:.1f}%</td>"
                 f"<td>{r['最大回撤']*100:.1f}%</td><td>{r['夏普值']:.2f}</td><td>{r['平均投入']*100:.0f}%</td>"
                 f"<td>{int(r['交易次數'])}</td><td>{dtxt}</td></tr>")
    head2 = "".join(f"<th>{l}</th>" for l, _, _ in t2.PERIODS)
    rows2 = ""
    for n in df.index:
        cells = "".join("<td>—</td>" if s is None else
                        f"<td>{s['報酬']*100:.0f}% <span class='note'>(回撤 {s['最大回撤']*100:.0f}%, 夏普 {s['夏普']:.2f})</span></td>"
                        for s in periods[n])
        rows2 += f"<tr><td>{n}</td>{cells}</tr>"
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>週線 RSI 回測</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{t2.CSS}</style>
<h2>週線 RSI 策略歷史回測（2018 ~ 現在）</h2>
<p class="note">週線 RSI（Wilder）。「RSI5 &gt; RSI60」＝週線 RSI(5) 大於週線 RSI(60) 進場、小於出場；「RSI5 &gt; 60」＝週線 RSI(5) 大於 60 進場、小於 60 出場。
「每日更新」＝每天用本週目前收盤價算本週這根 K 棒；「週五收盤確認」＝只在每週最後一個交易日收盤後更新訊號。RSI60 需約 60 週歷史，回測最前面一年左右沒有訊號。
Δ欄＝相對「{N_H}」的 Δ夏普 / Δ最大回撤，小字為三個時段各自的Δ夏普。「@分級滑價」＝依 20 日均成交值分級的單邊滑價（≥10億 0.15%、≥3億 0.3%、≥1億 0.6%、其餘 1.0%）。</p>
<table><tr><th>變體</th><th>總報酬</th><th>年化</th><th>最大回撤</th><th>夏普</th><th>平均投入</th><th>買進次數</th><th>vs 52週高點原版</th></tr>{rows}</table>
<h3>分時段</h3><table><tr><th>變體</th>{head2}</tr>{rows2}</table>
<h3>資金曲線（標準滑價）</h3><canvas id="c" height="120"></canvas>
<p class="note">回測不代表未來績效。清單為現存股票，有存活者偏差。</p>
{t2.chart_script('c', labels, datasets)}</html>"""
    with open("results7.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\n已產生 results7.html")


if __name__ == "__main__":
    res, cur, per, pair = run("--demo" in sys.argv)
    board, dl = report(res, per, pair)
    write_html(board, dl, cur, per, pair)
