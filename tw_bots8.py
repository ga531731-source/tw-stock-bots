"""
tw_bots8.py — 在「52週高點（原版）」與「趨勢模板（原版）」加上「5 日均量 > 1000 張」的回測（2018 ~ 現在）
需與 tw_bots.py、tw_bots2.py ~ tw_bots5.py 放在同一個資料夾。

  python tw_bots8.py            # 真實資料 → results8.html
  python tw_bots8.py --demo     # 模擬資料測試流程
  python tw_bots8.py --refresh  # 重新下載資料

每個策略三個版本：
  原版                   ：不加條件
  +5日均量>1000張（進場）：只在「進場那天」檢查，之後持有照原版規則出場
  +5日均量>1000張（持有）：進場和持有期間都要維持；5 日均量掉到 1000 張以下就出場（會多一個出場理由）
1 張 = 1000 股（Yahoo 的台股成交量單位是股）。5 日均量用當天收盤時已知的資料，沒有偷看未來。
每個都跑標準滑價與分級滑價；Δ 皆相對同策略的原版。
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

LOTS = 1000                       # 5 日均量門檻（張）
MIN_SHARES = LOTS * 1000          # 張 → 股


def vol_ok(v):
    return v.rolling(5).mean() > MIN_SHARES


def high52_entry(c, v):
    hi = c.rolling(250, min_periods=200).max()
    ma50 = c.rolling(50).mean()
    enter = (c >= 0.95 * hi) & (c > ma50) & vol_ok(v)
    return t3._state(enter.values, (c < ma50).values, c.index)


def trend_entry(c, v):
    base = t2.s_trend(c).astype(bool)
    enter = base & vol_ok(v)
    return t3._state(enter.values, (~base).values, c.index)


def hold_version(entry_fn):
    def fn(c, v):
        s = entry_fn(c, v).astype(bool) & vol_ok(v)
        return s.astype(int)
    return fn


N_H, N_T = "52週高點", "趨勢模板"
STRATS = [
    (N_H, t3.make_high52(), high52_entry),
    (N_T, t3.make_trend(), trend_entry),
]
SUFFIX_E, SUFFIX_H = "＋5日均量>1000張（進場）", "＋5日均量>1000張（持有）"


def run(demo=False):
    F = t2.load_demo_ohlcv() if demo else t2.load_real_ohlcv()
    C = F["Close"].sort_index()
    idx, cols = C.index, C.columns
    V = F["Volume"].reindex(index=idx, columns=cols)
    print(f"\n{C.shape[1]} 檔標的，{idx[0].date()} ~ {idx[-1].date()}")
    vpass = (V.rolling(5).mean() > MIN_SHARES)
    print(f"[條件] 5 日均量 > {LOTS} 張：平均每天有 {vpass.sum(axis=1).mean():.0f} 檔符合"
          f"（有報價的平均 {C.notna().sum(axis=1).mean():.0f} 檔，通過率 {vpass.values.sum()/max(C.notna().values.sum(),1)*100:.0f}%）")
    score = C.ffill().pct_change(60, fill_method=None)
    tier = t4.tier_slip(C, V)
    bench = t2.load_bench(idx, demo)

    sigs, base_of = {}, {}
    for name, orig_fn, entry_fn in STRATS:
        for label, fn in ((f"{name}（原版）", orig_fn),
                          (f"{name}{SUFFIX_E}", entry_fn),
                          (f"{name}{SUFFIX_H}", hold_version(entry_fn))):
            print(f"建立訊號：{label}")
            sigs[label] = t3.build(fn, C, V)
            base_of[label] = f"{name}（原版）"
            print(f"   平均每天持有訊號 {sigs[label].sum(axis=1).mean():.0f} 檔")

    runs, order, pair = {}, [], {}
    for tag, slip in (("", t2.SLIPPAGE), (" @分級滑價", tier)):
        for label, sig in sigs.items():
            full = label + tag
            print(f"回測中：{full}")
            runs[full] = t5.simulate_z(C, sig, score, slip=slip)
            order.append(full)
            if base_of[label] != label:
                pair[full] = base_of[label] + tag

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
    print(f"\n===== 加「5日均量>{LOTS}張」（最多 {t2.MAX_HOLD} 檔；Δ 相對同策略原版）=====")
    print(f"{'變體':<40}{'總報酬':>8}{'年化':>7}{'最大回撤':>9}{'夏普':>6}{'平均投入':>8}{'買進':>6}   Δ夏普 / Δ回撤pp   各時段Δ夏普")
    for n, r in df.iterrows():
        d = dl.get(n)
        tail = ""
        if d is not None:
            tail = f"   {d['夏普']:+.2f} / {d['回撤']*100:+.1f}      {t5.period_delta_text(periods, n, pair[n])}"
        print(f"{n:<34}{r['總報酬']*100:>7.0f}%{r['年化報酬']*100:>6.1f}%{r['最大回撤']*100:>8.1f}%{r['夏普值']:>6.2f}"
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
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>5日均量&gt;1000張 回測</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{t2.CSS}</style>
<h2>52週高點／趨勢模板 ＋「5 日均量 &gt; {LOTS} 張」回測（2018 ~ 現在）</h2>
<p class="note">1 張 = 1000 股。「進場」＝只在進場當天檢查，之後照原版規則出場；「持有」＝持有期間 5 日均量掉到 {LOTS} 張以下也會出場。
Δ欄＝相對同策略原版的 Δ夏普 / Δ最大回撤，小字為三個時段各自的Δ夏普。「@分級滑價」＝依 20 日均成交值分級的單邊滑價（≥10億 0.15%、≥3億 0.3%、≥1億 0.6%、其餘 1.0%）。</p>
<table><tr><th>變體</th><th>總報酬</th><th>年化</th><th>最大回撤</th><th>夏普</th><th>平均投入</th><th>買進次數</th><th>vs 原版</th></tr>{rows}</table>
<h3>分時段</h3><table><tr><th>變體</th>{head2}</tr>{rows2}</table>
<h3>資金曲線（標準滑價）</h3><canvas id="c" height="120"></canvas>
<p class="note">回測不代表未來績效。清單為現存股票，有存活者偏差。</p>
{t2.chart_script('c', labels, datasets)}</html>"""
    with open("results8.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\n已產生 results8.html")


if __name__ == "__main__":
    res, cur, per, pair = run("--demo" in sys.argv)
    board, dl = report(res, per, pair)
    write_html(board, dl, cur, per, pair)
