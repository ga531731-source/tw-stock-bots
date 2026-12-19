"""
tw_bots6.py — 把「原版」兩個策略（52週高點動能、趨勢模板）重疊起來測
需與 tw_bots.py、tw_bots2.py ~ tw_bots5.py 放在同一個資料夾。

  python tw_bots6.py            # 真實資料 → results6.html
  python tw_bots6.py --demo     # 模擬資料測試流程
  python tw_bots6.py --refresh  # 重新下載資料

四種重疊方式（都用原版訊號，不加任何量能/波動度條件）：
  交集 AND        ：兩個策略的持有訊號同時成立才持有（任一個退出就賣）
  聯集 OR         ：任一個持有訊號成立就持有（兩個都退出才賣）
  聯集＋重疊優先  ：同聯集，但訊號超過 30 檔時，兩個策略都選中的股票優先
  50/50 資金拆分  ：兩個策略各用一半資金、各自獨立運作（測分散效果）
每種都跑「標準滑價 0.3%」和「分級滑價」。Δ 皆相對「52週高點（原版）」。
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

N_H, N_T = "52週高點（原版）", "趨勢模板（原版）"
N_AND, N_OR, N_PRIO, N_MIX = "交集 AND", "聯集 OR", "聯集＋重疊優先", "50/50 資金拆分"


def run(demo=False):
    F = t2.load_demo_ohlcv() if demo else t2.load_real_ohlcv()
    C = F["Close"].sort_index()
    idx, cols = C.index, C.columns
    V = F["Volume"].reindex(index=idx, columns=cols)
    print(f"\n{C.shape[1]} 檔標的，{idx[0].date()} ~ {idx[-1].date()}")
    score = C.ffill().pct_change(60, fill_method=None)
    tier = t4.tier_slip(C, V)
    bench = t2.load_bench(idx, demo)

    sh = t3.build(t3.make_high52(), C, V)
    st = t3.build(t3.make_trend(), C, V)
    both, either = sh & st, sh | st
    prio = score + both.astype(float) * 10          # 兩個策略都選中的，排序加 10 分（動能不可能超過這個數）

    jac = both.values.sum() / max(either.values.sum(), 1)
    on_h = sh.values.sum()
    print(f"[重疊度] 持有訊號重疊（交集/聯集）= {jac*100:.0f}%；"
          f"52週高點的持有日中，有 {both.values.sum()/max(on_h,1)*100:.0f}% 同時符合趨勢模板")

    runs, order, pair = {}, [], {}

    def go(name, sig, sc, slip):
        print(f"回測中：{name}")
        runs[name] = t5.simulate_z(C, sig, sc, slip=slip)
        order.append(name)

    for tag, slip in (("", t2.SLIPPAGE), (" @分級滑價", tier)):
        go(N_H + tag, sh, score, slip)
        go(N_T + tag, st, score, slip)
        go(N_AND + tag, both, score, slip)
        go(N_OR + tag, either, score, slip)
        go(N_PRIO + tag, either, prio, slip)
        dh, nh, eh = runs[N_H + tag]
        dt, nt, et = runs[N_T + tag]
        runs[N_MIX + tag] = (0.5 * dh + 0.5 * dt, nh + nt, 0.5 * (eh + et))
        order.append(N_MIX + tag)
        for n in (N_T, N_AND, N_OR, N_PRIO, N_MIX):
            pair[n + tag] = N_H + tag
        if tag == "":
            print(f"[重疊度] 兩個原版策略日報酬相關係數 = {np.corrcoef(dh.values[1:], dt.values[1:])[0, 1]:.2f}")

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
    return results, curves, periods, pair, jac


def report(results, periods, pair):
    df = pd.DataFrame(results).T
    dl = t5.make_deltas(df, pair)
    print(f"\n===== 原版兩策略重疊（最多 {t2.MAX_HOLD} 檔；Δ 相對 {N_H}）=====")
    print(f"{'變體':<30}{'總報酬':>8}{'最大回撤':>9}{'夏普':>6}{'平均投入':>8}{'買進':>6}   Δ夏普 / Δ回撤pp   各時段Δ夏普")
    for n, r in df.iterrows():
        d = dl.get(n)
        tail = ""
        if d is not None:
            tail = f"   {d['夏普']:+.2f} / {d['回撤']*100:+.1f}      {t5.period_delta_text(periods, n, pair[n])}"
        print(f"{n:<26}{r['總報酬']*100:>7.0f}%{r['最大回撤']*100:>8.1f}%{r['夏普值']:>6.2f}"
              f"{r['平均投入']*100:>7.0f}%{int(r['交易次數']):>6}{tail}")
    print("\n===== 分時段（報酬 / 最大回撤）=====")
    for n in df.index:
        parts = [f"{lb}: " + ("—" if st is None else f"{st['報酬']*100:.0f}% / {st['最大回撤']*100:.0f}%")
                 for (lb, _, _), st in zip(t2.PERIODS, periods[n])]
        print(f"{n}\n   " + "  |  ".join(parts))
    return df, dl


def write_html(df, dl, curves, periods, pair, jac):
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
        rows += (f"<tr><td>{n}</td><td>{r['總報酬']*100:.0f}%</td><td>{r['最大回撤']*100:.1f}%</td>"
                 f"<td>{r['夏普值']:.2f}</td><td>{r['平均投入']*100:.0f}%</td><td>{int(r['交易次數'])}</td><td>{dtxt}</td></tr>")
    head2 = "".join(f"<th>{l}</th>" for l, _, _ in t2.PERIODS)
    rows2 = ""
    for n in df.index:
        cells = "".join("<td>—</td>" if st is None else
                        f"<td>{st['報酬']*100:.0f}% <span class='note'>(回撤 {st['最大回撤']*100:.0f}%, 夏普 {st['夏普']:.2f})</span></td>"
                        for st in periods[n])
        rows2 += f"<tr><td>{n}</td>{cells}</tr>"
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>兩策略重疊</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{t2.CSS}</style>
<h2>原版兩策略重疊：交集 / 聯集 / 重疊優先 / 50-50 拆分</h2>
<p class="note">兩個策略持有訊號的重疊度（交集/聯集）= {jac*100:.0f}%。Δ欄＝相對「{N_H}」的 Δ夏普 / Δ最大回撤；小字為三個時段各自的Δ夏普。
「@分級滑價」＝依 20 日均成交值分級的單邊滑價（≥10億 0.15%、≥3億 0.3%、≥1億 0.6%、其餘 1.0%）。</p>
<table><tr><th>變體</th><th>總報酬</th><th>最大回撤</th><th>夏普</th><th>平均投入</th><th>買進次數</th><th>vs 52週高點原版</th></tr>{rows}</table>
<h3>分時段</h3><table><tr><th>變體</th>{head2}</tr>{rows2}</table>
<h3>資金曲線（標準滑價）</h3><canvas id="c" height="120"></canvas>
<p class="note">回測不代表未來績效。清單為現存股票，有存活者偏差。</p>
{t2.chart_script('c', labels, datasets)}</html>"""
    with open("results6.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\n已產生 results6.html")


if __name__ == "__main__":
    res, cur, per, pair, jac = run("--demo" in sys.argv)
    board, dl = report(res, per, pair)
    write_html(board, dl, cur, per, pair, jac)
