"""
tw_bots4.py — V2 基準 + 回撤/成本面的改進（需與 tw_bots.py、tw_bots2.py、tw_bots3.py 放在同一個資料夾）

  python tw_bots4.py            # 真實資料 → results4.html
  python tw_bots4.py --demo     # 模擬資料測試流程
  python tw_bots4.py --refresh  # 重新下載資料

V2 基準（你指定的版本）：
  🏔️ 52週高點 V2 ＝ 原版 + 突破量 2.0x（近 5 日內曾 >= 2 倍 50 日均量才進場）
  📐 趨勢模板 V2 ＝ 原版 + 上漲量 > 下跌量（近 20 日）才進場

在 V2 上再測三類條件（一次只改一個，和「原版（對照）」比較）：
  1. ATR 移動停損：收盤跌破「進場後最高收盤 − k×ATR(14)」就出場（k=3、4），出場後要等原訊號消失再重新出現才可再買
  2. 波動度調整部位：波動(ATR/價)比全市場中位數大的少買、小的多買（權重限制在 0.5~1.5 倍，總投入不超過 100%）
  3. 滑價敏感度：固定 0.6%、1.0%，以及依 20 日均成交值分級的滑價（越冷門滑越多）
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

ATR_N = 14
VOL_CLIP = (0.5, 1.5)
# (20 日均成交值門檻, 單邊滑價)；由高到低，最後一級是兜底
TIERS = [(1e9, 0.0015), (3e8, 0.003), (1e8, 0.006)]
TIER_DEFAULT = 0.010

FAM_H, FAM_T = t3.H, t3.T


# ---------------------------------------------------------------------
# 輔助資料
# ---------------------------------------------------------------------
def atr_df(C, Hi, Lo, n=ATR_N):
    pc = C.shift(1)
    tr = np.maximum.reduce([(Hi - Lo).values, (Hi - pc).abs().values, (Lo - pc).abs().values])
    return pd.DataFrame(tr, index=C.index, columns=C.columns).rolling(n).mean()


def tier_slip(C, V):
    """依前一日的 20 日均成交值給每檔每天一個單邊滑價。"""
    turn = (C * V).rolling(20).mean().shift(1).values
    s = np.full(turn.shape, TIER_DEFAULT)
    for thr, sl in reversed(TIERS):
        s = np.where(turn >= thr, sl, s)
    return s


# ---------------------------------------------------------------------
# 模擬器：和 tw_bots2.simulate 同一套規則，另外支援 ATR 移動停損、波動度部位、逐檔滑價
# ---------------------------------------------------------------------
def simulate_x(C, sig, score, atr=None, atr_mult=None, volsize=False,
               slip=t2.SLIPPAGE, max_hold=t2.MAX_HOLD):
    r = C.pct_change(fill_method=None).values
    cv = C.values.astype(float)
    tradable = ~np.isnan(r)
    S = sig.shift(1).fillna(False).values.astype(bool)
    SC = score.shift(1).values
    T, n = r.shape
    slip_m = slip if isinstance(slip, np.ndarray) else np.full((T, n), float(slip))
    atrv = atr.values.astype(float) if atr is not None else None
    atrp = atrv / cv if atrv is not None else None
    slot = 1.0 / max_hold

    held = np.zeros(n, bool)
    w = np.zeros(n)
    peak = np.full(n, np.nan)
    blocked = np.zeros(n, bool)
    daily = np.zeros(T)
    n_buys = 0

    with np.errstate(all="ignore"):
        for t in range(1, T):
            stop_hit = np.zeros(n, bool)
            if atr_mult and atrv is not None:
                lvl = peak - atr_mult * atrv[t - 1]
                stop_hit = held & np.isfinite(lvl) & (cv[t - 1] < lvl)
            keep = held & S[t] & ~stop_hit
            sells = held & ~keep
            blocked = (blocked | stop_hit) & S[t]       # 被停損後，原訊號要先消失才可再買
            free = max_hold - int(keep.sum())
            new = np.zeros(n, bool)
            if free > 0:
                cand = np.where(S[t] & ~held & ~blocked & tradable[t])[0]
                if len(cand):
                    sc = SC[t][cand]
                    sc = np.where(np.isnan(sc), -np.inf, sc)
                    new[cand[np.argsort(-sc)[:free]]] = True
            cur = keep | new

            wt = np.zeros(n)
            if cur.any():
                if volsize and atrp is not None:
                    ap = atrp[t - 1]
                    fin = ap[np.isfinite(ap) & (ap > 0)]
                    ref = float(np.median(fin)) if len(fin) else 1.0
                    scl = np.where(np.isfinite(ap) & (ap > 0), np.clip(ref / ap, *VOL_CLIP), 1.0)
                    wt = np.where(cur, slot * scl, 0.0)
                    tot = wt.sum()
                    if tot > 1.0:
                        wt = wt / tot
                else:
                    wt = np.where(cur, slot, 0.0)

            gross = np.where(cur & tradable[t], r[t] * wt, 0.0).sum()
            cost = ((wt[new] * (tb.BUY_FEE + slip_m[t][new])).sum()
                    + (w[sells] * (tb.SELL_FEE + slip_m[t][sells])).sum())
            cash = (1.0 - wt.sum()) * t2.CASH_YIELD / 252
            daily[t] = gross - cost + cash

            ct = cv[t]
            peak = np.where(new, np.fmax(cv[t - 1], ct), np.where(cur, np.fmax(peak, ct), np.nan))
            held, w = cur, wt
            n_buys += int(new.sum())
    return pd.Series(daily, index=C.index), n_buys


# ---------------------------------------------------------------------
# 變體
# ---------------------------------------------------------------------
BASES = {
    FAM_H: {"orig": t3.make_high52(), "v2": t3.make_high52(surge=2.0)},
    FAM_T: {"orig": t3.make_trend(), "v2": t3.make_trend(udvol=True)},
}
# (名稱, 訊號版本, 參數, 是否畫進圖)
MODES = [
    ("原版（對照）", "orig", {}, True),
    ("V2 基準", "v2", {}, True),
    ("V2 +ATR 3x 移動停損", "v2", {"atr": 3}, False),
    ("V2 +ATR 4x 移動停損", "v2", {"atr": 4}, False),
    ("V2 +波動度調整部位", "v2", {"vol": True}, False),
    ("V2 +ATR 3x +波動度調整", "v2", {"atr": 3, "vol": True}, True),
    ("原版 @分級滑價", "orig", {"slip": "tier"}, False),
    ("V2 基準 @滑價 0.6%", "v2", {"slip": 0.006}, False),
    ("V2 基準 @滑價 1.0%", "v2", {"slip": 0.010}, False),
    ("V2 基準 @分級滑價", "v2", {"slip": "tier"}, False),
    ("V2 +ATR 3x +波動度 @分級滑價", "v2", {"atr": 3, "vol": True, "slip": "tier"}, True),
]


def run(demo=False):
    F = t2.load_demo_ohlcv() if demo else t2.load_real_ohlcv()
    C = F["Close"].sort_index()
    idx, cols = C.index, C.columns
    Hi, Lo, V = (F[k].reindex(index=idx, columns=cols) for k in ("High", "Low", "Volume"))
    print(f"\n{C.shape[1]} 檔標的，{idx[0].date()} ~ {idx[-1].date()}")
    score = C.ffill().pct_change(60, fill_method=None)
    atr = atr_df(C, Hi, Lo)
    tier = tier_slip(C, V)
    bench = t2.load_bench(idx, demo)

    sigs = {}
    for fam, d in BASES.items():
        for ver, fn in d.items():
            print(f"建立訊號：{fam} {ver}")
            sigs[(fam, ver)] = t3.build(fn, C, V)

    # 自我檢查：基準版用新模擬器，結果應和 tw_bots2.simulate 幾乎一致
    d_chk, _ = t2.simulate(C, sigs[(FAM_H, "orig")], score)
    d_new, _ = simulate_x(C, sigs[(FAM_H, "orig")], score)
    a, b = (1 + d_chk).prod(), (1 + d_new).prod()
    print(f"[檢查] 52週高點原版：tw_bots2 終值 {a:.3f}x vs 新模擬器 {b:.3f}x（差 {abs(a/b-1)*100:.2f}%，應接近 0）")

    dailies, trades, fam_of, chart = {}, {}, {}, set()
    for fam in BASES:
        for name, ver, p, in_chart in MODES:
            full = f"{fam}｜{name}"
            print(f"回測中：{full}")
            sl = tier if p.get("slip") == "tier" else p.get("slip", t2.SLIPPAGE)
            dailies[full], trades[full] = simulate_x(
                C, sigs[(fam, ver)], score, atr=atr, atr_mult=p.get("atr"),
                volsize=p.get("vol", False), slip=sl)
            fam_of[full] = fam
            if in_chart:
                chart.add(full)
    if bench is not None:
        bb = bench.reindex(idx).ffill().dropna()
        dailies["📌 0050 買進持有"] = bb.pct_change().fillna(0)
        trades["📌 0050 買進持有"] = 1
        chart.add("📌 0050 買進持有")

    curves, results, periods = {}, {}, {}
    for name, d in dailies.items():
        eq = tb.INIT_CASH * (1 + d).cumprod()
        curves[name] = eq
        results[name] = tb.metrics(eq, d, trades[name])
        periods[name] = [t2.period_stats(d, s, e) for _, s, e in t2.PERIODS]
    return results, curves, periods, fam_of, chart


# ---------------------------------------------------------------------
# 輸出
# ---------------------------------------------------------------------
def deltas(df, fam_of):
    out = {}
    for n in df.index:
        f = fam_of.get(n)
        base = f"{f}｜原版（對照）" if f else None
        if f is None or n == base:
            out[n] = None
            continue
        b, r = df.loc[base], df.loc[n]
        out[n] = {"夏普": r["夏普值"] - b["夏普值"], "回撤": r["最大回撤"] - b["最大回撤"],
                  "次數": r["交易次數"] / max(b["交易次數"], 1) - 1}
    return out


def report(results, periods, fam_of):
    df = pd.DataFrame(results).T
    order = [f"{f}｜{m[0]}" for f in BASES for m in MODES] + [n for n in df.index if n not in fam_of]
    df = df.loc[[n for n in order if n in df.index]]
    dl = deltas(df, fam_of)
    print(f"\n===== V2 + 改進條件（最多 {t2.MAX_HOLD} 檔；Δ 皆相對各家族「原版（對照）」）=====")
    print(f"{'變體':<48}{'總報酬':>8}{'年化':>7}{'最大回撤':>9}{'夏普':>6}{'買進':>6}   Δ夏普 / Δ回撤pp / 次數變化")
    for n, r in df.iterrows():
        d = dl.get(n)
        tail = "" if d is None else f"   {d['夏普']:+.2f} / {d['回撤']*100:+.1f} / {d['次數']*100:+.0f}%"
        print(f"{n:<42}{r['總報酬']*100:>7.0f}%{r['年化報酬']*100:>6.1f}%{r['最大回撤']*100:>8.1f}%"
              f"{r['夏普值']:>6.2f}{int(r['交易次數']):>6}{tail}")
    print("\n===== 分時段（報酬 / 最大回撤）=====")
    for n in df.index:
        parts = [f"{lb}: " + ("—" if st is None else f"{st['報酬']*100:.0f}% / {st['最大回撤']*100:.0f}%")
                 for (lb, _, _), st in zip(t2.PERIODS, periods[n])]
        print(f"{n}\n   " + "  |  ".join(parts))
    return df, dl


def write_html(df, dl, curves, periods, chart):
    ci = next(iter(curves.values()))
    idx = t2.sample_idx(len(ci))
    labels = [ci.index[i].strftime("%Y-%m-%d") for i in idx]
    datasets = [{"label": n, "data": [round(float(curves[n].values[i])) for i in idx],
                 "borderWidth": 1.5, "pointRadius": 0} for n in df.index if n in chart]
    rows = ""
    for n, r in df.iterrows():
        d = dl.get(n)
        dtxt = "" if d is None else f"{d['夏普']:+.2f} / {d['回撤']*100:+.1f}pp / {d['次數']*100:+.0f}%"
        rows += (f"<tr><td>{n}</td><td>{r['總報酬']*100:.0f}%</td><td>{r['年化報酬']*100:.1f}%</td>"
                 f"<td>{r['最大回撤']*100:.1f}%</td><td>{r['夏普值']:.2f}</td><td>{int(r['交易次數'])}</td><td>{dtxt}</td></tr>")
    head2 = "".join(f"<th>{l}</th>" for l, _, _ in t2.PERIODS)
    rows2 = ""
    for n in df.index:
        cells = "".join("<td>—</td>" if st is None else
                        f"<td>{st['報酬']*100:.0f}% <span class='note'>(回撤 {st['最大回撤']*100:.0f}%, 夏普 {st['夏普']:.2f})</span></td>"
                        for st in periods[n])
        rows2 += f"<tr><td>{n}</td>{cells}</tr>"
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>V2 + 回撤/成本改進</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{t2.CSS}</style>
<h2>V2 基準 + ATR 停損 / 波動度部位 / 滑價敏感度</h2>
<p class="note">V2：52週高點＝+突破量 2.0x；趨勢模板＝+上漲量&gt;下跌量。ATR 停損＝收盤跌破進場後最高收盤 − k×ATR(14)。波動度部位＝權重 0.5~1.5 倍、依 ATR/價 相對全市場中位數反向調整。
分級滑價：20 日均成交值 ≥10 億 0.15%、≥3 億 0.3%、≥1 億 0.6%、其餘 1.0%（單邊）。最後一欄為相對同家族「原版（對照）」的 Δ夏普 / Δ最大回撤 / 買進次數變化。</p>
<table><tr><th>變體</th><th>總報酬</th><th>年化</th><th>最大回撤</th><th>夏普</th><th>買進次數</th><th>vs 原版</th></tr>{rows}</table>
<h3>分時段</h3><table><tr><th>變體</th>{head2}</tr>{rows2}</table>
<h3>資金曲線</h3><canvas id="c" height="120"></canvas>
<p class="note">回測不代表未來績效。清單為現存股票，有存活者偏差；請看相對差異，並特別留意「分級滑價」列。</p>
{t2.chart_script('c', labels, datasets)}</html>"""
    with open("results4.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\n已產生 results4.html")


if __name__ == "__main__":
    res, cur, per, fam_of, chart = run("--demo" in sys.argv)
    board, dl = report(res, per, fam_of)
    write_html(board, dl, cur, per, chart)
