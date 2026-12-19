"""
tw_bots5.py — 驗證「波動度調整部位」是不是真的有效（只測 52週高點這一條線）
需與 tw_bots.py、tw_bots2.py、tw_bots3.py、tw_bots4.py 放在同一個資料夾。

  python tw_bots5.py            # 真實資料 → results5.html
  python tw_bots5.py --demo     # 模擬資料測試流程
  python tw_bots5.py --refresh  # 重新下載資料

要回答的問題：
  1. 波動度調整部位的夏普提升，是真的配置比較好，還是只是少投入（曝險變低）？
     → 每個波動度版本都配一個「曝險相同基準」：把基準版每檔權重等比縮小，
       使整段回測的平均投入比例和波動度版相同，再比較夏普與回撤。
  2. 權重區間 0.5~1.5 是我隨手設的，換成 0.67~1.33、0.33~2.0 結果還穩不穩？
  3. 在分級滑價（越冷門滑越多）下，波動度版還剩多少？
判讀：只有「波動度版 夏普 > 曝險相同基準」且三個時段方向一致、三種權重區間都成立，才算真的有配置效益。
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

FAM = t3.H
CLIPS = [(0.5, 1.5), (0.67, 1.33), (0.33, 2.0)]
DEFAULT_CLIP = (0.5, 1.5)


def simulate_z(C, sig, score, atr=None, clip=None, scale=1.0,
               slip=t2.SLIPPAGE, max_hold=t2.MAX_HOLD):
    """和 tw_bots2.simulate 相同規則。clip 不為 None → 依 ATR/價 反向調整權重（限制在 clip 區間）；
    scale → 把每檔權重等比縮放（用來做曝險相同的對照）。回傳 (日報酬, 買進次數, 平均投入比例)。"""
    r = C.pct_change(fill_method=None).values
    cv = C.values.astype(float)
    tradable = ~np.isnan(r)
    S = sig.shift(1).fillna(False).values.astype(bool)
    SC = score.shift(1).values
    T, n = r.shape
    slip_m = slip if isinstance(slip, np.ndarray) else np.full((T, n), float(slip))
    atrp = (atr.values.astype(float) / cv) if atr is not None else None
    slot = 1.0 / max_hold

    held = np.zeros(n, bool)
    w = np.zeros(n)
    daily = np.zeros(T)
    expo = np.zeros(T)
    n_buys = 0
    with np.errstate(all="ignore"):
        for t in range(1, T):
            keep = held & S[t]
            sells = held & ~keep
            free = max_hold - int(keep.sum())
            new = np.zeros(n, bool)
            if free > 0:
                cand = np.where(S[t] & ~held & tradable[t])[0]
                if len(cand):
                    sc = SC[t][cand]
                    sc = np.where(np.isnan(sc), -np.inf, sc)
                    new[cand[np.argsort(-sc)[:free]]] = True
            cur = keep | new

            wt = np.zeros(n)
            if cur.any():
                if clip is not None and atrp is not None:
                    ap = atrp[t - 1]
                    fin = ap[np.isfinite(ap) & (ap > 0)]
                    ref = float(np.median(fin)) if len(fin) else 1.0
                    scl = np.where(np.isfinite(ap) & (ap > 0), np.clip(ref / ap, clip[0], clip[1]), 1.0)
                    wt = np.where(cur, slot * scl, 0.0)
                else:
                    wt = np.where(cur, slot * scale, 0.0)
                tot = wt.sum()
                if tot > 1.0:
                    wt = wt / tot

            gross = np.where(cur & tradable[t], r[t] * wt, 0.0).sum()
            cost = ((wt[new] * (tb.BUY_FEE + slip_m[t][new])).sum()
                    + (w[sells] * (tb.SELL_FEE + slip_m[t][sells])).sum())
            cash = (1.0 - wt.sum()) * t2.CASH_YIELD / 252
            daily[t] = gross - cost + cash
            expo[t] = wt.sum()
            held, w = cur, wt
            n_buys += int(new.sum())
    return pd.Series(daily, index=C.index), n_buys, float(expo[1:].mean())


def run(demo=False):
    F = t2.load_demo_ohlcv() if demo else t2.load_real_ohlcv()
    C = F["Close"].sort_index()
    idx, cols = C.index, C.columns
    Hi, Lo, V = (F[k].reindex(index=idx, columns=cols) for k in ("High", "Low", "Volume"))
    print(f"\n{C.shape[1]} 檔標的，{idx[0].date()} ~ {idx[-1].date()}")
    score = C.ffill().pct_change(60, fill_method=None)
    atr = t4.atr_df(C, Hi, Lo)
    tier = t4.tier_slip(C, V)
    bench = t2.load_bench(idx, demo)

    s_orig = t3.build(t3.make_high52(), C, V)
    s_v2 = t3.build(t3.make_high52(surge=2.0), C, V)

    d_chk, _ = t2.simulate(C, s_orig, score)
    d_new, _, _ = simulate_z(C, s_orig, score)
    a, b = (1 + d_chk).prod(), (1 + d_new).prod()
    print(f"[檢查] 原版：tw_bots2 終值 {a:.3f}x vs 新模擬器 {b:.3f}x（差 {abs(a/b-1)*100:.2f}%，應接近 0）")

    runs, order, pair = {}, [], {}

    def go(name, sig, **kw):
        print(f"回測中：{name}")
        runs[name] = simulate_z(C, sig, score, **kw)
        order.append(name)
        return runs[name]

    go("原版（對照）", s_orig)
    _, _, e_base = go("V2 基準", s_v2)
    ks = {}
    for clip in CLIPS:
        tag = f"{clip[0]}~{clip[1]}"
        _, _, e_vol = go(f"V2 +波動度 {tag}", s_v2, atr=atr, clip=clip)
        k = e_vol / e_base
        ks[clip] = k
        mname = f"　└ 曝險相同基準 ×{k:.2f}（對照 {tag}）"
        go(mname, s_v2, scale=k)
        pair[f"V2 +波動度 {tag}"] = mname
    kd = ks[DEFAULT_CLIP]
    tg = f"{DEFAULT_CLIP[0]}~{DEFAULT_CLIP[1]}"
    go("原版 @分級滑價", s_orig, slip=tier)
    go("V2 基準 @分級滑價", s_v2, slip=tier)
    go(f"V2 +波動度 {tg} @分級滑價", s_v2, atr=atr, clip=DEFAULT_CLIP, slip=tier)
    go(f"　└ 曝險相同基準 ×{kd:.2f} @分級滑價", s_v2, scale=kd, slip=tier)
    pair[f"V2 +波動度 {tg} @分級滑價"] = f"　└ 曝險相同基準 ×{kd:.2f} @分級滑價"
    pair["V2 基準"] = "原版（對照）"

    dailies = {n: runs[n][0] for n in order}
    trades = {n: runs[n][1] for n in order}
    expo = {n: runs[n][2] for n in order}
    if bench is not None:
        bb = bench.reindex(idx).ffill().dropna()
        dailies["📌 0050 買進持有"] = bb.pct_change().fillna(0)
        trades["📌 0050 買進持有"] = 1
        expo["📌 0050 買進持有"] = 1.0

    curves, results, periods = {}, {}, {}
    for name, d in dailies.items():
        eq = tb.INIT_CASH * (1 + d).cumprod()
        curves[name] = eq
        results[name] = tb.metrics(eq, d, trades[name])
        results[name]["平均投入"] = expo[name]
        periods[name] = [t2.period_stats(d, s, e) for _, s, e in t2.PERIODS]
    return results, curves, periods, pair


def make_deltas(df, pair):
    out = {}
    for n in df.index:
        b = pair.get(n)
        if b is None or b not in df.index:
            out[n] = None
            continue
        x, y = df.loc[n], df.loc[b]
        out[n] = {"夏普": x["夏普值"] - y["夏普值"], "回撤": x["最大回撤"] - y["最大回撤"],
                  "報酬": x["總報酬"] - y["總報酬"]}
    return out


def period_delta_text(periods, n, b):
    parts = []
    for p, q in zip(periods[n], periods[b]):
        parts.append("—" if (p is None or q is None) else f"{p['夏普'] - q['夏普']:+.2f}")
    return " / ".join(parts)


def report(results, periods, pair):
    df = pd.DataFrame(results).T
    dl = make_deltas(df, pair)
    print(f"\n===== 52週高點：波動度部位驗證（最多 {t2.MAX_HOLD} 檔）=====")
    print("Δ 欄＝相對「對照基準」；波動度版的對照基準是『曝險相同基準』\n")
    print(f"{'變體':<46}{'總報酬':>8}{'最大回撤':>9}{'夏普':>6}{'平均投入':>8}   Δ夏普 / Δ回撤pp   各時段Δ夏普")
    for n, r in df.iterrows():
        d = dl.get(n)
        tail = ""
        if d is not None:
            tail = f"   {d['夏普']:+.2f} / {d['回撤']*100:+.1f}      {period_delta_text(periods, n, pair[n])}"
        print(f"{n:<40}{r['總報酬']*100:>7.0f}%{r['最大回撤']*100:>8.1f}%{r['夏普值']:>6.2f}{r['平均投入']*100:>7.0f}%{tail}")
    print("\n===== 分時段（報酬 / 最大回撤）=====")
    for n in df.index:
        parts = [f"{lb}: " + ("—" if st is None else f"{st['報酬']*100:.0f}% / {st['最大回撤']*100:.0f}%")
                 for (lb, _, _), st in zip(t2.PERIODS, periods[n])]
        print(f"{n}\n   " + "  |  ".join(parts))
    return df, dl


def write_html(df, dl, curves, periods, pair):
    ci = next(iter(curves.values()))
    idx = t2.sample_idx(len(ci))
    labels = [ci.index[i].strftime("%Y-%m-%d") for i in idx]
    show = [n for n in df.index if ("@" not in n and "0.67" not in n and "0.33" not in n)]
    datasets = [{"label": n.strip("　└ "), "data": [round(float(curves[n].values[i])) for i in idx],
                 "borderWidth": 1.5, "pointRadius": 0} for n in show]
    rows = ""
    for n, r in df.iterrows():
        d = dl.get(n)
        dtxt = ""
        if d is not None:
            dtxt = f"{d['夏普']:+.2f} / {d['回撤']*100:+.1f}pp<br><span class='note'>各時段Δ夏普 {period_delta_text(periods, n, pair[n])}</span>"
        rows += (f"<tr><td>{n}</td><td>{r['總報酬']*100:.0f}%</td><td>{r['最大回撤']*100:.1f}%</td>"
                 f"<td>{r['夏普值']:.2f}</td><td>{r['平均投入']*100:.0f}%</td><td>{int(r['交易次數'])}</td><td>{dtxt}</td></tr>")
    head2 = "".join(f"<th>{l}</th>" for l, _, _ in t2.PERIODS)
    rows2 = ""
    for n in df.index:
        cells = "".join("<td>—</td>" if st is None else
                        f"<td>{st['報酬']*100:.0f}% <span class='note'>(回撤 {st['最大回撤']*100:.0f}%, 夏普 {st['夏普']:.2f})</span></td>"
                        for st in periods[n])
        rows2 += f"<tr><td>{n}</td>{cells}</tr>"
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>波動度部位驗證</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{t2.CSS}</style>
<h2>52週高點：波動度調整部位驗證</h2>
<p class="note">「曝險相同基準」＝V2 基準的每檔權重等比縮小，使平均投入比例和波動度版相同。波動度版夏普要贏過它，才算真的配置有效，而不只是少投入。
Δ欄＝相對對照基準的 Δ夏普 / Δ最大回撤；下方小字為三個時段（2018–2021 / 2022 / 2023至今）各自的Δ夏普。</p>
<table><tr><th>變體</th><th>總報酬</th><th>最大回撤</th><th>夏普</th><th>平均投入</th><th>買進次數</th><th>vs 對照基準</th></tr>{rows}</table>
<h3>分時段</h3><table><tr><th>變體</th>{head2}</tr>{rows2}</table>
<h3>資金曲線</h3><canvas id="c" height="120"></canvas>
<p class="note">回測不代表未來績效。清單為現存股票，有存活者偏差。</p>
{t2.chart_script('c', labels, datasets)}</html>"""
    with open("results5.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("\n已產生 results5.html")


if __name__ == "__main__":
    res, cur, per, pair = run("--demo" in sys.argv)
    board, dl = report(res, per, pair)
    write_html(board, dl, cur, per, pair)
