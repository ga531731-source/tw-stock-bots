"""
tw_bots2.py — 進階版（需與 tw_bots.py 放在同一個資料夾）

  python tw_bots2.py                # 實戰版回測：6 個機器人（2 保留 + 4 新策略）+ 0050 對照 + 分時段 → results2.html
  python tw_bots2.py --v3           # 同上，並加入「我的 V3」機器人（要下載完整 開高低收量，第一次較久；需要族群檔 groups.csv）
  python tw_bots2.py --paper        # 每日模擬盤（含我的 V3）：盤後執行，隔天開盤價成交 → paper_dashboard.html
  python tw_bots2.py --paper-reset  # 清掉模擬盤，重新開始
  python tw_bots2.py --demo         # 用模擬資料測試回測（可搭配 --v3，不需網路）
  加上 --refresh 可重新下載清單與歷史股價

這是研究/模擬工具，不是投資建議，也不會替你下任何真實訂單。
"""
import os
import re
import csv
import sys
import json
import time
import collections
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
OHLCV_CACHE = "ohlcv_cache.pkl"
FIELDS = ["Close", "Open", "High", "Low", "Volume"]
PERIODS = [
    ("2018–2021（含疫情崩盤）", "2018-01-01", "2021-12-31"),
    ("2022 空頭", "2022-01-01", "2022-12-31"),
    ("2023 至今", "2023-01-01", "2100-01-01"),
]

# ====== 我的 V3 參數 ======
V3_NAME = "🎯 我的V3（10點量價＋停利10-20%/停損10%）"
V3_MIN_SCORE = 6                 # 評分門檻（滿分 10）
V3_TURNOVER_E = 7.8              # C10：成交值門檻（億）
V3_STOP_LOSS = 0.10              # 收盤跌破成本 -10% → 隔天開盤全數停損
V3_TP_LEVELS = [                 # (漲幅門檻, 賣出「原始部位」的比例)；最後一段會賣光剩餘
    (0.10, 1 / 3),
    (0.15, 1 / 3),
    (0.20, 1 / 3),
]
V3_COOLDOWN_DAYS = 10            # 停損出場後，幾個交易日內不再買同一檔
V3_REQUIRE_GROUP = True          # 同族群規則：族群當天出現 V3 訊號的股票數 >= 下面門檻才可買進
V3_MIN_GROUP_SIGNALS = 3         # （含自己）；沒有族群資料的股票不能買
GROUP_FILES = ["groups.csv", "groups.xlsx", "紀錄999.xlsm"]   # 依序尋找族群檔


# =====================================================================
# 機器人清單：保留贏過 0050 總報酬的 2 個，其餘換成 4 個新策略（都只用收盤價）
# =====================================================================
INCLUDE_V3_PAPER = False   # 每日模擬盤是否包含「我的V3」（回測用 --v3 另外加入）


def s_high52(c, near=0.95, n=250):
    """52 週高點動能：股價在 52 週高點 5% 內且站上 50MA 才買；跌破 50MA 出場。"""
    hi = c.rolling(n, min_periods=200).max()
    ma50 = c.rolling(50).mean()
    enter = ((c >= near * hi) & (c > ma50)).values
    leave = (c < ma50).values
    pos, out = 0, []
    for e, x in zip(enter, leave):
        if pos == 0 and e:
            pos = 1
        elif pos == 1 and x:
            pos = 0
        out.append(pos)
    return pd.Series(out, index=c.index)


def s_mom_core(c):
    """6 個月動能為正且站上 100MA（搭配大盤濾網使用：0050 在 200MA 之下就全部空手）。"""
    return ((c.pct_change(120, fill_method=None) > 0) & (c > c.rolling(100).mean())).astype(int)


def s_turtle(c, n_in=55, n_out=20):
    """海龜 55/20：收盤突破前 55 日高點買進，跌破前 20 日低點出場（比 20 日通道慢、交易少）。"""
    hi = c.rolling(n_in).max().shift(1).values
    lo = c.rolling(n_out).min().shift(1).values
    pos, out = 0, []
    for p, h, l in zip(c.values, hi, lo):
        if pos == 0 and h == h and p > h:
            pos = 1
        elif pos == 1 and l == l and p < l:
            pos = 0
        out.append(pos)
    return pd.Series(out, index=c.index)


def s_trend(c):
    """趨勢模板：50MA > 150MA > 200MA 多頭排列、200MA 走揚、距 52 週高點 25% 內、比 52 週低點高 25% 以上。"""
    ma50, ma150, ma200 = (c.rolling(n).mean() for n in (50, 150, 200))
    hi = c.rolling(250, min_periods=200).max()
    lo = c.rolling(250, min_periods=200).min()
    return ((c > ma50) & (ma50 > ma150) & (ma150 > ma200) & (ma200 > ma200.shift(20))
            & (c >= 0.75 * hi) & (c >= 1.25 * lo)).astype(int)


  def s_union(c):
    """聯集 OR：52週高點動能 或 趨勢模板，任一個持有訊號成立就持有，兩個都退出才賣。"""
    return ((s_high52(c) == 1) | (s_trend(c) == 1)).astype(int)


BOTS2 = {
    "📈 通道突破 20 日": {"fn": tb.s_breakout},
    "🚀 動能 60 日": {"fn": tb.s_momentum},
    "🏔️ 52週高點動能": {"fn": s_high52},
    "🛡️ 動能＋大盤濾網": {"fn": s_mom_core, "market": True},
    "🐢 海龜 55/20 突破": {"fn": s_turtle},
    "📐 趨勢模板（均線多頭）": {"fn": s_trend},
    "🔀 聯集 OR（52週高點＋趨勢模板）": {"fn": s_union},   # ← 新增
}
BOT_RULES = [
    "🏔️ 52週高點動能：股價在 52 週高點 5% 內且站上 50MA 買進，跌破 50MA 賣出。",
    "🛡️ 動能＋大盤濾網：6 個月動能為正且站上 100MA 買進；0050 跌到 200MA 以下時全部空手。",
    "🐢 海龜 55/20：收盤突破前 55 日高點買進，跌破前 20 日低點賣出。",
    "📐 趨勢模板：50/150/200MA 多頭排列、200MA 走揚、距 52 週高 25% 內、高於 52 週低 25% 以上。",
    "同時有訊號太多時，一律挑 60 日動能最強的；已保留的兩個舊策略規則不變。",
    "🔀 聯集 OR：52週高點動能或趨勢模板任一個有持有訊號就買進，兩個都退出才賣出。",
]


def active_names():
    return list(BOTS2.keys()) + ([V3_NAME] if INCLUDE_V3_PAPER else [])


def _mkt_flag(mkt_ok, asof):
    """大盤濾網在 asof 當天是否為多頭；沒有資料時保守視為空頭。"""
    if mkt_ok is None:
        return False
    m = mkt_ok.loc[:asof]
    return bool(m.iloc[-1]) if len(m) else False


# =====================================================================
# 資料下載（開高低收量）
# =====================================================================
def _split_fields(raw, chunk):
    out = {}
    for k in FIELDS:
        if isinstance(raw.columns, pd.MultiIndex):
            out[k] = raw[k]
        else:  # 只有一檔時
            out[k] = raw[[k]].rename(columns={k: chunk[0]})
    return out


def download_ohlcv(tickers, start):
    """分批下載 Close/Open/High/Low/Volume，回傳 {欄位: DataFrame(日期 x 股票)}。"""
    import yfinance as yf
    parts = {k: [] for k in FIELDS}
    print(f"下載 {len(tickers)} 檔（{start} 起，分批進行，約需數分鐘）...")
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
        sp = _split_fields(raw, chunk)
        for k in FIELDS:
            parts[k].append(sp[k])
        print(f"  已完成 {min(i + tb.CHUNK, len(tickers))}/{len(tickers)}")
        time.sleep(1)
    if not parts["Close"]:
        return {k: pd.DataFrame() for k in FIELDS}
    frames = {}
    for k in FIELDS:
        f = pd.concat(parts[k], axis=1)
        f = f.loc[:, ~f.columns.duplicated()]
        if getattr(f.index, "tz", None) is not None:
            f.index = f.index.tz_localize(None)
        frames[k] = f.sort_index()
    close = frames["Close"].dropna(how="all")
    for k in FIELDS:
        frames[k] = frames[k].reindex(index=close.index, columns=close.columns)
    return frames


def download_recent(tickers, days=520):
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    return download_ohlcv(tickers, start)


def filter_universe(F, min_days):
    close, vol = F["Close"], F["Volume"]
    keep, dropped = [], {"資料不足": 0, "流動性不足": 0}
    for t in close.columns:
        if close[t].notna().sum() < min_days:
            dropped["資料不足"] += 1
            continue
        turn = (close[t] * vol[t]).dropna().tail(60).mean()
        if not turn >= tb.MIN_TURNOVER:
            dropped["流動性不足"] += 1
            continue
        keep.append(t)
    print(f"可用標的 {len(keep)} 檔；排除：{dropped}")
    return {k: v[keep] for k, v in F.items()}


def load_real_ohlcv():
    if os.path.exists(OHLCV_CACHE) and "--refresh" not in sys.argv:
        print("使用 OHLCV 快取（要重新下載請加 --refresh）")
        return pd.read_pickle(OHLCV_CACHE)
    F = download_ohlcv(tb.get_tickers(), tb.START)
    if F["Close"].empty:
        sys.exit("下載不到資料，請檢查網路。")
    F = filter_universe(F, tb.MIN_DAYS)
    pd.to_pickle(F, OHLCV_CACHE)
    return F


def load_demo_ohlcv(n=None):
    n = n or tb.DEMO_N
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2018-01-01", "2025-12-31")
    T = len(idx)
    ret = rng.normal(0.0003, 0.022, (T, n))
    close = 100 * np.exp(np.cumsum(ret, 0))
    opn = np.vstack([close[:1], close[:-1]]) * (1 + rng.normal(0, 0.006, (T, n)))
    high = np.maximum(opn, close) * (1 + np.abs(rng.normal(0, 0.008, (T, n))))
    low = np.minimum(opn, close) * (1 - np.abs(rng.normal(0, 0.008, (T, n))))
    vol = rng.lognormal(15.5, 0.5, (T, n)) * (1 + 2 * np.abs(ret) / 0.022)
    cols = [f"{1000 + i}.TW" for i in range(n)]
    F = {"Close": close, "Open": opn, "High": high, "Low": low, "Volume": vol}
    return {k: pd.DataFrame(v, index=idx, columns=cols) for k, v in F.items()}


# =====================================================================
# 族群檔（沿用你 app 的格式：儲存格 [族群名] 之後的 "2330=台積電" 都屬於該族群）
# =====================================================================
def _read_group_rows(path):
    low = path.lower()
    if low.endswith(".csv"):
        for enc in ("utf-8-sig", "cp950", "utf-8"):
            try:
                with open(path, encoding=enc, newline="") as f:
                    return list(csv.reader(f))
            except UnicodeDecodeError:
                continue
        raise ValueError("CSV 編碼無法辨識（請另存為 CSV UTF-8）")
    xl = pd.ExcelFile(path, engine="openpyxl")
    sheet = "資料庫" if "資料庫" in xl.sheet_names else xl.sheet_names[0]
    return xl.parse(sheet, header=None, dtype=str).values.tolist()


def _parse_group_file(path):
    groups, current = {}, "未分類"
    for row in _read_group_rows(path):
        for cell in row:
            c = str(cell).strip()
            if not c or c == "nan":
                continue
            g = re.search(r"\[(.*?)\]", c)
            if g:
                current = g.group(1)
                continue
            m = re.match(r"(\d{4,6})[=|\s](.*)", c)
            if m:
                groups.setdefault(m.group(1), set()).add(current)
    return groups


def load_groups(demo_cols=None):
    """回傳 {代號: {族群,...}}；找不到檔案回傳 None。demo 模式沒有檔案時會產生隨機族群（僅供測試）。"""
    for p in GROUP_FILES:
        if os.path.exists(p):
            try:
                g = _parse_group_file(p)
            except Exception as e:
                print(f"[警告] 讀取族群檔 {p} 失敗：{type(e).__name__}: {e}")
                continue
            if g:
                n_g = len({x for v in g.values() for x in v})
                print(f"族群檔 {p}：{len(g)} 檔股票、{n_g} 個族群")
                return g
    if demo_cols is not None:
        rng = np.random.default_rng(1)
        codes = [c.split(".")[0] for c in demo_cols]
        g = {}
        for i, c in enumerate(codes):
            g.setdefault(c, set()).add(f"模擬族群{i // 8}")
            if i % 5 == 0:
                g[c].add(f"模擬族群{int(rng.integers(0, max(1, len(codes) // 8)))}")
        print("(demo) 沒有族群檔，使用隨機模擬族群")
        return g
    return None


# =====================================================================
# 我的 V3：C1～C10 十點量價模型（向量化，對應你 app 裡的 evaluate_v3_stock_from_df）
# =====================================================================
def _py_round2(series):
    """用 Python 內建 round（和你 app 的停損/目標價算法一致），避免 pandas round 在半分錢邊界差 0.01。"""
    return pd.Series([round(x, 2) for x in series.values.tolist()], index=series.index)


def v3_scores(o, h, l, c, v_lots):
    """回傳 (評分 Series, 進場訊號 Series)。v_lots 為「張」。進場＝評分達標 + 紅K + 當日上漲。"""
    o, h, l, c = o.round(2), h.round(2), l.round(2), c.round(2)
    ma25 = c.rolling(25).mean()
    ma60 = c.rolling(60).mean()
    vma5 = v_lots.rolling(5).mean()
    vma60 = v_lots.rolling(60).mean()
    low9, high9 = l.rolling(9).min(), h.rolling(9).max()
    rsv = ((c - low9) / (high9 - low9 + 1e-9) * 100).fillna(50)
    k = rsv.ewm(com=2, adjust=False).mean()
    dif = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    macd_hist = dif - dif.ewm(span=9, adjust=False).mean()
    high20 = h.rolling(20).max()

    low5 = l.rolling(5).min() * 0.99
    stop = _py_round2(pd.Series(np.maximum(ma25.values, low5.values), index=c.index))
    risk = (c - stop) / c
    target = _py_round2(c + (c - stop) * 2.5)
    amt_e = c * v_lots / 100000.0

    conds = [
        c >= ma25,                                              # C1 站上 25MA
        vma5 > vma60,                                           # C2 5MV > 60MV
        v_lots >= vma5 * 0.95,                                  # C3 當日量 >= 5MV 的 95%
        ma60 > ma60.shift(4),                                   # C4 季線走揚
        c >= high20.shift(1) * 0.985,                           # C5 逼近/突破 20 日高
        k >= 60,                                                # C6 K >= 60
        macd_hist > macd_hist.shift(1),                         # C7 MACD 柱放大
        (risk >= 0.01) & (risk <= 0.075),                       # C8 停損幅度 1%~7.5%
        (c > stop) & ((target - c) / (c - stop + 1e-9) >= 2.49),  # C9 風報比
        amt_e >= V3_TURNOVER_E,                                 # C10 成交值 >= 7.8 億
    ]
    score = sum(x.astype(int) for x in conds)
    entry = (score >= V3_MIN_SCORE) & (c > o) & (c > c.shift(1))
    return score, entry


def simulate_v3(O, H, L, C, V, max_hold=MAX_HOLD, slip=SLIPPAGE, group_codes=None):
    """
    V3 回測：前一天收盤出訊號 → 隔天開盤價進場（含滑價）。
    每日收盤檢查：收盤 <= 成本*(1-10%) → 隔天開盤全賣；漲到 10/15/20% 各賣 1/3。
    停損後 V3_COOLDOWN_DAYS 個交易日內不再買同一檔。每檔固定 1/max_hold 資金，
    部分賣出的資金當現金，要等該檔完全出場才釋出新的持股名額。
    """
    cols = C.columns
    n, T = len(cols), len(C)
    score = np.zeros((T, n))
    entry = np.zeros((T, n), bool)
    for j, t in enumerate(cols):
        s, e = v3_scores(O[t], H[t], L[t], C[t], V[t] / 1000.0)
        score[:, j] = s.values
        entry[:, j] = e.values
    if group_codes is not None:
        # 同族群規則：當天族群內有 V3 訊號的檔數 >= 門檻，該族群的訊號股才可買；無族群者不能買
        codes = [x.split(".")[0] for x in cols]
        gnames = sorted({g for cd in codes for g in group_codes.get(cd, ())})
        gi = {g: i for i, g in enumerate(gnames)}
        M = np.zeros((n, len(gnames)), dtype=np.int32)
        for j, cd in enumerate(codes):
            for g in group_codes.get(cd, ()):
                M[j, gi[g]] = 1
        cnt = entry.astype(np.int32) @ M
        grp_ok = (cnt >= V3_MIN_GROUP_SIGNALS).astype(np.int32)
        entry = entry & ((grp_ok @ M.T) > 0)
    o, c = O.values.astype(float), C.values.astype(float)
    gain_pct = C.pct_change(fill_method=None).values * 100
    key = np.where(entry, score * 1000 + np.nan_to_num(gain_pct), -np.inf)

    tp_lv = np.array([lv for lv, _ in V3_TP_LEVELS])
    cum0 = np.concatenate([[0.0], np.cumsum([f for _, f in V3_TP_LEVELS])])

    held = np.zeros(n, bool)
    cost = np.zeros(n)
    frac = np.zeros(n)                       # 剩餘部位佔原始部位的比例
    stage = np.zeros(n, int)                 # 已觸發的停利段數
    cool = np.full(n, -1, dtype=int)         # 該 index 之後才可再進場
    pend_stop = np.zeros(n, bool)
    pend_tp = np.zeros(n)
    pend_buy = np.zeros(n, bool)
    pend_key = np.full(n, -np.inf)
    daily = np.zeros(T)
    n_buys = 0

    with np.errstate(all="ignore"):
        for t in range(1, T):
            pc, ot, ct = c[t - 1], o[t], c[t]
            can = np.isfinite(ot) & (ot > 0)
            ok_pc = np.isfinite(pc) & (pc > 0)
            pend_stop &= held
            pend_tp = np.where(held, pend_tp, 0.0)

            # 1) 開盤賣出前一天決定的單
            sell_all = held & pend_stop & can
            sell_part = held & ~pend_stop & (pend_tp > 0) & can
            sold = np.where(sell_all, frac, np.where(sell_part, np.minimum(pend_tp, frac), 0.0))
            gap = np.where(sold > 0, sold * (ot * (1 - slip) / np.where(ok_pc, pc, np.nan) - 1), 0.0)
            gap = np.nan_to_num(gap)
            pend_stop = pend_stop & ~sell_all
            pend_tp = np.where(sell_all | sell_part, 0.0, pend_tp)
            frac_rem = frac - sold
            frac_rem = np.where(frac_rem < 1e-6, 0.0, frac_rem)
            stay = held & (frac_rem > 0)
            ret_cont = np.where(stay & np.isfinite(ct) & ok_pc, frac_rem * (ct / pc - 1), 0.0)

            # 2) 開盤買進前一天的訊號
            free = max_hold - int(stay.sum())
            new = np.zeros(n, bool)
            if free > 0:
                cand = np.where(pend_buy & ~stay & can & np.isfinite(ct) & (cool <= t))[0]
                if len(cand):
                    new[cand[np.argsort(-pend_key[cand])[:free]]] = True
            entry_px = ot * (1 + slip)
            ret_new = np.where(new, ct / entry_px - 1, 0.0)
            cost = np.where(new, entry_px, cost)
            frac = np.where(new, 1.0, np.where(stay, frac_rem, 0.0))
            stage = np.where(new, 0, stage)
            pend_stop = pend_stop & ~new
            pend_tp = np.where(new, 0.0, pend_tp)
            held = stay | new
            nb = int(new.sum())
            n_buys += nb

            trade_cost = sold.sum() * tb.SELL_FEE + nb * tb.BUY_FEE
            cash_slots = (max_hold - int(held.sum())) + float((1 - frac[held]).sum())
            daily[t] = ((ret_cont.sum() + ret_new.sum() + gap.sum() - trade_cost) / max_hold
                        + cash_slots / max_hold * CASH_YIELD / 252)

            # 3) 收盤後：檢查停損 / 停利，產生隔天要執行的單
            valid = held & np.isfinite(ct)
            g = np.where(valid, ct / cost - 1, 0.0)
            stop_hit = valid & (g <= -V3_STOP_LOSS)
            stage_now = np.zeros(n, int)
            for lv in tp_lv:
                stage_now += (g >= lv).astype(int)
            tp_trig = valid & ~stop_hit & (stage_now > stage)
            sell_frac = cum0[stage_now] - cum0[stage]
            pend_tp = np.where(tp_trig, pend_tp + sell_frac, pend_tp)
            stage = np.where(tp_trig, stage_now, stage)
            pend_stop = pend_stop | stop_hit
            cool = np.where(stop_hit, t + 1 + V3_COOLDOWN_DAYS, cool)
            pend_buy = entry[t].copy()
            pend_key = key[t].copy()
    return pd.Series(daily, index=C.index), n_buys


# =====================================================================
# 第 1 部分：實戰版回測（最多 MAX_HOLD 檔 + 滑價）
# =====================================================================
def build_signals(px, mkt_ok=None):
    """每個機器人、每檔股票的持倉訊號（收盤後產生）。market=True 的機器人會再套用大盤濾網。"""
    sigs = {}
    for name, spec in BOTS2.items():
        cols = {t: spec["fn"](px[t].dropna()) for t in px.columns}
        sig = pd.DataFrame(cols).reindex(px.index).ffill().fillna(0).astype(bool)
        if spec.get("market"):
            if mkt_ok is None:
                m = np.zeros(len(px), dtype=bool)
            else:
                m = mkt_ok.reindex(px.index).ffill().fillna(False).astype(bool).values
            sig = pd.DataFrame(sig.values & m[:, None], index=sig.index, columns=sig.columns)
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


def run_backtest2(demo=False, with_v3=False):
    F = None
    groups = None
    if with_v3 and V3_REQUIRE_GROUP and not demo:       # 先檢查族群檔，避免下載 15 分鐘後才發現缺檔
        groups = load_groups()
        if groups is None:
            sys.exit("找不到族群檔（groups.csv / groups.xlsx / 紀錄999.xlsm），V3 的同族群規則無法執行。"
                     "請上傳族群檔，或把 V3_REQUIRE_GROUP 改成 False。")
    if with_v3:
        F = load_demo_ohlcv() if demo else load_real_ohlcv()
        px = F["Close"].sort_index()
    else:
        data = tb.load_demo() if demo else tb.load_real()
        if not data:
            sys.exit("沒有抓到任何資料。")
        px = pd.DataFrame(data).sort_index()
    print(f"\n{px.shape[1]} 檔標的，{px.index[0].date()} ~ {px.index[-1].date()}")
    score = px.ffill().pct_change(60, fill_method=None)
    bench = load_bench(px.index, demo)
    mkt_ok = (bench > bench.rolling(200).mean()) if bench is not None else None
    if mkt_ok is None:
        print("[警告] 沒有 0050 資料，大盤濾網機器人會一直空手。")
    sigs = build_signals(px, mkt_ok)

    dailies, trades = {}, {}
    for name, sig in sigs.items():
        dailies[name], trades[name] = simulate(px, sig, score)
    if with_v3:
        print("計算 V3 十點評分與停利停損回測中...")
        if V3_REQUIRE_GROUP and demo:
            groups = load_groups(demo_cols=F["Close"].columns)
        dailies[V3_NAME], trades[V3_NAME] = simulate_v3(
            F["Open"], F["High"], F["Low"], F["Close"], F["Volume"], group_codes=groups)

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


def v3_rule_text():
    tp = "、".join(f"+{lv*100:.0f}% 賣 {fr*100:.0f}%" for lv, fr in V3_TP_LEVELS)
    return (f"我的 V3：評分 ≥ {V3_MIN_SCORE} 星 + 紅K + 當日上漲進場；收盤跌破成本 -{V3_STOP_LOSS*100:.0f}% 隔天開盤全賣；"
            f"{tp}（占原始部位）；停損後 {V3_COOLDOWN_DAYS} 個交易日不再買同一檔。"
            + (f"同族群當天至少 {V3_MIN_GROUP_SIGNALS} 檔（含自己）同時出現訊號才可買進，沒有族群資料者不買。"
               if V3_REQUIRE_GROUP else ""))


def write_results2(df, curves, periods, with_v3=False):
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
    v3_note = f"<p class='note'>{v3_rule_text()} 停損以收盤價判斷、隔天開盤成交，跳空時實際虧損可能超過 10%。</p>" if with_v3 else ""
    rules_html = "<p class='note'>" + "<br>".join(BOT_RULES) + "</p>"
    gen_time = (datetime.now(timezone.utc) + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")
    gen_note = (f"<p class='note'>📅 本頁產生時間：{gen_time}（台灣時間）｜V3 同族群規則："
                + (f"開（至少 {V3_MIN_GROUP_SIGNALS} 檔）" if (with_v3 and V3_REQUIRE_GROUP) else "關／未含 V3") + "</p>")
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>台股機器人實戰版</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{CSS}</style>
<h2>台股機器人績效排行榜（實戰版）</h2>{gen_note}{rules_html}
<p class="note">每個機器人最多同時持有 {MAX_HOLD} 檔（每檔 1/{MAX_HOLD} 資金），已計入手續費、證交稅、單邊滑價 {SLIPPAGE*100:.1f}%，空手資金年息 {CASH_YIELD*100:.0f}%。
同時有訊號太多時，其他機器人挑 60 日動能最強的；V3 依評分與漲幅排序。</p>{v3_note}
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
def new_bot():
    return {"cash": float(tb.INIT_CASH), "positions": {}, "pending": None,
            "equity_hist": {}, "trades": []}


def fill_orders(bot, pend, opn_row, date_s, slip=SLIPPAGE):
    """用成交日的開盤價成交：先賣後買。停牌/沒開盤價的單直接略過。"""
    notes = pend.get("notes") or {}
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
                              "price": round(px_, 2), "pnl": round(pnl), "note": notes.get(t, "")})
        del bot["positions"][t]
    for t, (n_sell, new_stage) in (pend.get("partial") or {}).items():
        pos = bot["positions"].get(t)
        p = opn_row.get(t, np.nan)
        if pos is None or not (p > 0):
            continue
        n = min(int(n_sell), pos["shares"])
        if n <= 0:
            continue
        px_ = float(p) * (1 - slip)
        gross = n * px_
        fee = gross * tb.SELL_FEE
        bot["cash"] += gross - fee
        pnl = gross - fee - n * pos["cost"] * (1 + tb.BUY_FEE)
        bot["trades"].append({"date": date_s, "side": "賣", "ticker": t, "shares": n,
                              "price": round(px_, 2), "pnl": round(pnl), "note": notes.get(t, "")})
        pos["shares"] -= n
        pos["stage"] = int(new_stage)
        if pos["shares"] <= 0:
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
        bot["positions"][t] = {"shares": shares, "cost": px_, "orig": shares, "stage": 0}
        bot["trades"].append({"date": date_s, "side": "買", "ticker": t, "shares": shares,
                              "price": round(px_, 2), "pnl": None, "note": notes.get(t, "")})


def decide(spec, bot, close, elig, asof, equity, mflag=True):
    """依最新收盤算訊號，產生明天開盤要執行的訂單（原本 5 個機器人）。"""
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
        sig = int(spec["fn"](s).iloc[-1])
        if sig and spec.get("market"):
            sig = int(mflag)
        if t in held:
            (keep.add(t) if sig else sells.append(t))
        elif sig:
            mom = float(s.iloc[-1] / s.iloc[-61] - 1) if len(s) > 61 else -1e9
            cands.append((mom, t))
    free = MAX_HOLD - len(keep)
    cands.sort(reverse=True)
    buys = [t for _, t in cands[:max(free, 0)]]
    return {"date": asof.strftime("%Y-%m-%d"), "sells": sells, "partial": {}, "notes": {},
            "buys": buys, "slot": equity / MAX_HOLD}


def decide_v3(bot, F, elig, asof, equity, groups=None):
    """我的 V3：先檢查持股的停損/停利，再找新的進場標的。"""
    close, opn, high, low, vol = F["Close"], F["Open"], F["High"], F["Low"], F["Volume"]
    asof_s = asof.strftime("%Y-%m-%d")
    cooldown = bot.setdefault("cooldown", {})
    held = set(bot["positions"])
    sells, partial, notes, keep = [], {}, {}, set()

    for t in held:
        pos = bot["positions"][t]
        s = close[t].dropna() if t in close.columns else pd.Series(dtype=float)
        if len(s) == 0 or s.index[-1] != asof:       # 今天沒報價 → 不動作
            keep.add(t)
            continue
        gain = float(s.iloc[-1]) / pos["cost"] - 1
        if gain <= -V3_STOP_LOSS:
            sells.append(t)
            notes[t] = f"停損 {gain*100:.1f}%"
            cooldown[t] = asof_s
            continue
        stage_done = int(pos.get("stage", 0))
        stage_now = sum(gain >= lv for lv, _ in V3_TP_LEVELS)
        if stage_now > stage_done:
            if stage_now >= len(V3_TP_LEVELS):
                sells.append(t)
                notes[t] = f"停利(最後一段) +{gain*100:.1f}%"
                continue
            portion = sum(fr for _, fr in V3_TP_LEVELS[stage_done:stage_now])
            n_sell = int(round(pos.get("orig", pos["shares"]) * portion))
            if n_sell >= pos["shares"]:
                sells.append(t)
                notes[t] = f"停利 +{gain*100:.1f}%（全賣）"
                continue
            if n_sell > 0:
                partial[t] = [n_sell, stage_now]
                notes[t] = f"分批停利 第{stage_now}段 +{gain*100:.1f}%"
        keep.add(t)

    # 1) 先算今天所有標的的 V3 訊號（已持有的也算，因為它們也屬於「同族群有出來」）
    sig = {}
    for t in set(elig) | held:
        if t not in close.columns:
            continue
        df = pd.DataFrame({"o": opn[t], "h": high[t], "l": low[t], "c": close[t], "v": vol[t] / 1000.0}).dropna()
        if len(df) < 100 or df.index[-1] != asof:
            continue
        score, entry = v3_scores(df["o"], df["h"], df["l"], df["c"], df["v"])
        if bool(entry.iloc[-1]):
            sig[t] = (int(score.iloc[-1]), float(df["c"].iloc[-1] / df["c"].iloc[-2] - 1) * 100)

    # 2) 同族群規則
    best_group = {}
    if V3_REQUIRE_GROUP:
        if not groups:
            print("[警告] 找不到族群檔，V3 今天不進場（仍會處理停損停利）。")
            ok = set()
        else:
            cnt = collections.Counter()
            for t in sig:
                for g in groups.get(t.split(".")[0], ()):
                    cnt[g] += 1
            ok = set()
            for t in sig:
                qual = [(cnt[g], g) for g in groups.get(t.split(".")[0], ()) if cnt[g] >= V3_MIN_GROUP_SIGNALS]
                if qual:
                    ok.add(t)
                    best_group[t] = max(qual)
    else:
        ok = set(sig)

    cands = []
    for t in ok:
        if t in held:
            continue
        d = cooldown.get(t)
        if d is not None and int((close.index > pd.Timestamp(d)).sum()) < V3_COOLDOWN_DAYS:
            continue
        cands.append((sig[t][0], sig[t][1], t))
    cands.sort(reverse=True)
    free = MAX_HOLD - len(keep)
    buys = []
    for sc, g, t in cands[:max(free, 0)]:
        buys.append(t)
        bg = best_group.get(t)
        notes[t] = f"{sc}星 {g:+.1f}%" + (f" 族群[{bg[1]}]{bg[0]}檔" if bg else "")
    return {"date": asof_s, "sells": sells, "partial": partial, "notes": notes,
            "buys": buys, "slot": equity / MAX_HOLD}


def _process_bot(bot, decide_fn, close, opn, last, asof_s):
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
    bot["pending"] = decide_fn(bot, equity)


def paper_step(state, F, bench_close=None, groups=None):
    close, opn, vol = F["Close"], F["Open"], F["Volume"]
    asof = close.index[-1]
    asof_s = asof.strftime("%Y-%m-%d")
    if state.get("last_processed") == asof_s:
        return False
    last = close.ffill().iloc[-1]
    elig = {t for t in close.columns
            if close[t].notna().sum() >= 100 and (close[t] * vol[t]).tail(60).mean() >= tb.MIN_TURNOVER}
    if not state.get("start_date"):
        state["start_date"] = asof_s
    mkt_ok = (bench_close > bench_close.rolling(200).mean()) if bench_close is not None else None
    mflag = _mkt_flag(mkt_ok, asof)
    if mkt_ok is None and any(sp.get("market") for sp in BOTS2.values()):
        print("[警告] 沒有 0050 資料，大盤濾網機器人今天視為空頭（不進場）。")
    for name, spec in BOTS2.items():
        bot = state["bots"].setdefault(name, new_bot())
        _process_bot(bot, lambda b, eq, spec=spec: decide(spec, b, close, elig, asof, eq, mflag),
                     close, opn, last, asof_s)
    if INCLUDE_V3_PAPER:
        vbot = state["bots"].setdefault(V3_NAME, new_bot())
        _process_bot(vbot, lambda b, eq: decide_v3(b, F, elig, asof, eq, groups), close, opn, last, asof_s)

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
    bots = {n: b for n, b in state["bots"].items() if n in active_names()}   # 已淘汰的機器人紀錄仍保留在 json，只是不顯示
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
        first = next(iter(b["equity_hist"]), "")
        rows += (f"<tr><td>{i}. {n}<br><span class='note'>從 {first} 開始</span></td><td>{eq:,.0f}</td><td>{ret*100:+.2f}%</td>"
                 f"<td>{len(b['positions'])}</td><td>{b['cash']:,.0f}</td><td>{len(b['trades'])}</td></tr>")
        p = b.get("pending")
        if p:
            part = "、".join(f"{nm(t)}×{v[0]}股" for t, v in (p.get("partial") or {}).items()) or "—"
            pend_rows += (f"<tr><td>{n}</td><td style='text-align:left'>買：{'、'.join(nm(t) for t in p['buys']) or '—'}"
                          f"<br>賣：{'、'.join(nm(t) for t in p['sells']) or '—'}"
                          f"<br>分批停利：{part}</td></tr>")
        held_rows += (f"<tr><td>{n}</td><td style='text-align:left'>"
                      f"{'、'.join(nm(t) for t in b['positions']) or '（空手）'}</td></tr>")
        alltr += [dict(t, bot=n) for t in b["trades"]]
    alltr.sort(key=lambda x: x["date"], reverse=True)
    tr_rows = "".join(
        f"<tr><td>{t['date']}</td><td>{t['bot']}</td><td>{t['side']}</td><td>{nm(t['ticker'])}</td>"
        f"<td>{t['shares']}</td><td>{t['price']}</td><td>{'' if t['pnl'] is None else format(t['pnl'], ',')}</td>"
        f"<td style='text-align:left'>{t.get('note', '')}</td></tr>"
        for t in alltr[:40])
    html = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>台股機器人模擬盤</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script><style>{CSS}</style>
<h2>台股機器人每日模擬盤</h2>
<p class="note">起始日 {state.get('start_date')}，最近更新 {state.get('last_processed')}。每個機器人 {tb.INIT_CASH:,} 模擬資金，最多 {MAX_HOLD} 檔；
盤後產生訂單，隔天開盤價（含滑價 {SLIPPAGE*100:.1f}%、手續費、證交稅）成交。這是前瞻模擬，不會下真實單。<br>{v3_rule_text()}</p>
<table><tr><th>機器人</th><th>目前權益</th><th>報酬</th><th>持股數</th><th>現金</th><th>成交筆數</th></tr>{rows}</table>
<canvas id="c" height="110"></canvas>
<h3>明天開盤預計執行</h3><table>{pend_rows}</table>
<h3>目前持股</h3><table>{held_rows}</table>
<h3>最近成交（最多 40 筆）</h3>
<table><tr><th>日期</th><th>機器人</th><th>買賣</th><th>股票</th><th>股數</th><th>成交價</th><th>損益</th><th>備註</th></tr>{tr_rows}</table>
<p class="note">資料來自 Yahoo Finance（還原股價，股息以還原價近似）。累積幾個月之後，這份績效才有參考價值。後來才加入的機器人，曲線會從加入那天才開始。</p>
{chart_script('c', dates, datasets)}</html>"""
    with open("paper_dashboard.html", "w", encoding="utf-8") as f:
        f.write(html)


def run_paper():
    tickers = tb.get_tickers()
    names = {}
    if os.path.exists("stock_list.csv"):
        sl = pd.read_csv("stock_list.csv", dtype=str)
        names = dict(zip(sl["ticker"], sl["name"]))
    F = download_recent(tickers)
    if F["Close"].empty:
        sys.exit("下載不到資料，請檢查網路。")
    # 如果現在還沒收盤，今天那根 K 棒是不完整的，要丟掉
    now_tw = datetime.now(timezone.utc) + timedelta(hours=8)
    if F["Close"].index[-1].date() == now_tw.date() and now_tw.hour * 60 + now_tw.minute < 14 * 60 + 30:
        print("目前還沒收盤（或資料未完整），忽略今天的資料。")
        F = {k: v.iloc[:-1] for k, v in F.items()}
    bench = load_bench(F["Close"].index)
    state = load_state()
    groups = load_groups() if (INCLUDE_V3_PAPER and V3_REQUIRE_GROUP) else None
    if paper_step(state, F, bench, groups):
        save_state(state)
        write_paper_html(state, names)
        print(f"\n模擬盤已更新到 {state['last_processed']}。用瀏覽器打開 paper_dashboard.html 查看。")
        for n, b in state["bots"].items():
            if n not in active_names():
                continue
            eq = list(b["equity_hist"].values())[-1]
            p = b["pending"]
            print(f"  {n}: 權益 {eq:,.0f}（{(eq / tb.INIT_CASH - 1) * 100:+.2f}%），持股 {len(b['positions'])}，"
                  f"明天預計 買 {len(p['buys'])} / 賣 {len(p['sells'])} / 分批停利 {len(p.get('partial') or {})}")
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
        v3 = "--v3" in sys.argv
        res, cur, per = run_backtest2("--demo" in sys.argv, v3)
        board = print_backtest2(res, per)
        write_results2(board, cur, per, with_v3=v3)
