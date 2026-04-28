# -*- coding: utf-8 -*-
"""
历史数据下载 + 双框架训练一键脚本
  Step 1 — 下载 5 年历史数据（A股+美股+港股+日经+韩股）
  Step 2 — Qlib  LightGBM 训练（每个市场独立）
  Step 3 — FinRL PPO + SAC 训练（A股 / 美股 / 混合组合）
"""

import os, sys, json, time, logging
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CACHE_DIR = ROOT / "data" / "history"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── 全市场标的池（5年日线） ──────────────────────────────────────
UNIVERSE = {
    "ashare": [
        # 金融
        "600036.SS","601398.SS","601939.SS","601288.SS","000001.SZ",
        "601166.SS","600000.SS","601318.SS","601628.SS","600030.SS",
        # 消费/白酒
        "600519.SS","000858.SZ","000568.SZ","600809.SS","603288.SS",
        "600887.SS","002304.SZ","000596.SZ",
        # 新能源/电池
        "300750.SZ","002594.SZ","300014.SZ","600438.SS","601012.SS",
        "300274.SZ","002459.SZ","688599.SS",
        # 半导体/科技
        "688981.SS","002371.SZ","603501.SS","300782.SZ","688008.SS",
        "002230.SZ","002415.SZ","300059.SZ",
        # 医药
        "600276.SS","603259.SS","300760.SZ","600436.SS","000538.SZ",
        "300122.SZ","688271.SS",
        # 工业/机械
        "600031.SS","000333.SZ","000651.SZ","600690.SS","002475.SZ",
        "300124.SZ","601100.SS",
        # 能源/化工
        "600309.SS","601857.SS","600028.SS","601088.SS","601899.SS",
        "002460.SZ","600309.SS",
        # 交通/其他
        "600900.SS","601919.SS","600519.SS","601668.SS","600585.SS",
    ],
    "us": [
        "AAPL","MSFT","NVDA","GOOGL","AMZN","META","TSLA","SMCI",
        "AMD","INTC","QCOM","AVGO","TSM","ASML","MU","ARM",
        "JPM","GS","MS","BAC","WFC","BRK-B",
        "JNJ","PFE","MRK","ABBV","LLY","UNH",
        "XOM","CVX","COP","SLB",
        "COST","WMT","TGT","HD","NKE",
        "NFLX","DIS","CMCSA",
    ],
    "hk": [
        "0700.HK","9988.HK","1810.HK","0005.HK","0941.HK",
        "0388.HK","3690.HK","9618.HK","2318.HK","1398.HK",
        "0883.HK","0939.HK","1299.HK","2382.HK","0669.HK",
    ],
    "jp": [
        "7203.T","6758.T","9984.T","8306.T","6861.T",
        "7974.T","4063.T","6367.T","9432.T","7267.T",
        "6501.T","8316.T","9433.T","4519.T","6902.T",
    ],
    "kr": [
        "005930.KS","000660.KS","035420.KS","207940.KS",
        "006400.KS","005380.KS","035720.KS","051910.KS",
        "000270.KS","066570.KS","034220.KS","028260.KS",
    ],
}


# ══════════════════════════════════════════════════════════════════
# Step 1 — 历史数据下载
# ══════════════════════════════════════════════════════════════════

def download_one(symbol: str, period: str = "5y") -> dict:
    cache_file = CACHE_DIR / f"{symbol.replace('.','_')}.parquet"
    if cache_file.exists():
        age_days = (time.time() - cache_file.stat().st_mtime) / 86400
        if age_days < 1:
            return {"symbol": symbol, "ok": True, "rows": pd.read_parquet(cache_file).shape[0], "cached": True}

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(period=period, interval="1d", auto_adjust=True)
        if df is None or df.empty:
            return {"symbol": symbol, "ok": False, "rows": 0, "error": "空数据"}
        df.columns = [c.lower().replace(" ", "_") for c in df.columns]
        if hasattr(df.index, "tz") and df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index().dropna(how="all")
        df.to_parquet(cache_file)
        return {"symbol": symbol, "ok": True, "rows": len(df), "cached": False}
    except Exception as e:
        return {"symbol": symbol, "ok": False, "rows": 0, "error": str(e)[:80]}


def step1_download(workers: int = 5) -> dict:
    print("\n" + "═"*65)
    print("Step 1 — 下载历史数据（5年日线）")
    print("═"*65)

    all_symbols = [(s, mkt) for mkt, syms in UNIVERSE.items() for s in syms]
    # 去重
    seen = set()
    tasks = []
    for s, mkt in all_symbols:
        if s not in seen:
            seen.add(s)
            tasks.append(s)

    print(f"标的总数: {len(tasks)}  并发: {workers}")
    t0 = time.time()

    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(download_one, s): s for s in tasks}
        for fut in as_completed(futs):
            r    = fut.result()
            done += 1
            results[r["symbol"]] = r
            tag = "缓存" if r.get("cached") else ("✓" if r["ok"] else "✗")
            print(f"  [{done:3d}/{len(tasks)}] {tag}  {r['symbol']:<16} "
                  f"{r['rows']:>5} 行  {r.get('error','')[:40]}", end="\r")

    ok  = sum(1 for r in results.values() if r["ok"])
    bad = len(results) - ok
    print(f"\n下载完成：成功 {ok}  失败 {bad}  耗时 {time.time()-t0:.0f}s")
    return results


def load_cached(symbol: str) -> pd.DataFrame:
    from modules.indicators import calculate_all_indicators
    f = CACHE_DIR / f"{symbol.replace('.','_')}.parquet"
    if not f.exists():
        return pd.DataFrame()
    df = pd.read_parquet(f)
    if "close" not in df.columns:
        return pd.DataFrame()
    return calculate_all_indicators(df)


# ══════════════════════════════════════════════════════════════════
# Step 2 — Qlib LightGBM 训练
# ══════════════════════════════════════════════════════════════════

def _build_multi_symbol_dataset(symbols: list[str],
                                 start: str = "2019-01-01") -> tuple:
    """拼接多标的 DataFrame，返回 (X, y_cls, y_reg)"""
    from modules.indicators import calculate_all_indicators

    frames_X, frames_y3, frames_y5 = [], [], []
    for sym in symbols:
        df = load_cached(sym)
        if df.empty or len(df) < 100:
            continue
        df = df[df.index >= pd.Timestamp(start)]

        # 特征
        feat_cols = [c for c in df.columns
                     if c not in ("open","high","low","close","volume","dividends","stock_splits")
                     and not c.startswith("_")]
        X = df[feat_cols].replace([np.inf,-np.inf], np.nan)

        # 标签：分类（3日/5日）
        for n, frames in [(3, frames_y3), (5, frames_y5)]:
            fut = df["close"].pct_change(n).shift(-n)
            lbl = pd.Series(1, index=df.index, dtype=int)
            lbl[fut >  0.02] = 2
            lbl[fut < -0.02] = 0
            frames.append(lbl.reindex(X.index))

        frames_X.append(X)

    if not frames_X:
        return None, None, None

    X_all  = pd.concat(frames_X)
    y3_all = pd.concat(frames_y3)
    y5_all = pd.concat(frames_y5)

    idx = X_all.index.intersection(y3_all.dropna().index).intersection(y5_all.dropna().index)
    return X_all.loc[idx].fillna(0), y3_all.loc[idx].astype(int), y5_all.loc[idx].astype(int)


def step2_qlib(train_end="2023-06-30", valid_end="2024-06-30"):
    try:
        import lightgbm as lgb
    except ImportError:
        print("lightgbm 未安装，跳过 Qlib 训练")
        return {}

    from sklearn.metrics import accuracy_score

    print("\n" + "═"*65)
    print("Step 2 — Qlib LightGBM 训练")
    print("═"*65)

    results = {}
    report_dir = ROOT / "qlib_reports"
    report_dir.mkdir(exist_ok=True)

    for market, symbols in UNIVERSE.items():
        # 去重
        syms = list(dict.fromkeys(symbols))
        print(f"\n[{market.upper()}] 加载 {len(syms)} 只标的数据...")
        t0 = time.time()

        X, y3, y5 = _build_multi_symbol_dataset(syms)
        if X is None or len(X) < 200:
            print(f"  [{market}] 有效样本不足，跳过")
            continue

        # 时序分割
        tr = X.index <= pd.Timestamp(train_end)
        va = (X.index > pd.Timestamp(train_end)) & (X.index <= pd.Timestamp(valid_end))
        te = X.index > pd.Timestamp(valid_end)

        print(f"  样本: 训练={tr.sum()}  验证={va.sum()}  测试={te.sum()}  特征={X.shape[1]}")

        mkt_result = {"market": market, "label_configs": {}}

        for label_name, y in [("3日", y3), ("5日", y5)]:
            X_tr, y_tr = X[tr], y[tr]
            X_va, y_va = X[va], y[va]
            X_te, y_te = X[te], y[te]

            if len(X_tr) < 50 or len(X_va) < 10:
                continue

            dtrain = lgb.Dataset(X_tr, label=y_tr)
            dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain)

            params = dict(
                objective="multiclass", num_class=3,
                metric="multi_logloss", learning_rate=0.05,
                num_leaves=63, max_depth=-1,
                min_data_in_leaf=20, feature_fraction=0.8,
                bagging_fraction=0.8, bagging_freq=5,
                lambda_l1=0.1, lambda_l2=0.1,
                verbose=-1, seed=42,
            )
            cb = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)]
            model = lgb.train(params, dtrain, num_boost_round=1000,
                              valid_sets=[dvalid], callbacks=cb)

            va_pred = model.predict(X_va).argmax(axis=1)
            te_pred = model.predict(X_te).argmax(axis=1) if te.sum() > 0 else []

            va_acc = accuracy_score(y_va, va_pred)
            te_acc = accuracy_score(y_te, te_pred) if len(te_pred) > 0 else 0

            # 特征重要性 top10
            imp = dict(zip(X.columns, model.feature_importance("gain")))
            top10 = dict(sorted(imp.items(), key=lambda x: x[1], reverse=True)[:10])

            # 保存模型
            model_path = ROOT / "models" / f"qlib_{market}_{label_name.replace('日','d')}.txt"
            model_path.parent.mkdir(exist_ok=True)
            model.save_model(str(model_path))

            mkt_result["label_configs"][label_name] = {
                "valid_acc":   round(va_acc, 4),
                "test_acc":    round(te_acc, 4),
                "best_iter":   model.best_iteration,
                "top10_features": top10,
            }
            print(f"  {label_name}预测  验证准确率: {va_acc:.3f}  "
                  f"测试准确率: {te_acc:.3f}  迭代: {model.best_iteration}")

        mkt_result["elapsed_sec"] = round(time.time() - t0, 1)
        results[market] = mkt_result

    # 保存报告
    rp = report_dir / f"qlib_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    rp.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nQlib 报告: {rp}")
    return results


# ══════════════════════════════════════════════════════════════════
# Step 3 — FinRL PPO + SAC 训练
# ══════════════════════════════════════════════════════════════════

def _build_finrl_df(symbols: list[str], start: str = "2019-01-01",
                    end: str = "2024-12-31") -> pd.DataFrame:
    from modules.indicators import calculate_all_indicators

    TECH = ["macd","macd_hist","rsi14","cci","kdj_k","boll_pct_b","vol_ratio","atr14"]
    frames = []
    for sym in symbols:
        df = load_cached(sym)
        if df.empty or len(df) < 100:
            continue
        df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        if len(df) < 50:
            continue
        row = pd.DataFrame({
            "date":   df.index.strftime("%Y-%m-%d"),
            "tic":    sym,
            "open":   df["open"].round(4),
            "high":   df["high"].round(4),
            "low":    df["low"].round(4),
            "close":  df["close"].round(4),
            "volume": df["volume"].fillna(0),
        })
        for c in TECH:
            row[c] = df[c].round(4) if c in df.columns else 0.0
        row["turbulence"] = 0.0
        frames.append(row)

    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out.replace([np.inf,-np.inf], np.nan).fillna(0).sort_values(["date","tic"]).reset_index(drop=True)


def _eval_agent(model, env) -> dict:
    """直接在 raw env 上运行，手动应用 VecNormalize 的 obs 归一化统计。
    DummyVecEnv 在 done=True 时会自动 reset（清空 portfolio_log），所以不用 DummyVecEnv 包装。"""
    from stable_baselines3.common.vec_env import VecNormalize
    import copy

    vec_norm = model.env if isinstance(model.env, VecNormalize) else None

    obs, _ = env.reset()
    done = False
    while not done:
        # 手动应用 obs 归一化（与训练时 VecNormalize 一致）
        if vec_norm is not None:
            obs_norm = np.clip(
                (obs - vec_norm.obs_rms.mean) / np.sqrt(vec_norm.obs_rms.var + 1e-8),
                -vec_norm.clip_obs, vec_norm.clip_obs,
            ).astype(np.float32)
            action, _ = model.predict(obs_norm[np.newaxis], deterministic=True)
            action = action[0]
        else:
            action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(action)

    log = env.get_portfolio_log()
    if log.empty:
        return {}
    v = log["value"].values
    ret  = (v[-1]-v[0])/v[0]*100
    peak = np.maximum.accumulate(v)
    dd   = float(((peak-v)/(peak+1e-8)*100).max())
    rets = pd.Series(v).pct_change().dropna()
    shrp = float((rets.mean()*252-0.03)/(rets.std()*np.sqrt(252)+1e-8))
    return {"total_return_pct": round(ret,2), "max_drawdown_pct": round(dd,2),
            "sharpe": round(shrp,2), "final_value": round(float(v[-1]),2)}


def step3_finrl(train_end="2023-06-30", valid_end="2024-06-30",
                timesteps: int = 100_000):
    from finrl_integration.env.multi_market_env import MultiMarketTradingEnv, TRANSACTION_COST

    print("\n" + "═"*65)
    print("Step 3 — FinRL PPO + SAC 训练")
    print("═"*65)

    report_dir = ROOT / "finrl_reports"
    report_dir.mkdir(exist_ok=True)
    all_results = {}

    # 训练任务：(名称, 标的列表, 交易成本)
    jobs = [
        ("ashare_top8",  list(dict.fromkeys(UNIVERSE["ashare"]))[:8],  TRANSACTION_COST["ashare"]),
        ("us_top8",      list(dict.fromkeys(UNIVERSE["us"]))[:8],      TRANSACTION_COST["us"]),
        ("hk_top6",      list(dict.fromkeys(UNIVERSE["hk"]))[:6],      TRANSACTION_COST["hk"]),
        ("mixed_a_us",
         list(dict.fromkeys(UNIVERSE["ashare"]))[:4] + list(dict.fromkeys(UNIVERSE["us"]))[:4],
         TRANSACTION_COST["ashare"]),
    ]

    for job_name, syms, tc in jobs:
        print(f"\n─── {job_name}  ({len(syms)} 只) ───────────────────────")
        df = _build_finrl_df(syms, end="2024-12-31")
        if df.empty or df["tic"].nunique() < 2:
            print(f"  数据不足，跳过")
            continue

        tr_df = df[df["date"] <= pd.Timestamp(train_end)].reset_index(drop=True)
        va_df = df[(df["date"] > pd.Timestamp(train_end)) &
                   (df["date"] <= pd.Timestamp(valid_end))].reset_index(drop=True)
        te_df = df[df["date"] > pd.Timestamp(valid_end)].reset_index(drop=True)

        if len(tr_df["date"].unique()) < 20:
            print(f"  训练数据不足，跳过")
            continue

        print(f"  训练: {len(tr_df['date'].unique())} 日  "
              f"验证: {len(va_df['date'].unique())} 日  "
              f"测试: {len(te_df['date'].unique())} 日")

        job_result = {}

        for agent_name in ["ppo", "sac"]:
            print(f"  训练 {agent_name.upper()}  timesteps={timesteps}...")
            t0 = time.time()
            try:
                train_env = MultiMarketTradingEnv(tr_df, transaction_cost=tc)

                if agent_name == "ppo":
                    from finrl_integration.agents.ppo_agent import make_ppo
                    model = make_ppo(train_env)
                else:
                    from finrl_integration.agents.sac_agent import make_sac
                    model = make_sac(train_env)

                model.learn(total_timesteps=timesteps, progress_bar=False,
                            reset_num_timesteps=True)

                # 保存
                mpath = ROOT / "models" / "rl" / f"{agent_name}_{job_name}.zip"
                mpath.parent.mkdir(parents=True, exist_ok=True)
                model.save(str(mpath))

                # 评估
                va_res = _eval_agent(model, MultiMarketTradingEnv(va_df, transaction_cost=tc)) if not va_df.empty else {}
                te_res = _eval_agent(model, MultiMarketTradingEnv(te_df, transaction_cost=tc)) if not te_df.empty else {}

                elapsed = round(time.time()-t0, 1)
                print(f"    验证: 收益={va_res.get('total_return_pct','—'):>7}%  "
                      f"夏普={va_res.get('sharpe','—')}  "
                      f"回撤={va_res.get('max_drawdown_pct','—')}%  "
                      f"耗时={elapsed}s")

                job_result[agent_name] = {
                    "model_path": str(mpath),
                    "valid": va_res, "test": te_res,
                    "elapsed_sec": elapsed,
                }
            except Exception as e:
                print(f"    {agent_name.upper()} 训练失败: {e}")
                job_result[agent_name] = {"error": str(e)}

        all_results[job_name] = job_result

    rp = report_dir / f"finrl_{datetime.now().strftime('%Y%m%d_%H%M')}.json"
    rp.write_text(json.dumps(all_results, ensure_ascii=False, indent=2, default=str))
    print(f"\nFinRL 报告: {rp}")
    return all_results


# ══════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-qlib",     action="store_true")
    parser.add_argument("--skip-finrl",    action="store_true")
    parser.add_argument("--workers",  type=int, default=5)
    parser.add_argument("--timesteps",type=int, default=100_000)
    parser.add_argument("--train-end", default="2023-06-30")
    parser.add_argument("--valid-end", default="2024-06-30")
    args = parser.parse_args()

    T0 = time.time()
    print(f"\n{'='*65}")
    print(f"  量化双框架训练  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*65}")

    if not args.skip_download:
        step1_download(workers=args.workers)

    if not args.skip_qlib:
        step2_qlib(args.train_end, args.valid_end)

    if not args.skip_finrl:
        step3_finrl(args.train_end, args.valid_end, args.timesteps)

    print(f"\n{'='*65}")
    print(f"全部完成  总耗时: {(time.time()-T0)/60:.1f} 分钟")
    print(f"{'='*65}\n")
