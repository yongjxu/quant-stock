# -*- coding: utf-8 -*-
"""
A股全板块龙头股 ML 模型批量训练脚本

用法：
    python train_sector_leaders.py                  # 训练全部
    python train_sector_leaders.py --sector 新能源   # 只训练指定板块
    python train_sector_leaders.py --workers 4       # 并发线程数（默认3）
    python train_sector_leaders.py --retry-failed    # 重试上次失败的

结果保存到：
    models/<symbol>.pkl   （模型文件，供 app.py 直接加载）
    training_report.json  （汇总报告）
"""

import os
import sys
import json
import time
import argparse
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════
# 全板块龙头股定义
# ══════════════════════════════════════════════════════════════════

SECTOR_LEADERS: dict[str, list[tuple[str, str]]] = {

    "银行": [
        ("招商银行",   "600036.SS"),
        ("工商银行",   "601398.SS"),
        ("建设银行",   "601939.SS"),
        ("农业银行",   "601288.SS"),
        ("平安银行",   "000001.SZ"),
        ("兴业银行",   "601166.SS"),
        ("浦发银行",   "600000.SS"),
    ],

    "保险证券": [
        ("中国平安",   "601318.SS"),
        ("中国人寿",   "601628.SS"),
        ("中国太保",   "601601.SS"),
        ("中信证券",   "600030.SS"),
        ("东方财富",   "300059.SZ"),
        ("华泰证券",   "601688.SS"),
        ("国泰君安",   "601211.SS"),
    ],

    "石油能源": [
        ("中国石油",   "601857.SS"),
        ("中国石化",   "600028.SS"),
        ("中海油服",   "601808.SS"),
        ("中国神华",   "601088.SS"),
        ("陕西煤业",   "601225.SS"),
        ("中煤能源",   "601898.SS"),
    ],

    "新能源电池": [
        ("宁德时代",   "300750.SZ"),
        ("比亚迪",     "002594.SZ"),
        ("亿纬锂能",   "300014.SZ"),
        ("国轩高科",   "002074.SZ"),
        ("欣旺达",     "300207.SZ"),
        ("天赐材料",   "002709.SZ"),
    ],

    "光伏风电": [
        ("隆基绿能",   "601012.SS"),
        ("通威股份",   "600438.SS"),
        ("阳光电源",   "300274.SZ"),
        ("晶澳科技",   "002459.SZ"),
        ("天合光能",   "688599.SS"),
        ("金风科技",   "002202.SZ"),
        ("明阳智能",   "601615.SS"),
    ],

    "半导体芯片": [
        ("中芯国际",   "688981.SS"),
        ("北方华创",   "002371.SZ"),
        ("韦尔股份",   "603501.SS"),
        ("澜起科技",   "688008.SS"),
        ("卓胜微",     "300782.SZ"),
        ("圣邦股份",   "300661.SZ"),
        ("兆易创新",   "603986.SS"),
        ("寒武纪",     "688256.SS"),
    ],

    "消费电子": [
        ("立讯精密",   "002475.SZ"),
        ("歌尔股份",   "002241.SZ"),
        ("蓝思科技",   "300433.SZ"),
        ("工业富联",   "601138.SS"),
        ("传音控股",   "688036.SS"),
    ],

    "家用电器": [
        ("美的集团",   "000333.SZ"),
        ("格力电器",   "000651.SZ"),
        ("海尔智家",   "600690.SS"),
        ("海信视像",   "600060.SS"),
        ("老板电器",   "002508.SZ"),
    ],

    "汽车整车": [
        ("上汽集团",   "600104.SS"),
        ("长城汽车",   "601633.SS"),
        ("长安汽车",   "000625.SZ"),
        ("广汽集团",   "601238.SS"),
        ("赛力斯",     "601127.SS"),
    ],

    "汽车零部件": [
        ("福耀玻璃",   "600660.SS"),
        ("华域汽车",   "600741.SS"),
        ("伯特利",     "603596.SS"),
        ("德赛西威",   "002920.SZ"),
        ("均胜电子",   "600699.SS"),
    ],

    "医药生物": [
        ("恒瑞医药",   "600276.SS"),
        ("药明康德",   "603259.SS"),
        ("迈瑞医疗",   "300760.SZ"),
        ("片仔癀",     "600436.SS"),
        ("云南白药",   "000538.SZ"),
        ("智飞生物",   "300122.SZ"),
        ("华兰生物",   "002007.SZ"),
    ],

    "医疗器械": [
        ("迈瑞医疗",   "300760.SZ"),
        ("联影医疗",   "688271.SS"),
        ("乐普医疗",   "300003.SZ"),
        ("南微医学",   "688029.SS"),
        ("鱼跃医疗",   "002223.SZ"),
    ],

    "食品饮料": [
        ("贵州茅台",   "600519.SS"),
        ("五粮液",     "000858.SZ"),
        ("泸州老窖",   "000568.SZ"),
        ("山西汾酒",   "600809.SS"),
        ("古井贡酒",   "000596.SZ"),
        ("海天味业",   "603288.SS"),
        ("伊利股份",   "600887.SS"),
        ("洋河股份",   "002304.SZ"),
    ],

    "农林牧渔": [
        ("牧原股份",   "002714.SZ"),
        ("温氏股份",   "300498.SZ"),
        ("新希望",     "000876.SZ"),
        ("海大集团",   "002311.SZ"),
        ("圣农发展",   "002299.SZ"),
    ],

    "化工": [
        ("万华化学",   "600309.SS"),
        ("恒力石化",   "600346.SS"),
        ("荣盛石化",   "002493.SZ"),
        ("华鲁恒升",   "600426.SS"),
        ("扬农化工",   "600486.SS"),
        ("巨化股份",   "600160.SS"),
    ],

    "钢铁": [
        ("宝钢股份",   "600019.SS"),
        ("中国宝武",   "600019.SS"),
        ("华菱钢铁",   "000932.SZ"),
        ("南钢股份",   "600282.SS"),
        ("方大特钢",   "600507.SS"),
    ],

    "有色金属": [
        ("紫金矿业",   "601899.SS"),
        ("赣锋锂业",   "002460.SZ"),
        ("天齐锂业",   "002466.SZ"),
        ("中国铝业",   "601600.SS"),
        ("铜陵有色",   "000630.SZ"),
        ("华友钴业",   "603799.SS"),
        ("洛阳钼业",   "603993.SS"),
    ],

    "建筑建材": [
        ("中国建筑",   "601668.SS"),
        ("中国中建",   "601668.SS"),
        ("海螺水泥",   "600585.SS"),
        ("中国联合水泥", "000401.SZ"),
        ("东方雨虹",   "002271.SZ"),
        ("北新建材",   "000786.SZ"),
    ],

    "房地产": [
        ("万科A",      "000002.SZ"),
        ("保利发展",   "600048.SS"),
        ("招商蛇口",   "001979.SZ"),
        ("绿地控股",   "600606.SS"),
        ("金地集团",   "600383.SS"),
    ],

    "电力公用": [
        ("长江电力",   "600900.SS"),
        ("国电电力",   "600795.SS"),
        ("华能国际",   "600011.SS"),
        ("大唐发电",   "601991.SS"),
        ("三峡能源",   "600905.SS"),
    ],

    "交通运输": [
        ("中远海控",   "601919.SS"),
        ("招商轮船",   "601872.SS"),
        ("顺丰控股",   "002352.SZ"),
        ("中通快递",   "002352.SZ"),
        ("中国国航",   "601111.SS"),
        ("南方航空",   "600029.SS"),
        ("京沪高铁",   "601816.SS"),
    ],

    "军工": [
        ("中航沈飞",   "600760.SS"),
        ("航发动力",   "600893.SS"),
        ("中直股份",   "600038.SS"),
        ("中航西飞",   "000768.SZ"),
        ("中国重工",   "601989.SS"),
        ("中航电子",   "600372.SS"),
        ("火炬电子",   "603678.SS"),
    ],

    "通信": [
        ("中国移动",   "600941.SS"),
        ("中国电信",   "601728.SS"),
        ("中国联通",   "600050.SS"),
        ("中兴通讯",   "000063.SZ"),
        ("烽火通信",   "600498.SS"),
    ],

    "计算机软件": [
        ("用友网络",   "600588.SS"),
        ("金蝶国际",   "600588.SS"),
        ("恒生电子",   "600570.SS"),
        ("科大讯飞",   "002230.SZ"),
        ("广联达",     "002410.SZ"),
        ("东软集团",   "600718.SS"),
        ("中科软",     "603927.SS"),
    ],

    "人工智能": [
        ("科大讯飞",   "002230.SZ"),
        ("海康威视",   "002415.SZ"),
        ("大华股份",   "002236.SZ"),
        ("旷视科技",   "002415.SZ"),
        ("寒武纪",     "688256.SS"),
        ("商汤科技",   "688010.SS"),
    ],

    "机械设备": [
        ("三一重工",   "600031.SS"),
        ("徐工机械",   "000425.SZ"),
        ("中联重科",   "000157.SZ"),
        ("恒立液压",   "601100.SS"),
        ("浙富控股",   "002266.SZ"),
        ("科德数控",   "688305.SS"),
    ],

    "工业自动化": [
        ("汇川技术",   "300124.SZ"),
        ("埃斯顿",     "002747.SZ"),
        ("绿的谐波",   "688017.SS"),
        ("机器人",     "300024.SZ"),
        ("柏楚电子",   "688188.SS"),
    ],

    "零售商贸": [
        ("中国中免",   "601888.SS"),
        ("永辉超市",   "601933.SS"),
        ("名创优品",   "601888.SS"),
        ("泡泡玛特",   "300416.SZ"),
    ],

    "传媒游戏": [
        ("三六零",     "601360.SS"),
        ("完美世界",   "002624.SZ"),
        ("吉比特",     "603444.SS"),
        ("恺英网络",   "002517.SZ"),
        ("中文传媒",   "600373.SS"),
        ("世纪华通",   "002602.SZ"),
    ],

    "医美消费": [
        ("爱美客",     "300896.SZ"),
        ("华熙生物",   "688363.SS"),
        ("昊海生科",   "688366.SS"),
        ("奥园美谷",   "000615.SZ"),
    ],

    "黄金珠宝": [
        ("中国黄金",   "600916.SS"),
        ("山东黄金",   "600547.SS"),
        ("中金黄金",   "600489.SS"),
        ("周大福",     "002867.SZ"),
        ("老凤祥",     "600612.SS"),
    ],

    "纺织服装": [
        ("海澜之家",   "600398.SS"),
        ("报喜鸟",     "002154.SZ"),
        ("鄂尔多斯",   "000683.SZ"),
        ("华纺股份",   "600448.SS"),
    ],

    "教育": [
        ("中公教育",   "002607.SZ"),
        ("学大教育",   "000526.SZ"),
        ("昂立教育",   "600661.SS"),
    ],
}


# ══════════════════════════════════════════════════════════════════
# 去重：同一 symbol 只训练一次
# ══════════════════════════════════════════════════════════════════

def build_task_list(sector_filter: str = None) -> list[dict]:
    seen = set()
    tasks = []
    for sector, stocks in SECTOR_LEADERS.items():
        if sector_filter and sector != sector_filter:
            continue
        for name, symbol in stocks:
            if symbol in seen:
                continue
            seen.add(symbol)
            tasks.append({"sector": sector, "name": name, "symbol": symbol})
    return tasks


# ══════════════════════════════════════════════════════════════════
# 单股训练
# ══════════════════════════════════════════════════════════════════

_FLOW_CACHE: dict = {}   # 主进程预取的资金流向/商品数据，多线程共享只读

def train_one(task: dict) -> dict:
    symbol = task["symbol"]
    name   = task["name"]
    sector = task["sector"]
    result = {
        "symbol": symbol, "name": name, "sector": sector,
        "success": False, "message": "", "samples": None,
        "acc_1m": None, "acc_3m": None, "acc_1d": None,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    try:
        from modules.data_fetcher import get_stock_data_full
        from modules.indicators   import calculate_all_indicators
        from modules.ml_model     import QuantMLModel

        df = get_stock_data_full(symbol)   # 使用全量历史（最多5年）
        if df is None or df.empty or len(df) < 100:
            result["message"] = f"数据不足 ({len(df) if df is not None else 0} 条)"
            return result

        df = calculate_all_indicators(df)

        # 构建完整宏观因子（政策衰减 + 板块资金流向 + 海外市场 + 大宗商品）
        macro_data = {}
        try:
            from modules.macro_features import build_macro_features
            from modules.sector_flow import EM_SECTOR_MAP

            # 板块资金流向（使用预取缓存，避免多线程下 mini_racer 崩溃）
            sf_data = {}
            em_keywords = EM_SECTOR_MAP.get(sector, [])
            flow_df = _FLOW_CACHE.get("flow_df")
            if em_keywords and flow_df is not None and not flow_df.empty:
                matched = flow_df[flow_df["行业"].apply(
                    lambda x: any(kw in str(x) for kw in em_keywords)
                )]
                if not matched.empty:
                    row = matched.iloc[0]
                    n = len(flow_df)
                    idx = flow_df.index[flow_df["行业"] == row["行业"]][0]
                    sf_data = {
                        "net_flow":     float(row.get("净流入亿", 0) or 0),
                        "net_flow_pct": float(row.get("净流入率%", 0) or 0),
                        "avg_chg":      float(row.get("涨跌幅%", 0) or 0),
                        "rank_pct":     round(1.0 - idx / max(n - 1, 1), 4),
                    }

            intl_df = _FLOW_CACHE.get("intl_df")
            dom_df  = _FLOW_CACHE.get("dom_df")

            macro_data = build_macro_features(
                symbol=symbol, sector=sector,
                global_data=None,
                sector_flow_data=sf_data,
                intl_df=intl_df,
                dom_df=dom_df,
            )
        except Exception as _fe:
            logger.debug(f"[{symbol}] 构建宏观因子失败: {_fe}")

        model = QuantMLModel(symbol)
        train_result = model.train(df, macro_data=macro_data)

        if train_result.get("success"):
            result["success"]    = True
            result["samples"]    = train_result.get("samples")
            result["train_rows"] = train_result.get("train_rows")
            result["test_rows"]  = train_result.get("test_rows")
            result["acc_1m"]     = train_result.get("acc_1m")
            result["acc_3m"]     = train_result.get("acc_3m")
            result["acc_1d"]     = train_result.get("acc_1d")
            result["oos"]        = train_result.get("oos", False)
        else:
            result["message"] = train_result.get("message", "训练失败")

    except Exception as e:
        result["message"] = str(e)
        logger.error(f"[{symbol}] 训练异常: {e}", exc_info=False)

    return result


# ══════════════════════════════════════════════════════════════════
# 主流程
# ══════════════════════════════════════════════════════════════════

REPORT_FILE = os.path.join(BASE_DIR, "training_report.json")


def load_report() -> dict:
    if os.path.exists(REPORT_FILE):
        try:
            with open(REPORT_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_report(report: dict):
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def _bar(done: int, total: int, width: int = 30) -> str:
    filled = int(width * done / total) if total else 0
    return f"[{'█' * filled}{'░' * (width - filled)}] {done}/{total}"


def run(sector_filter: str = None, workers: int = 3, retry_failed: bool = False):
    tasks = build_task_list(sector_filter)
    report = load_report()

    if retry_failed:
        # 只保留上次失败或未训练的
        tasks = [t for t in tasks
                 if not report.get(t["symbol"], {}).get("success")]
        print(f"重试模式：共 {len(tasks)} 只失败/未训练股票")
    else:
        print(f"共 {len(tasks)} 只龙头股（{len(SECTOR_LEADERS)} 个板块）")

    if not tasks:
        print("没有需要训练的股票。")
        return

    # ── 主线程预取外部数据（避免多线程触发 mini_racer 崩溃）────────
    print("预取外部数据（资金流向/期货/商品）...", end=" ", flush=True)
    try:
        from modules.sector_flow import fetch_industry_fund_flow
        from modules.commodities import fetch_intl_commodities, fetch_domestic_realtime
        _FLOW_CACHE["flow_df"] = fetch_industry_fund_flow("即时")
        _FLOW_CACHE["intl_df"] = fetch_intl_commodities()
        _FLOW_CACHE["dom_df"]  = fetch_domestic_realtime()
        print("完成")
    except Exception as e:
        print(f"失败（跳过宏观因子）: {e}")

    total      = len(tasks)
    done       = 0
    success_n  = 0
    fail_n     = 0
    t0         = time.time()

    print(f"并发线程数: {workers}  开始时间: {datetime.now().strftime('%H:%M:%S')}\n")
    print(f"{'板块':<10} {'名称':<10} {'代码':<14} {'状态':<6} {'样本':>6} {'训练/测试':>10} {'OOS精度(3日)':>12} {'OOS精度(5日)':>12}  备注")
    print("─" * 100)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(train_one, t): t for t in tasks}
        for fut in as_completed(futures):
            res  = fut.result()
            done += 1

            report[res["symbol"]] = res

            if res["success"]:
                success_n  += 1
                status      = "✓ 成功"
                split_str   = f"{res.get('train_rows','?')}/{res.get('test_rows','?')}"
                oos_tag     = "(OOS)" if res.get("oos") else "(IS!)"
                acc1        = f"{res['acc_1m']}%{oos_tag}" if res["acc_1m"] is not None else "—"
                acc3        = f"{res['acc_3m']}%{oos_tag}" if res["acc_3m"] is not None else "—"
                auc1d       = f"AUC:{res['acc_1d']:.3f}" if res.get("acc_1d") is not None else ""
                note        = f"总{res['samples']}条 {auc1d}"
            else:
                fail_n  += 1
                status   = "✗ 失败"
                split_str = "—"
                note      = res["message"][:30]
                acc1 = acc3 = "—"

            elapsed = time.time() - t0
            eta     = elapsed / done * (total - done) if done else 0

            print(
                f"{res['sector']:<10} {res['name']:<10} {res['symbol']:<14} "
                f"{status:<6} {(res['samples'] or 0):>6} {split_str:>10} {acc1:>12} {acc3:>12}  {note}"
            )
            print(f"  进度: {_bar(done, total)}  "
                  f"耗时: {elapsed:.0f}s  ETA: {eta:.0f}s", end="\r")

            # 每10只保存一次报告
            if done % 10 == 0:
                save_report(report)

    save_report(report)

    elapsed_total = time.time() - t0
    print(f"\n\n{'═'*85}")
    print(f"训练完成！  成功: {success_n}  失败: {fail_n}  总耗时: {elapsed_total:.0f}s")
    print(f"报告已保存至: {REPORT_FILE}")

    # 按板块汇总
    sector_stats: dict[str, dict] = {}
    for sym, r in report.items():
        s = r.get("sector", "未知")
        if s not in sector_stats:
            sector_stats[s] = {"total": 0, "success": 0}
        sector_stats[s]["total"]   += 1
        sector_stats[s]["success"] += 1 if r.get("success") else 0

    print(f"\n{'板块':<12} {'总数':>4} {'成功':>4} {'成功率':>8}")
    print("─" * 34)
    for sec, st in sorted(sector_stats.items()):
        rate = st["success"] / st["total"] * 100 if st["total"] else 0
        print(f"{sec:<12} {st['total']:>4} {st['success']:>4} {rate:>7.0f}%")


# ══════════════════════════════════════════════════════════════════
# CLI 入口
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A股龙头股 ML 模型批量训练")
    parser.add_argument("--sector",       type=str,  default=None, help="只训练指定板块，如 '新能源电池'")
    parser.add_argument("--workers",      type=int,  default=3,    help="并发线程数（默认3，避免频繁触发限速）")
    parser.add_argument("--retry-failed", action="store_true",     help="只重试上次失败的股票")
    args = parser.parse_args()

    run(
        sector_filter=args.sector,
        workers=args.workers,
        retry_failed=args.retry_failed,
    )
