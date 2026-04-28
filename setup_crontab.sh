#!/bin/bash
# 一键配置 A 股对冲系统 crontab
# 使用方式：bash setup_crontab.sh

PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$(which python3)"
LOG="$PROJ_DIR/data/hedge_system/logs/cron.log"

echo "项目路径: $PROJ_DIR"
echo "Python:   $PYTHON"

# 读取现有 crontab（过滤掉旧的 quant-stock 条目）
EXISTING=$(crontab -l 2>/dev/null | grep -v "quant-stock")

ARB_LOG="$PROJ_DIR/auto_arb.log"
# 是否启用真实下单（默认dry_run，改为--live启用）
ARB_MODE="--live"   # 改为空字符串 "" 则仅记录不下单

NEW_JOBS="
# === quant-stock 对冲套利系统 ===

# ── 对冲策略 ──────────────────────────────────────────────────────
# 盘前决策：周一~五 09:00
0 9 * * 1-5  cd $PROJ_DIR && $PYTHON run_daily_hedge.py --mode decision >> $LOG 2>&1

# 盘中监控：周一~五 09:31~14:45 每15分钟
*/15 9 * * 1-5   cd $PROJ_DIR && $PYTHON run_monitor.py >> $LOG 2>&1
*/15 10 * * 1-5  cd $PROJ_DIR && $PYTHON run_monitor.py >> $LOG 2>&1
*/15 11 * * 1-5  cd $PROJ_DIR && $PYTHON run_monitor.py >> $LOG 2>&1
*/15 13 * * 1-5  cd $PROJ_DIR && $PYTHON run_monitor.py >> $LOG 2>&1
*/15 14 * * 1-5  cd $PROJ_DIR && $PYTHON run_monitor.py >> $LOG 2>&1
0 15 * * 1-5     cd $PROJ_DIR && $PYTHON run_monitor.py >> $LOG 2>&1

# 收盘复盘：周一~五 15:35
35 15 * * 1-5  cd $PROJ_DIR && $PYTHON run_daily_hedge.py --mode review >> $LOG 2>&1

# ── 套利自动执行 ──────────────────────────────────────────────────
# 逆回购：14:48 下单（14:50~15:00窗口前留2分钟余量）
48 14 * * 1-5  cd $PROJ_DIR && $PYTHON run_auto_arb.py $ARB_MODE --strategies repo >> $ARB_LOG 2>&1

# 节前货基：14:55 下单（只在节假日前触发，程序内部会判断）
55 14 * * 1-5  cd $PROJ_DIR && $PYTHON run_auto_arb.py $ARB_MODE --strategies mmf >> $ARB_LOG 2>&1

# 同指数ETF价差：早盘9:35扫描（开盘稳定后）
35 9 * * 1-5   cd $PROJ_DIR && $PYTHON run_auto_arb.py $ARB_MODE --strategies etf_spread >> $ARB_LOG 2>&1

# 跨境ETF折溢价提醒：9:40（仅通知，不自动申购）
40 9 * * 1-5   cd $PROJ_DIR && $PYTHON run_auto_arb.py --strategies etf_premium >> $ARB_LOG 2>&1

# === end quant-stock ==="

# 写入
echo "$EXISTING$NEW_JOBS" | crontab -

echo ""
echo "✅ crontab 已配置："
crontab -l | grep -A20 "quant-stock"
