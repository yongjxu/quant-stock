# -*- coding: utf-8 -*-
"""
策略：国债逆回购 + 闲置资金联动
触发条件（任意一个）：
  1. 月末/季末资金紧张，预期利率 > min_rate
  2. 节假日前夕：多天计息效应
  3. 尾盘有闲置资金（>= 10000元）
操作：
  尾盘 14:50~14:58 之间，买入上交所 GC001 (204001.SS) 或深交所 R-001 (131810.SZ)
  最小交易单位：1手=1000元，最少10手=1万元

分配逻辑：
  - 大额 (≥10万元) 优先上交所（流动性好，利率略高）
  - 小额 < 10万元 → 上交所
  - 零散资金另行买入场内货基
"""
from datetime import datetime, timedelta
from typing import Optional

from core.event_bus import Event
from core.scheduler import add_cron_job, is_repo_time
from strategies.base_strategy import BaseStrategy, Signal


class RepoStrategy(BaseStrategy):

    @property
    def name(self) -> str:
        return "repo"

    def init(self):
        # 注册尾盘触发任务（14:50 ~ 14:58 自动检查）
        add_cron_job(self._repo_check, "50 14 * * 1-5", job_id="repo_check_1")
        add_cron_job(self._repo_check, "54 14 * * 1-5", job_id="repo_check_2")
        self.log.info("repo_strategy_init")

    def on_tick(self, event: Event):
        # 逆回购不需要实时 TICK 驱动，由定时器触发
        pass

    # ── 定时触发 ──────────────────────────────────────────────
    def _repo_check(self):
        if not is_repo_time():
            return

        balance  = self.broker.get_balance()
        cash     = balance.available
        min_cash = self.cfg.get("min_idle", 5000)   # 保留最小现金

        # 从系统配置中读取最大仓位限制
        max_cny  = self.cfg.get("max_position_cny", 200000)
        avail    = min(cash - min_cash, max_cny)

        if avail < 10000:
            self.log.debug("repo_skip_low_cash", avail=avail)
            return

        factor   = self._calendar_factor()
        rate_est = self._estimate_rate(factor)

        if rate_est < self.cfg.get("min_rate", 1.5):
            if not factor["is_pre_holiday"] and not factor["is_month_end_zone"]:
                self.log.debug("repo_skip_low_rate", rate=rate_est)
                return

        # 按金额路由
        sym_sh = self.cfg.get("symbols", {}).get("sh", "204001.SS")
        sym_sz = self.cfg.get("symbols", {}).get("sz", "131810.SZ")
        symbol = sym_sh if avail >= 10000 else sym_sz

        # 逆回购单位：1手=1000元，取整
        lots = int(avail / 1000)
        if lots < 1:
            return

        actual_days = factor["actual_days"]
        reason_parts = []
        if factor["is_year_end"]:       reason_parts.append("年末资金紧张")
        if factor["is_quarter_end"]:    reason_parts.append("季末考核")
        if factor["is_month_end_zone"]: reason_parts.append(f"月末({factor['days_to_month_end']}天)")
        if factor["is_pre_holiday"]:    reason_parts.append(f"节前×{actual_days}天利息")

        self._emit_signal(Signal(
            strategy    = self.name,
            symbol_buy  = symbol,
            symbol_sell = None,
            action      = "REPO",
            price_buy   = rate_est,      # 委托价格 = 年化利率（%）
            qty         = lots,          # 手数
            amount_cny  = lots * 1000,
            reason      = "、".join(reason_parts) + f"，估算利率{rate_est:.1f}%年化，实计{actual_days}天",
            extra       = {
                "rate_est":    rate_est,
                "actual_days": actual_days,
                "calendar":    factor,
            }
        ))

    # ── 日历因子计算 ──────────────────────────────────────────
    def _calendar_factor(self) -> dict:
        today = datetime.now().date()
        from datetime import date
        month_end  = (today.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        days_to_me = (month_end - today).days
        quarter_end = today.month in (3, 6, 9, 12) and days_to_me <= 3

        cal_days = 1
        check = today + timedelta(days=1)
        for _ in range(7):
            if check.weekday() < 5:
                break
            cal_days += 1
            check += timedelta(days=1)

        return {
            "days_to_month_end": days_to_me,
            "is_month_end_zone": days_to_me <= 2,
            "is_quarter_end":    quarter_end,
            "is_year_end":       today.month == 12 and days_to_me <= 3,
            "holiday_bonus_days": cal_days - 1,
            "is_pre_holiday":    cal_days > 1,
            "actual_days":       cal_days,
        }

    def _estimate_rate(self, factor: dict) -> float:
        if factor["is_year_end"]:
            base = 15.0
        elif factor["is_quarter_end"]:
            base = 8.0
        elif factor["is_month_end_zone"]:
            base = 4.0
        else:
            base = 2.0

        bonus = factor["holiday_bonus_days"]
        if bonus > 0:
            base *= (1 + bonus * 0.3)   # 节前适度提升预期

        return round(base, 1)
