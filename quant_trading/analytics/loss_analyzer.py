# -*- coding: utf-8 -*-
"""
损失分析系统（核心模块）
统计以下6类损失并生成每日报告 loss_report_YYYYMMDD.json

1. 滑点损失      slippage：实际成交价 vs 目标价 × 数量
2. 未成交机会损失 missed_opportunity：发出信号但未成交，计算潜在收益
3. 数据延迟损失  data_delay：行情延迟导致错过最优价格
4. 手续费/规费   fee：实际支付的交易成本
5. 资金闲置损失  idle_capital：闲置现金的机会成本
6. 策略失效损失  strategy_fail：信号触发但价格已反转
"""
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from core.event_bus import Event, EventType, get_bus
from core.logger import get_logger
from db.database import get_session
from db.models import LossRecord, Order, Trade

log = get_logger("loss_analyzer")


class LossAnalyzer:
    def __init__(self, cfg: dict, broker):
        self._cfg    = cfg
        self._broker = broker
        self._signals_today: list[dict] = []   # 当日所有信号
        self._report_dir = Path(cfg.get("analytics", {}).get("report_dir", "data/reports"))
        self._report_dir.mkdir(parents=True, exist_ok=True)

        get_bus().on(EventType.SIGNAL,     self._on_signal,    priority=100)
        get_bus().on(EventType.RISK_BLOCK, self._on_risk_block, priority=100)
        get_bus().on(EventType.TRADE,      self._on_trade,     priority=100)

    # ── 事件收集 ──────────────────────────────────────────────
    def _on_signal(self, event: Event):
        sig = event.data
        if hasattr(sig, "__dict__"):
            self._signals_today.append({
                "signal_id":   id(sig),
                "strategy":    sig.strategy,
                "symbol":      sig.symbol_buy,
                "action":      sig.action,
                "price":       sig.price_buy,
                "qty":         sig.qty,
                "amount":      sig.amount_cny,
                "ts":          datetime.now().isoformat(),
                "status":      "PENDING",
            })

    def _on_risk_block(self, event: Event):
        """风控拦截 → 不记录为损失（正常保护）"""

    def _on_trade(self, event: Event):
        data = event.data
        if not isinstance(data, dict):
            return

        slippage = data.get("slippage", 0.0)
        qty      = data.get("qty", 0.0)
        strategy = data.get("strategy", "")
        symbol   = data.get("symbol", "")
        date_str = datetime.now().strftime("%Y-%m-%d")

        # ── 1. 滑点损失 ────────────────────────────────────────
        if abs(slippage) > 0.0001 and qty > 0:
            slip_loss = abs(slippage) * qty
            self._record_loss(date_str, "slippage", strategy, symbol,
                              slip_loss,
                              {"slippage": slippage, "qty": qty,
                               "target": data.get("target_price"),
                               "fill":   data.get("fill_price")})

        # 标记信号为已成交
        for s in self._signals_today:
            if s["symbol"] == symbol and s["status"] == "SUBMITTED":
                s["status"] = "FILLED"
                break

    # ── 主动分析（每日收盘后调用）────────────────────────────
    def run_daily_analysis(self) -> dict:
        date_str = datetime.now().strftime("%Y-%m-%d")
        report   = {
            "date":    date_str,
            "run_at":  datetime.now().isoformat(),
            "losses":  {}
        }

        # ── 2. 未成交机会损失 ──────────────────────────────────
        missed = self._calc_missed_opportunity(date_str)
        report["losses"]["missed_opportunity"] = missed

        # ── 3. 数据延迟损失（估算）────────────────────────────
        data_delay = self._calc_data_delay_loss(date_str)
        report["losses"]["data_delay"] = data_delay

        # ── 4. 手续费统计 ──────────────────────────────────────
        fee_loss = self._calc_fee_loss(date_str)
        report["losses"]["fee"] = fee_loss

        # ── 5. 资金闲置损失 ────────────────────────────────────
        idle_loss = self._calc_idle_capital_loss(date_str)
        report["losses"]["idle_capital"] = idle_loss

        # ── 6. 策略失效损失 ────────────────────────────────────
        strategy_fail = self._calc_strategy_fail_loss(date_str)
        report["losses"]["strategy_fail"] = strategy_fail

        # ── 从数据库读取已记录的滑点损失 ────────────────────────
        slippage_total = self._get_slippage_total(date_str)
        report["losses"]["slippage"] = slippage_total

        # 汇总
        total = sum(v.get("amount_cny", 0) for v in report["losses"].values())
        report["total_loss_cny"] = round(total, 2)
        report["summary"] = self._make_summary(report["losses"])

        # 写文件
        fname = self._report_dir / f"loss_report_{date_str.replace('-','')}.json"
        fname.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        log.info("loss_report_saved", path=str(fname), total_loss=total)

        return report

    # ── 各类损失计算 ──────────────────────────────────────────
    def _calc_missed_opportunity(self, date_str: str) -> dict:
        """未成交的信号中，计算如果成交了能赚多少"""
        with get_session() as s:
            # 当日状态为 REJECTED 或超时撤单的订单
            orders = s.query(Order).filter(
                Order.created_at >= f"{date_str} 00:00:00",
                Order.status.in_(["CANCELLED", "REJECTED"]),
            ).all()

        total_missed = 0.0
        details = []
        for o in orders:
            # 简化：假设每笔损失的机会收益为订单金额 × 0.3%（套利策略平均）
            opp = (o.qty or 0) * (o.price or 0) * 0.003
            total_missed += opp
            details.append({
                "order_id": o.order_id, "symbol": o.symbol,
                "strategy": o.strategy, "status": o.status,
                "potential_pnl": round(opp, 2),
            })
            self._record_loss(date_str, "missed_opportunity", o.strategy, o.symbol,
                              opp, {"order_id": o.order_id, "reason": o.status})

        return {"amount_cny": round(total_missed, 2), "details": details}

    def _calc_data_delay_loss(self, date_str: str) -> dict:
        """估算：若价格延迟 3s，错过的价差（保守估算）"""
        with get_session() as s:
            trades = s.query(Trade).filter(
                Trade.traded_at >= f"{date_str} 00:00:00",
            ).all()

        total = 0.0
        for t in trades:
            # 假设数据延迟导致价格偏差约 0.01%
            delay_loss = (t.qty or 0) * (t.price or 0) * 0.0001
            total += delay_loss

        return {"amount_cny": round(total, 2), "note": "按成交量×0.01%保守估算"}

    def _calc_fee_loss(self, date_str: str) -> dict:
        with get_session() as s:
            trades = s.query(Trade).filter(
                Trade.traded_at >= f"{date_str} 00:00:00",
            ).all()
        total_fee    = sum(t.fee or 0 for t in trades)
        total_amount = sum((t.qty or 0) * (t.price or 0) for t in trades)
        return {
            "amount_cny": round(total_fee, 2),
            "turnover":   round(total_amount, 2),
            "fee_rate_bps": round(total_fee / total_amount * 10000, 2) if total_amount else 0,
        }

    def _calc_idle_capital_loss(self, date_str: str) -> dict:
        """闲置资金机会成本 = 闲置现金 × 年化率 / 365"""
        annual_rate = self._cfg.get("analytics", {}).get("idle_cost_annual_rate", 1.5)
        balance = self._broker.get_balance()
        idle    = balance.cash
        daily   = idle * annual_rate / 100 / 365
        self._record_loss(date_str, "idle_capital", "system", "cash",
                          daily, {"cash": idle, "annual_rate": annual_rate})
        return {"amount_cny": round(daily, 4), "idle_cash": round(idle, 2),
                "annual_rate_pct": annual_rate}

    def _calc_strategy_fail_loss(self, date_str: str) -> dict:
        """信号触发后价格反转 → 评估损失"""
        total = 0.0
        details = []
        for sig in self._signals_today:
            if sig["status"] == "FILLED":
                continue
            # 未成交的信号中，如果信号期间价格已经动了，计算损失
            # 此处简化：每个未成交信号按 amount × 0.2% 计算失效损失
            fail_loss = sig.get("amount", 0) * 0.002
            total += fail_loss
            details.append({
                "strategy":  sig["strategy"],
                "symbol":    sig["symbol"],
                "fail_loss": round(fail_loss, 2),
            })
        return {"amount_cny": round(total, 2), "failed_signals": len(details)}

    def _get_slippage_total(self, date_str: str) -> dict:
        with get_session() as s:
            rows = s.query(LossRecord).filter(
                LossRecord.date == date_str,
                LossRecord.loss_type == "slippage",
            ).all()
        total = sum(r.amount_cny for r in rows)
        return {"amount_cny": round(total, 2), "count": len(rows)}

    def _record_loss(self, date_str: str, loss_type: str, strategy: str,
                     symbol: str, amount: float, detail: dict = None):
        if amount <= 0:
            return
        with get_session() as s:
            s.add(LossRecord(
                date       = date_str,
                loss_type  = loss_type,
                strategy   = strategy,
                symbol     = symbol,
                amount_cny = round(amount, 4),
                detail     = json.dumps(detail or {}, ensure_ascii=False),
            ))
        get_bus().publish(Event(EventType.LOSS_RECORD,
                                data={"type": loss_type, "amount": amount,
                                      "strategy": strategy, "symbol": symbol},
                                source="loss_analyzer"))

    @staticmethod
    def _make_summary(losses: dict) -> str:
        lines = []
        for k, v in losses.items():
            amt = v.get("amount_cny", 0)
            if amt > 0:
                lines.append(f"{k}: ¥{amt:.2f}")
        return " | ".join(lines) if lines else "无损失记录"
