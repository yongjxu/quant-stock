# -*- coding: utf-8 -*-
"""
订单生命周期管理
- 维护本地订单状态（PENDING→SUBMITTED→FILLED/CANCELLED/REJECTED）
- 定期轮询未成交订单，超时自动撤单
- 记录滑点、手续费
- 发布订单/成交事件到事件总线
"""
import uuid
from datetime import datetime
from typing import Optional

from core.event_bus import Event, EventType, get_bus
from core.logger import get_logger
from core.scheduler import add_interval_job
from db.database import get_session
from db.models import Order, Trade
from gateway.broker_api import BrokerAPI
from strategies.base_strategy import Signal

log = get_logger("order_manager")


class OrderManager:
    def __init__(self, broker: BrokerAPI, cancel_timeout: int = 60):
        self._broker  = broker
        self._timeout = cancel_timeout   # 未成交超时自动撤单（秒）
        self._pending: dict[str, dict] = {}   # local_oid → order info
        self._bus = get_bus()

    def start(self):
        # 每30秒轮询未成交订单
        add_interval_job(self._poll_pending, seconds=30, job_id="order_poll")
        log.info("order_manager_started")

    # ── 提交订单（由 ExecutionEngine 调用）───────────────────
    def submit(self, signal: Signal, target_price: float = None) -> Optional[str]:
        """
        根据策略信号提交订单到券商。
        返回本地 order_id（None 表示失败）。
        """
        local_oid = str(uuid.uuid4())[:16]
        price     = target_price or signal.price_buy
        qty       = signal.qty

        # ── 风控：禁止溢价买入货基/ETF ──────────────────────
        if signal.action == "BUY" and signal.symbol_buy.startswith("51"):
            tick = None  # 由 risk_manager 拦截，此处不重复
            pass

        # 记录到本地 pending
        self._pending[local_oid] = {
            "signal":       signal,
            "target_price": price,
            "submitted_at": datetime.now(),
            "status":       "PENDING",
        }

        # ── 调用券商 ─────────────────────────────────────────
        try:
            if signal.action == "REPO":
                result = self._broker.place_repo(
                    signal.symbol_buy, price, qty
                )
            elif signal.action in ("BUY_APPLY", "APPLY"):
                result = self._broker.etf_apply(signal.symbol_buy, qty)
            elif signal.action == "REDEEM":
                result = self._broker.etf_redeem(signal.symbol_buy, qty)
            elif signal.action == "SELL":
                result = self._broker.place_order(
                    signal.symbol_buy, "SELL", price, qty
                )
            else:  # BUY / CB_ARB
                result = self._broker.place_order(
                    signal.symbol_buy, "BUY", price, qty
                )

            if not result.success:
                self._reject(local_oid, result.error_msg)
                return None

            broker_oid = result.broker_order_id
            self._pending[local_oid]["broker_oid"] = broker_oid
            self._pending[local_oid]["status"]     = "SUBMITTED"

            # 持久化到 DB
            self._save_order(local_oid, broker_oid, signal, price, qty)

            # 发布确认事件
            self._bus.publish(Event(
                type=EventType.ORDER_ACK,
                data={"local_oid": local_oid, "broker_oid": broker_oid, "signal": signal},
                source="order_manager",
            ))
            log.info("order_submitted", local_oid=local_oid,
                     broker_oid=broker_oid, action=signal.action,
                     symbol=signal.symbol_buy, qty=qty, price=price)
            return local_oid

        except Exception as e:
            self._reject(local_oid, str(e))
            log.error("submit_error", local_oid=local_oid, error=str(e))
            return None

    def cancel(self, local_oid: str) -> bool:
        entry = self._pending.get(local_oid)
        if not entry:
            return False
        broker_oid = entry.get("broker_oid", "")
        ok = self._broker.cancel_order(broker_oid)
        if ok:
            entry["status"] = "CANCELLED"
            self._bus.publish(Event(
                type=EventType.ORDER_CANCEL_OK,
                data={"local_oid": local_oid, "broker_oid": broker_oid},
                source="order_manager",
            ))
            log.info("order_cancelled", local_oid=local_oid)
        return ok

    # ── 定期轮询 ──────────────────────────────────────────────
    def _poll_pending(self):
        now = datetime.now()
        to_check = [
            (oid, info) for oid, info in list(self._pending.items())
            if info["status"] == "SUBMITTED"
        ]
        if not to_check:
            return

        try:
            broker_orders = {o.broker_order_id: o for o in self._broker.get_orders()}
        except Exception as e:
            log.warning("poll_orders_fail", error=str(e))
            return

        for local_oid, info in to_check:
            broker_oid = info.get("broker_oid", "")
            bo = broker_orders.get(broker_oid)
            if not bo:
                continue

            if "已成" in bo.status or bo.filled_qty >= info["signal"].qty:
                info["status"] = "FILLED"
                self._on_filled(local_oid, info, bo)
            elif "撤" in bo.status or "废" in bo.status:
                info["status"] = "CANCELLED"
            elif (now - info["submitted_at"]).seconds > self._timeout:
                # 超时撤单
                log.warning("order_timeout_cancel", local_oid=local_oid,
                            elapsed=(now-info["submitted_at"]).seconds)
                self.cancel(local_oid)

    def _on_filled(self, local_oid: str, info: dict, bo):
        signal     = info["signal"]
        fill_price = bo.price if hasattr(bo, "price") and bo.price else info["target_price"]
        slippage   = fill_price - info["target_price"]

        trade_id = f"TRD-{local_oid}"
        # 持久化成交
        with get_session() as s:
            trade = Trade(
                trade_id  = trade_id,
                order_id  = local_oid,
                strategy  = signal.strategy,
                symbol    = signal.symbol_buy,
                side      = "BUY" if signal.action in ("BUY","BUY_APPLY","CB_ARB","REPO") else "SELL",
                qty       = signal.qty,
                price     = fill_price,
                amount    = signal.qty * fill_price,
                fee       = signal.qty * fill_price * 0.0003,
            )
            trade.net_amount = trade.amount + trade.fee
            s.add(trade)

        # 更新订单表
        with get_session() as s:
            order = s.query(Order).filter_by(order_id=local_oid).first()
            if order:
                order.status       = "FILLED"
                order.filled_qty   = signal.qty
                order.avg_fill_price = fill_price
                order.slippage     = slippage

        # 发布成交事件
        self._bus.publish(Event(
            type=EventType.TRADE,
            data={
                "local_oid":  local_oid,
                "trade_id":   trade_id,
                "strategy":   signal.strategy,
                "symbol":     signal.symbol_buy,
                "side":       "BUY",
                "qty":        signal.qty,
                "fill_price": fill_price,
                "target_price": info["target_price"],
                "slippage":   slippage,
                "signal":     signal,
            },
            source="order_manager",
        ))
        log.info("order_filled", local_oid=local_oid,
                 fill_price=fill_price, slippage=slippage)

    def _reject(self, local_oid: str, reason: str):
        if local_oid in self._pending:
            self._pending[local_oid]["status"] = "REJECTED"
        self._bus.publish(Event(
            type=EventType.ORDER_REJECT,
            data={"local_oid": local_oid, "reason": reason},
            source="order_manager",
        ))

    def _save_order(self, local_oid: str, broker_oid: str,
                    signal: Signal, price: float, qty: float):
        with get_session() as s:
            order = Order(
                order_id        = local_oid,
                broker_order_id = broker_oid,
                strategy        = signal.strategy,
                symbol          = signal.symbol_buy,
                side            = "BUY" if signal.action in ("BUY","BUY_APPLY","CB_ARB","REPO") else "SELL",
                order_type      = signal.action,
                price           = price,
                qty             = qty,
                status          = "SUBMITTED",
            )
            s.add(order)
