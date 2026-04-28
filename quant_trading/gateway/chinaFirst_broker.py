# -*- coding: utf-8 -*-
"""
首创证券交易网关
接口：同花顺客户端（easytrader ths 模式）
平台：Windows（同花顺需在本机运行），Linux/Mac 以 mock 模式替代

登录步骤：
  1. 先手工启动同花顺客户端 & 登录
  2. 调用 login() 连接到已登录的客户端进程
  3. 后续所有下单通过 easytrader 模拟键鼠操作完成

重试逻辑：每次调用失败自动重试 retry 次，间隔 1s
"""
import platform
import time
from datetime import datetime
from typing import Optional

from gateway.broker_api import (
    Balance, BrokerAPI, OrderResult, OrderStatus,
    PositionItem, TradeRecord
)
from core.logger import get_logger

log = get_logger("chinaFirst_broker")


class ChinaFirstBroker(BrokerAPI):
    """
    首创证券适配器（同花顺接口）
    Windows 下依赖 easytrader，其他平台自动降级为 Mock。
    """

    def __init__(self, cfg: dict):
        self._cfg     = cfg
        self._account = cfg.get("account", "")
        self._password = cfg.get("password", "")
        self._exe_path = cfg.get("exe_path", "")
        self._timeout  = cfg.get("timeout", 15)
        self._retry    = cfg.get("retry", 3)
        self._client   = None
        self._is_windows = platform.system() == "Windows"

    # ── 内部重试装饰器 ─────────────────────────────────────────
    def _with_retry(self, fn, *args, **kwargs):
        last_err = None
        for i in range(self._retry):
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                last_err = e
                log.warning("broker_retry", attempt=i+1, error=str(e))
                time.sleep(1)
        raise last_err

    # ── 登录 ──────────────────────────────────────────────────
    def login(self) -> bool:
        if not self._is_windows:
            log.warning("non_windows", msg="首创证券同花顺接口仅支持Windows，已降级为Mock模式")
            return False

        try:
            import easytrader
            client = easytrader.use("ths")
            if self._exe_path:
                client.prepare(exe_path=self._exe_path,
                               user=self._account,
                               password=self._password,
                               comm_password="",
                               timeout=self._timeout)
            else:
                client.connect(self._account)
            self._client = client
            log.info("login_ok", account=self._account[:4] + "****")
            return True
        except ImportError:
            log.error("easytrader_not_installed", msg="pip install easytrader")
            return False
        except Exception as e:
            log.error("login_failed", error=str(e))
            return False

    def logout(self):
        self._client = None
        log.info("logout")

    # ── 账户信息 ──────────────────────────────────────────────
    def get_balance(self) -> Balance:
        self._ensure_connected()
        raw = self._with_retry(self._client.balance)
        return Balance(
            cash         = float(raw.get("可用资金", 0)),
            market_value = float(raw.get("持仓市值", 0)),
            total_asset  = float(raw.get("总资产", 0)),
            available    = float(raw.get("可用资金", 0)),
            frozen       = float(raw.get("冻结资金", 0)),
        )

    def get_positions(self) -> list[PositionItem]:
        self._ensure_connected()
        rows = self._with_retry(self._client.position)
        result = []
        for r in (rows if isinstance(rows, list) else [rows]):
            result.append(PositionItem(
                symbol        = str(r.get("证券代码", "")),
                name          = str(r.get("证券名称", "")),
                qty           = float(r.get("持仓数量", 0)),
                available_qty = float(r.get("可卖数量", 0)),
                cost_price    = float(r.get("成本价格", 0)),
                market_price  = float(r.get("市场价格", 0)),
                market_value  = float(r.get("持仓市值", 0)),
                unrealized_pnl = float(r.get("盈亏", 0)),
            ))
        return result

    # ── 下单 ──────────────────────────────────────────────────
    def place_order(self, symbol: str, side: str,
                    price: float, qty: float,
                    order_type: str = "LIMIT") -> OrderResult:
        self._ensure_connected()
        try:
            if side.upper() == "BUY":
                raw = self._with_retry(self._client.buy,
                    security=symbol, price=price, amount=qty)
            else:
                raw = self._with_retry(self._client.sell,
                    security=symbol, price=price, amount=qty)

            oid = str(raw.get("委托编号", raw.get("entrust_no", "")))
            log.info("order_placed", symbol=symbol, side=side,
                     price=price, qty=qty, broker_oid=oid)
            return OrderResult(success=True, broker_order_id=oid)
        except Exception as e:
            log.error("order_failed", symbol=symbol, side=side, error=str(e))
            return OrderResult(success=False, error_msg=str(e))

    def cancel_order(self, broker_order_id: str) -> bool:
        self._ensure_connected()
        try:
            self._with_retry(self._client.cancel_entrust,
                             entrust_no=broker_order_id)
            log.info("cancel_ok", broker_oid=broker_order_id)
            return True
        except Exception as e:
            log.error("cancel_failed", broker_oid=broker_order_id, error=str(e))
            return False

    def get_orders(self, date: Optional[str] = None) -> list[OrderStatus]:
        self._ensure_connected()
        rows = self._with_retry(self._client.today_entrusts)
        result = []
        for r in (rows if isinstance(rows, list) else [rows]):
            result.append(OrderStatus(
                broker_order_id = str(r.get("委托编号", "")),
                symbol          = str(r.get("证券代码", "")),
                side            = "BUY" if "买" in str(r.get("操作", "")) else "SELL",
                price           = float(r.get("委托价格", 0)),
                qty             = float(r.get("委托数量", 0)),
                filled_qty      = float(r.get("成交数量", 0)),
                status          = str(r.get("委托状态", "")),
            ))
        return result

    def get_trades(self, date: Optional[str] = None) -> list[TradeRecord]:
        self._ensure_connected()
        rows = self._with_retry(self._client.today_trades)
        result = []
        for r in (rows if isinstance(rows, list) else [rows]):
            qty   = float(r.get("成交数量", 0))
            price = float(r.get("成交价格", 0))
            result.append(TradeRecord(
                broker_order_id = str(r.get("委托编号", "")),
                trade_id        = str(r.get("成交编号", "")),
                symbol          = str(r.get("证券代码", "")),
                side            = "BUY" if "买" in str(r.get("操作", "")) else "SELL",
                qty             = qty,
                price           = price,
                amount          = qty * price,
                fee             = float(r.get("手续费", 0)),
                traded_at       = datetime.now(),
            ))
        return result

    # ── ETF 申赎 ──────────────────────────────────────────────
    def etf_apply(self, etf_code: str, qty: float) -> OrderResult:
        """ETF 申购（同花顺：买入 + 申购操作）"""
        # easytrader 通过 buy 接口以申购价申购
        return self.place_order(etf_code, "BUY", 0, qty, "APPLY")

    def etf_redeem(self, etf_code: str, qty: float) -> OrderResult:
        """ETF 赎回"""
        return self.place_order(etf_code, "SELL", 0, qty, "REDEEM")

    # ── 逆回购 ────────────────────────────────────────────────
    def place_repo(self, symbol: str, rate: float, qty: float) -> OrderResult:
        """
        国债逆回购：
        symbol: 204001 / 131810
        rate:   委托价（即年化利率 %，如 3.5）
        qty:    手数（1手=1000元，最小100手）
        """
        self._ensure_connected()
        try:
            # 逆回购通过卖出接口，价格填利率，数量填手数
            raw = self._with_retry(self._client.sell,
                security=symbol, price=rate, amount=qty * 10)
            oid = str(raw.get("委托编号", ""))
            log.info("repo_placed", symbol=symbol, rate=rate, qty=qty, oid=oid)
            return OrderResult(success=True, broker_order_id=oid)
        except Exception as e:
            log.error("repo_failed", symbol=symbol, error=str(e))
            return OrderResult(success=False, error_msg=str(e))

    # ── 内部工具 ──────────────────────────────────────────────
    def _ensure_connected(self):
        if self._client is None:
            raise RuntimeError("券商未连接，请先调用 login()")
