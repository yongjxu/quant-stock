# -*- coding: utf-8 -*-
"""
券商连接抽象层
支持三种模式：
  dry_run     - 仅记录日志，不真实下单（默认/测试）
  easytrader  - 通过 easytrader 控制本地券商客户端（同花顺/华泰/国君等）
  qmt         - 通过 MiniQMT XtQuant API（迅投，机构级）

使用前先在 broker_config.json 配置券商参数。
"""
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "broker_config.json")


@dataclass
class OrderResult:
    success:    bool
    order_id:   str = ""
    code:       str = ""
    action:     str = ""      # "buy" | "sell"
    price:      float = 0.0
    amount:     int = 0       # 手数/股数
    filled_qty: int = 0
    filled_avg: float = 0.0
    msg:        str = ""
    ts:         str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    def __str__(self):
        status = "✅" if self.success else "❌"
        return (f"{status} [{self.ts}] {self.action.upper()} {self.code} "
                f"价格{self.price} 数量{self.amount}手 → {self.msg}")


class BaseBroker:
    name = "base"

    def buy(self, code: str, price: float, amount: int, remark: str = "") -> OrderResult:
        raise NotImplementedError

    def sell(self, code: str, price: float, amount: int, remark: str = "") -> OrderResult:
        raise NotImplementedError

    def get_balance(self) -> dict:
        raise NotImplementedError

    def get_position(self, code: str) -> dict:
        raise NotImplementedError


class DryRunBroker(BaseBroker):
    """不真实下单，只记录 log 和内存订单簿"""
    name = "dry_run"

    def __init__(self):
        self._orders: list[OrderResult] = []
        self._cash   = 100_000.0   # 模拟10万本金
        self._positions: dict[str, int] = {}

    def buy(self, code, price, amount, remark="") -> OrderResult:
        cost = price * amount * 10  # 逆回购每手1000元；ETF每手100股按价格算
        r = OrderResult(success=True, code=code, action="buy", price=price,
                        amount=amount, filled_qty=amount, filled_avg=price,
                        msg=f"[DRY RUN] 买入成功 | {remark}")
        self._orders.append(r)
        self._positions[code] = self._positions.get(code, 0) + amount
        logger.info(str(r))
        return r

    def sell(self, code, price, amount, remark="") -> OrderResult:
        r = OrderResult(success=True, code=code, action="sell", price=price,
                        amount=amount, filled_qty=amount, filled_avg=price,
                        msg=f"[DRY RUN] 卖出成功 | {remark}")
        self._orders.append(r)
        self._positions[code] = max(0, self._positions.get(code, 0) - amount)
        logger.info(str(r))
        return r

    def get_balance(self):
        return {"cash": self._cash, "mode": "dry_run"}

    def get_position(self, code):
        return {"code": code, "qty": self._positions.get(code, 0)}

    @property
    def orders(self):
        return self._orders


class EasyTraderBroker(BaseBroker):
    """
    通过 easytrader 控制本地券商客户端自动下单。

    支持的券商客户端（需本地安装并保持运行）：
      - 同花顺独立委托    pip install easytrader
      - 华泰证券金融终端
      - 国泰君安
      详见 https://github.com/shidenggui/easytrader

    broker_config.json 示例：
    {
      "broker_type": "easytrader",
      "client":      "tonghuashun",   // 或 "huatai" / "guojun"
      "exe_path":    "C:/同花顺/hexin.exe",
      "comm_password": "你的通讯密码"   // 部分券商需要
    }
    """
    name = "easytrader"

    def __init__(self, cfg: dict):
        try:
            import easytrader
        except ImportError:
            raise ImportError("请先安装: pip install easytrader")
        client_type = cfg.get("client", "tonghuashun")
        self._user = easytrader.use(client_type)
        exe = cfg.get("exe_path", "")
        comm_pwd = cfg.get("comm_password", "")
        if exe:
            self._user.connect(exe, comm_password=comm_pwd)
        else:
            self._user.connect(comm_password=comm_pwd)
        logger.info(f"[EasyTrader] 连接成功: {client_type}")

    def buy(self, code, price, amount, remark="") -> OrderResult:
        try:
            # easytrader buy: code不带后缀, price=价格, amount=股数/手数
            result = self._user.buy(self._strip(code), price=price, amount=amount)
            ok = bool(result) and "error" not in str(result).lower()
            return OrderResult(success=ok, code=code, action="buy",
                               price=price, amount=amount,
                               msg=str(result) if not ok else f"下单成功 | {remark}")
        except Exception as e:
            logger.error(f"[EasyTrader] buy {code} 失败: {e}")
            return OrderResult(success=False, code=code, action="buy",
                               price=price, amount=amount, msg=str(e))

    def sell(self, code, price, amount, remark="") -> OrderResult:
        try:
            result = self._user.sell(self._strip(code), price=price, amount=amount)
            ok = bool(result) and "error" not in str(result).lower()
            return OrderResult(success=ok, code=code, action="sell",
                               price=price, amount=amount,
                               msg=str(result) if not ok else f"下单成功 | {remark}")
        except Exception as e:
            logger.error(f"[EasyTrader] sell {code} 失败: {e}")
            return OrderResult(success=False, code=code, action="sell",
                               price=price, amount=amount, msg=str(e))

    def get_balance(self) -> dict:
        try:
            return self._user.balance
        except Exception as e:
            return {"error": str(e)}

    def get_position(self, code) -> dict:
        try:
            positions = self._user.position
            for p in positions:
                if self._strip(code) in str(p.get("证券代码", "")):
                    return p
            return {"code": code, "qty": 0}
        except Exception as e:
            return {"error": str(e)}

    @staticmethod
    def _strip(code: str) -> str:
        return code.split(".")[0]


class QMTBroker(BaseBroker):
    """
    通过迅投 MiniQMT（XtQuant）API 下单，需本地安装 MiniQMT 并运行。
    pip install xtquant（需从迅投官网下载）

    broker_config.json 示例：
    {
      "broker_type":  "qmt",
      "account_id":   "你的资金账号",
      "account_type": "STOCK"
    }
    """
    name = "qmt"

    def __init__(self, cfg: dict):
        try:
            from xtquant.xttrader import XtQuantTrader
            from xtquant import xtconstant
        except ImportError:
            raise ImportError("请安装 xtquant（迅投官网下载）")
        self._account_id   = cfg["account_id"]
        self._account_type = cfg.get("account_type", "STOCK")
        path = cfg.get("mini_qmt_path", "")
        self._trader = XtQuantTrader(path, session_id=1)
        self._trader.start()
        self._trader.connect()
        logger.info(f"[QMT] 连接成功: account={self._account_id}")

    def buy(self, code, price, amount, remark="") -> OrderResult:
        try:
            from xtquant import xtconstant
            order_id = self._trader.order_stock(
                self._account_id, code, xtconstant.STOCK_BUY,
                amount, xtconstant.FIX_PRICE, price, "", remark)
            return OrderResult(success=order_id > 0, code=code, action="buy",
                               price=price, amount=amount,
                               order_id=str(order_id), msg=f"order_id={order_id}")
        except Exception as e:
            return OrderResult(success=False, code=code, action="buy",
                               price=price, amount=amount, msg=str(e))

    def sell(self, code, price, amount, remark="") -> OrderResult:
        try:
            from xtquant import xtconstant
            order_id = self._trader.order_stock(
                self._account_id, code, xtconstant.STOCK_SELL,
                amount, xtconstant.FIX_PRICE, price, "", remark)
            return OrderResult(success=order_id > 0, code=code, action="sell",
                               price=price, amount=amount,
                               order_id=str(order_id), msg=f"order_id={order_id}")
        except Exception as e:
            return OrderResult(success=False, code=code, action="sell",
                               price=price, amount=amount, msg=str(e))

    def get_balance(self) -> dict:
        try:
            asset = self._trader.query_stock_asset(self._account_id)
            return {"cash": asset.cash, "total": asset.total_asset}
        except Exception as e:
            return {"error": str(e)}

    def get_position(self, code) -> dict:
        try:
            positions = self._trader.query_stock_positions(self._account_id)
            for p in positions:
                if p.stock_code == code:
                    return {"code": code, "qty": p.volume, "cost": p.open_price}
            return {"code": code, "qty": 0}
        except Exception as e:
            return {"error": str(e)}


def load_broker(mode: Optional[str] = None) -> BaseBroker:
    """
    根据配置文件或参数创建 Broker 实例。
    mode 参数覆盖配置文件中的 broker_type。
    """
    cfg = {}
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as f:
            cfg = json.load(f)

    broker_type = mode or cfg.get("broker_type", "dry_run")

    if broker_type == "dry_run":
        logger.info("[Broker] 模式: dry_run（仅记录，不真实下单）")
        return DryRunBroker()
    elif broker_type == "easytrader":
        logger.info("[Broker] 模式: easytrader")
        return EasyTraderBroker(cfg)
    elif broker_type == "qmt":
        logger.info("[Broker] 模式: QMT")
        return QMTBroker(cfg)
    else:
        raise ValueError(f"未知 broker_type: {broker_type}")
