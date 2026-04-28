# -*- coding: utf-8 -*-
"""
AI 策略优化接口
标准接口：
  get_param_suggest()   → dict  # 参数调整建议
  get_strategy_weight() → dict  # 策略权重调整建议
  get_switch_suggest()  → dict  # 策略开关建议

支持：Anthropic Claude / OpenAI / Rule-based（无大模型时降级）
建议结果持久化到 AiSuggestion 表，可通过 Web 后台审批后应用
"""
import json
from datetime import datetime
from typing import Optional

from core.logger import get_logger
from db.database import get_session
from db.models import AiSuggestion

log = get_logger("ai_optimizer")


class AIOptimizer:
    def __init__(self, cfg: dict, pnl_tracker, loss_analyzer, strategies: dict):
        self._cfg      = cfg.get("ai", {})
        self._pnl      = pnl_tracker
        self._loss     = loss_analyzer
        self._strategies = strategies   # name → strategy instance
        self._provider   = self._cfg.get("provider", "rule")
        self._model      = self._cfg.get("model", "claude-sonnet-4-6")
        self._api_key    = self._cfg.get("api_key", "")

    # ── 标准接口 ──────────────────────────────────────────────
    def get_param_suggest(self) -> dict:
        """
        分析历史收益/损失，建议参数调整。
        返回：{strategy: {param: {from, to, reason}}}
        """
        context = self._build_context()
        prompt  = self._build_param_prompt(context)
        raw     = self._call_ai(prompt)
        result  = self._parse_param_result(raw, context)
        self._save_suggestions(result, "param")
        return result

    def get_strategy_weight(self) -> dict:
        """
        建议各策略资金分配权重调整。
        返回：{strategy: {weight_pct: float, reason: str}}
        """
        context = self._build_context()
        prompt  = self._build_weight_prompt(context)
        raw     = self._call_ai(prompt)
        result  = self._parse_weight_result(raw, context)
        self._save_suggestions(result, "weight")
        return result

    def get_switch_suggest(self) -> dict:
        """
        建议开启/关闭某些策略。
        返回：{strategy: {enabled: bool, reason: str}}
        """
        context = self._build_context()
        prompt  = self._build_switch_prompt(context)
        raw     = self._call_ai(prompt)
        return self._parse_switch_result(raw, context)

    def apply_suggestion(self, suggestion_id: int) -> bool:
        """将数据库中的建议应用到策略参数"""
        with get_session() as s:
            sug = s.query(AiSuggestion).filter_by(id=suggestion_id).first()
            if not sug or sug.applied:
                return False

            strategy = self._strategies.get(sug.strategy)
            if not strategy:
                log.warning("strategy_not_found", name=sug.strategy)
                return False

            if sug.suggestion_type == "param":
                try:
                    new_val = json.loads(sug.value_to)
                    strategy.update_params({sug.param_key: new_val})
                    sug.applied    = True
                    sug.applied_at = datetime.now()
                    log.info("suggestion_applied", id=suggestion_id,
                             strategy=sug.strategy, param=sug.param_key, val=new_val)
                    return True
                except Exception as e:
                    log.error("apply_failed", id=suggestion_id, error=str(e))
        return False

    # ── 上下文构建 ────────────────────────────────────────────
    def _build_context(self) -> dict:
        summary  = self._pnl.get_summary()
        breakdown = self._pnl.get_strategy_breakdown(days=30)
        loss_data = {}
        try:
            loss_data = self._loss.run_daily_analysis()
        except Exception:
            pass

        return {
            "date":        datetime.now().strftime("%Y-%m-%d"),
            "summary":     summary,
            "breakdown":   breakdown,
            "losses":      loss_data.get("losses", {}),
            "total_loss":  loss_data.get("total_loss_cny", 0),
            "strategy_params": {
                name: strat.cfg for name, strat in self._strategies.items()
            }
        }

    # ── Prompt 构建 ───────────────────────────────────────────
    def _build_param_prompt(self, ctx: dict) -> str:
        return f"""你是一个量化交易参数优化专家。
分析以下低风险套利策略的运行数据，给出参数优化建议。
只做低风险套利（货基/跨境ETF/可转债/逆回购），不做方向性交易。

当前数据：
{json.dumps(ctx, ensure_ascii=False, indent=2)}

请分析并给出JSON格式的参数建议：
{{
  "策略名": {{
    "参数名": {{
      "current": 当前值,
      "suggested": 建议值,
      "reason": "简短理由（<100字）",
      "confidence": "high/medium/low"
    }}
  }}
}}

只返回JSON，不要其他文字。"""

    def _build_weight_prompt(self, ctx: dict) -> str:
        return f"""分析以下套利策略表现，给出资金权重分配建议。
总资金100%，各策略分配之和<=100%（预留现金）。

数据：{json.dumps(ctx.get("breakdown", {}), ensure_ascii=False)}

返回JSON：
{{"策略名": {{"weight_pct": 数字, "reason": "理由"}}}}
只返回JSON。"""

    def _build_switch_prompt(self, ctx: dict) -> str:
        return f"""基于以下策略表现数据，给出策略开关建议。
数据：{json.dumps(ctx.get("breakdown", {}), ensure_ascii=False)}

返回JSON：
{{"策略名": {{"enabled": true/false, "reason": "理由"}}}}
只返回JSON。"""

    # ── AI 调用 ───────────────────────────────────────────────
    def _call_ai(self, prompt: str) -> str:
        if self._provider == "anthropic" and self._api_key:
            return self._call_anthropic(prompt)
        elif self._provider == "openai" and self._api_key:
            return self._call_openai(prompt)
        else:
            return self._rule_based_suggest()

    def _call_anthropic(self, prompt: str) -> str:
        try:
            import anthropic
            import httpx
            # 直连，不使用系统代理
            http_client = httpx.Client(proxy=None, trust_env=False)
            client = anthropic.Anthropic(api_key=self._api_key, http_client=http_client)
            msg = client.messages.create(
                model=self._model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}]
            )
            return msg.content[0].text
        except Exception as e:
            log.error("anthropic_call_failed", error=str(e))
            return self._rule_based_suggest()

    def _call_openai(self, prompt: str) -> str:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self._api_key)
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1024,
            )
            return resp.choices[0].message.content
        except Exception as e:
            log.error("openai_call_failed", error=str(e))
            return self._rule_based_suggest()

    # ── 规则降级（无 AI 时使用）──────────────────────────────
    def _rule_based_suggest(self) -> str:
        """基于简单规则的参数建议（兜底）"""
        suggestions = {}
        breakdown = self._pnl.get_strategy_breakdown(30)
        for item in breakdown:
            strategy = item["strategy"]
            pnl      = item["pnl"]
            if pnl < 0:
                suggestions[strategy] = {
                    "min_rate": {
                        "suggested_action": "提高阈值",
                        "reason": f"近30日亏损 ¥{abs(pnl):.0f}，建议提高信号质量门槛",
                        "confidence": "medium"
                    }
                }
        return json.dumps(suggestions, ensure_ascii=False)

    # ── 解析 & 存储 ───────────────────────────────────────────
    def _parse_param_result(self, raw: str, ctx: dict) -> dict:
        try:
            # 提取 JSON 部分
            start = raw.find("{")
            end   = raw.rfind("}") + 1
            if start >= 0 and end > start:
                return json.loads(raw[start:end])
        except Exception:
            pass
        return {}

    def _parse_weight_result(self, raw: str, ctx: dict) -> dict:
        return self._parse_param_result(raw, ctx)

    def _parse_switch_result(self, raw: str, ctx: dict) -> dict:
        return self._parse_param_result(raw, ctx)

    def _save_suggestions(self, result: dict, sug_type: str):
        date_str = datetime.now().strftime("%Y-%m-%d")
        with get_session() as s:
            for strategy, params in result.items():
                if isinstance(params, dict):
                    for param_key, info in params.items():
                        if isinstance(info, dict):
                            s.add(AiSuggestion(
                                date             = date_str,
                                provider         = self._provider,
                                model            = self._model,
                                suggestion_type  = sug_type,
                                strategy         = strategy,
                                param_key        = param_key,
                                value_from       = json.dumps(info.get("current")),
                                value_to         = json.dumps(info.get("suggested", info.get("weight_pct"))),
                                reasoning        = info.get("reason", ""),
                            ))
        log.info("suggestions_saved", type=sug_type, count=len(result))

    def get_pending_suggestions(self) -> list[dict]:
        with get_session() as s:
            rows = s.query(AiSuggestion).filter_by(applied=False).order_by(
                AiSuggestion.created_at.desc()
            ).limit(50).all()
            return [
                {
                    "id": r.id, "date": r.date, "provider": r.provider,
                    "type": r.suggestion_type, "strategy": r.strategy,
                    "param_key": r.param_key, "from": r.value_from,
                    "to": r.value_to, "reason": r.reasoning,
                    "created_at": str(r.created_at),
                }
                for r in rows
            ]
