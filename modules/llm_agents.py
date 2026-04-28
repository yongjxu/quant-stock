# -*- coding: utf-8 -*-
"""
Tauric-style LLM 多智能体决策模块
5个专业金融智能体对 Qlib 信号进行投票，≥4票方可开仓。
- 支持 Anthropic Claude（claude-haiku，快速低成本）
- 支持 OpenAI（gpt-4o-mini，备选）
- 降级：rule-based 代理（供回测 / 无 API Key 时使用）
"""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── 模型配置 ──────────────────────────────────────────────────────
# Anthropic: haiku ≈ $0.25/M tokens，适合高频调用
_CLAUDE_MODEL  = "claude-haiku-4-5-20251001"
# OpenAI: gpt-4o-mini ≈ $0.15/M input tokens
_OPENAI_MODEL  = "gpt-4o-mini"
_MAX_TOKENS    = 400
_VOTE_TIMEOUT  = 25   # 秒

# 支持的 provider 标识
PROVIDER_ANTHROPIC = "anthropic"
PROVIDER_OPENAI    = "openai"

# ══════════════════════════════════════════════════════════════════
# 数据结构
# ══════════════════════════════════════════════════════════════════

@dataclass
class AgentVote:
    agent:       str
    vote:        bool          # True=支持开仓
    confidence:  float         # 0.0 ~ 1.0
    reason:      str           # 简短理由（≤100字）
    concerns:    list[str]     # 主要顾虑（最多3条）
    suggested_stop_adj:  float = 0.0   # 建议止损调整幅度（+/-）
    suggested_size_adj:  float = 0.0   # 建议仓位调整（乘数，默认1.0）


@dataclass
class VotingResult:
    yes_votes:   int
    no_votes:    int
    allow_trade: bool          # ≥4票 yes
    final_stop_pct:   float
    final_size_mult:  float    # 最终仓位乘数
    agent_votes: list[AgentVote]
    summary:     str           # 综合判断摘要


# ══════════════════════════════════════════════════════════════════
# 信号上下文格式化
# ══════════════════════════════════════════════════════════════════

def _format_signal_context(signal) -> str:
    """将 ArbitrageSignal 转为 LLM 可读文本"""
    return f"""
信号类型: {signal.signal_type} ({signal.pair_name})
方向: {signal.direction}
做多标的: {signal.long_sym} @ ¥{signal.trigger_price_long:.3f}
做空标的: {signal.short_sym} @ ¥{signal.trigger_price_short:.3f}
Z-score (偏离强度): {signal.zscore:.3f}
价差偏离: {signal.spread_pct:+.2f}%
当前市场环境: {signal.market_regime}
个股20日年化波动率: {signal.stock_vol*100:.1f}%
指数20日年化波动率: {signal.index_vol*100:.1f}%
20日价格相关性: {signal.corr_20d:.3f}
日均成交额(A股): {signal.avg_turnover_m:.0f}百万元
流动性检查: {"通过" if signal.liquidity_ok else "⚠️未通过"}
Qlib建议仓位: {signal.suggested_position_pct*100:.1f}%
Qlib建议止损: {signal.stop_loss_pct*100:.2f}%
Qlib建议止盈: {signal.take_profit_pct*100:.2f}%
""".strip()


# ══════════════════════════════════════════════════════════════════
# 基础智能体
# ══════════════════════════════════════════════════════════════════

class BaseFinancialAgent:

    name:       str = "Base"
    specialty:  str = "General"
    system_prompt: str = ""

    def vote(self, signal, api_key: str, extra_context: dict = None,
             provider: str = PROVIDER_ANTHROPIC) -> AgentVote:
        """
        调用 LLM API 投票，支持 Anthropic / OpenAI。
        无 API Key 或调用失败时自动降级到 rule-based 代理。
        """
        if api_key:
            try:
                if provider == PROVIDER_OPENAI:
                    return self._openai_vote(signal, api_key, extra_context or {})
                else:
                    return self._claude_vote(signal, api_key, extra_context or {})
            except Exception as e:
                logger.warning(f"[{self.name}] {provider} API 失败，降级规则代理: {e}")
        return self._rule_vote(signal, extra_context or {})

    # ── Anthropic Claude ──────────────────────────────────────────
    def _claude_vote(self, signal, api_key: str, extra: dict) -> AgentVote:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        user_content = self._build_user_prompt(signal, extra)

        resp = client.messages.create(
            model=_CLAUDE_MODEL,
            max_tokens=_MAX_TOKENS,
            system=self.system_prompt,
            messages=[{"role": "user", "content": user_content}],
        )
        text = resp.content[0].text.strip()
        return self._parse_response(text)

    # ── OpenAI ────────────────────────────────────────────────────
    def _openai_vote(self, signal, api_key: str, extra: dict) -> AgentVote:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        user_content = self._build_user_prompt(signal, extra)

        resp = client.chat.completions.create(
            model=_OPENAI_MODEL,
            max_tokens=_MAX_TOKENS,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user",   "content": user_content},
            ],
            response_format={"type": "json_object"},
        )
        text = resp.choices[0].message.content.strip()
        return self._parse_response(text)

    def _build_user_prompt(self, signal, extra: dict) -> str:
        ctx = _format_signal_context(signal)
        extra_str = "\n".join(f"{k}: {v}" for k, v in extra.items()) if extra else ""
        return f"""请基于以下量化信号数据，从{self.specialty}角度进行分析并投票。

## 信号数据
{ctx}

{f"## 补充上下文{chr(10)}{extra_str}" if extra_str else ""}

## 输出要求
严格按 JSON 格式回复，不要其他内容：
{{
  "vote": true/false,
  "confidence": 0.0~1.0,
  "reason": "简短判断理由（30字内）",
  "concerns": ["顾虑1", "顾虑2"],
  "stop_adj": 调整止损的增减幅度（百分点，如+0.5表示止损增加0.5%），
  "size_adj": 仓位调整乘数（如0.8表示减仓20%，1.2表示加仓20%）
}}"""

    def _parse_response(self, text: str) -> AgentVote:
        try:
            # 提取 JSON 块
            start = text.find("{")
            end   = text.rfind("}") + 1
            data  = json.loads(text[start:end])
            return AgentVote(
                agent       = self.name,
                vote        = bool(data.get("vote", False)),
                confidence  = float(data.get("confidence", 0.5)),
                reason      = str(data.get("reason", ""))[:120],
                concerns    = [str(c) for c in data.get("concerns", [])[:3]],
                suggested_stop_adj = float(data.get("stop_adj", 0.0)),
                suggested_size_adj = float(data.get("size_adj", 1.0)),
            )
        except Exception as e:
            logger.debug(f"[{self.name}] parse error: {e}, text={text[:100]}")
            return AgentVote(self.name, False, 0.3, "解析失败", ["API响应异常"])

    def _rule_vote(self, signal, extra: dict) -> AgentVote:
        """子类覆盖此方法提供规则化降级逻辑"""
        return AgentVote(self.name, False, 0.3, "规则代理默认拒绝", ["无API Key"])


# ══════════════════════════════════════════════════════════════════
# 5个专业智能体
# ══════════════════════════════════════════════════════════════════

class TechnicalAgent(BaseFinancialAgent):
    """技术面：判断价差形态、趋势、动量是否支持回归"""
    name      = "技术面智能体"
    specialty = "技术分析"
    system_prompt = """你是专业的技术分析师，专注于价差套利的形态识别。
分析重点：
1. Z-score 水平是否处于适合入场的区间（1.2~2.5最佳，超过3.0反转风险大）
2. 价差是否有顶/底背离的技术信号（相关性高+偏离大=均值回归概率高）
3. 波动率环境：高波动期间假信号多，低波动更可靠
4. 如果 market_regime 是 high_vol，应更谨慎投票
规则：对于 AB 价差，corr_20d > 0.3 且 |zscore| < 2.8 时技术面倾向支持；
对于强弱对冲，corr_20d < 0.7 时（相关性适中）更适合做强弱分离。"""

    def _rule_vote(self, signal, extra: dict) -> AgentVote:
        z       = abs(signal.zscore)
        cor     = signal.corr_20d
        vol_r   = getattr(signal, "vol_ratio", signal.stock_vol / max(signal.index_vol, 0.001))

        score = 0
        concerns = []

        # Z-score 区间：1.5~2.5 最优，过低无空间，过高反转风险大
        if 1.5 <= z <= 2.5:
            score += 3
        elif 1.2 <= z < 1.5:
            score += 1
            concerns.append(f"Z={z:.2f}偏低，价差空间不足以覆盖成本")
        elif 2.5 < z <= 3.0:
            score += 2
            concerns.append(f"Z={z:.2f}偏高，均值回归可能需更多时间")
        else:
            score += 0
            concerns.append(f"Z={z:.2f}超出3.0，反转风险大")

        # 相关性
        if signal.signal_type == "ab_spread":
            if cor > 0.5:   score += 2
            elif cor > 0.3: score += 1
            else:           concerns.append(f"AB相关性低({cor:.2f})，套利有效性存疑")
        else:
            if 0.35 < cor < 0.65: score += 2
            elif 0.2 < cor <= 0.35:
                score += 1
                concerns.append(f"强弱相关性偏低({cor:.2f})，信号噪音大")
            elif cor >= 0.65:
                concerns.append(f"相关性高({cor:.2f})，强弱差异不显著")

        # 波动率比：个股波动/指数波动，过高说明个股异动
        if vol_r > 3.5:
            score -= 1
            concerns.append(f"波动率比{vol_r:.1f}过高，个股异动风险")
        elif vol_r > 2.5:
            concerns.append(f"波动率比{vol_r:.1f}偏高，注意仓位")

        # 市场环境
        if signal.market_regime == "high_vol":
            score -= 2
            concerns.append("高波动环境，假信号概率大幅上升")
        elif signal.market_regime == "trending":
            score -= 1
            concerns.append("趋势市套利需谨慎，趋势可能持续")

        vote = score >= 4  # 提高门槛：原来 >= 2
        conf = min(0.9, 0.35 + score * 0.12)
        size_adj = 0.6 if signal.market_regime in ("high_vol", "trending") else 1.0
        return AgentVote(self.name, vote, conf, f"技术得分{score}/7，Z={z:.2f},cor={cor:.2f}",
                         concerns[:3], suggested_size_adj=size_adj)


class FundFlowAgent(BaseFinancialAgent):
    """资金面：判断成交量、换手率是否支持价差回归"""
    name      = "资金面智能体"
    specialty = "资金流向分析"
    system_prompt = """你是专业的资金流向分析师，专注于量价关系。
分析重点：
1. 日均成交额是否满足流动性要求（AB股A腿≥5000万，B腿≥100万）
2. 成交额趋势：放量+偏离扩大 = 还在发散；缩量+偏离大 = 趋于回归
3. 流动性不足时套利成本高、滑点大，应拒绝开仓
4. B股流动性天然较差，做大仓位需特别谨慎
规则：avg_turnover_m < 50百万 时资金面投反对票；< 20百万 时坚决反对。"""

    def _rule_vote(self, signal, extra: dict) -> AgentVote:
        tv = signal.avg_turnover_m
        z  = abs(signal.zscore)
        concerns = []
        score = 0

        if not signal.liquidity_ok:
            return AgentVote(self.name, False, 0.9, "流动性不足，拒绝开仓",
                             [f"成交额{tv:.0f}M<阈值"], suggested_size_adj=0.0)

        # 成交额分级（更严格：强弱对冲需要更高流动性）
        if signal.signal_type == "ab_spread":
            if tv >= 100:   score += 2
            elif tv >= 50:  score += 1
            else:           concerns.append(f"AB成交额{tv:.0f}M偏低，滑点风险大")
        else:
            # 强弱对冲：个股需要更高流动性
            if tv >= 500:   score += 3
            elif tv >= 200: score += 2
            elif tv >= 100: score += 1
            else:
                concerns.append(f"强弱对冲成交额{tv:.0f}M不足，流动性风险高")
                return AgentVote(self.name, False, 0.8,
                                 f"强弱对冲流动性不足({tv:.0f}M<100M)", concerns,
                                 suggested_size_adj=0.0)

        # Z-score 与流动性交叉验证：高Z且低流动性 → 不好出场
        if z > 2.5 and tv < 200:
            score -= 1
            concerns.append(f"Z={z:.2f}偏高但成交额{tv:.0f}M不足，出场风险大")

        # 个股波动率（高波动+低流动性 = 滑点翻倍）
        if signal.stock_vol > 0.4 and tv < 300:
            concerns.append(f"高波动({signal.stock_vol*100:.0f}%)+低流动({tv:.0f}M)，成本风险")
            score -= 1

        vote = score >= 2  # 提高门槛：原来 >= 1
        conf = min(0.85, 0.35 + tv / 600)
        return AgentVote(self.name, vote, conf, f"日均成交{tv:.0f}M，资金得分{score}",
                         concerns[:2], suggested_size_adj=min(1.0, tv / 500))


class MarketEnvAgent(BaseFinancialAgent):
    """市场环境：判断大盘是否处于高风险区间，是否适合做套利"""
    name      = "市场环境智能体"
    specialty = "宏观市场环境判断"
    system_prompt = """你是宏观市场环境分析专家，负责判断当前做套利是否安全。
分析重点：
1. market_regime：high_vol = 系统性风险高，套利双腿可能同向暴跌；trending = 套利效果好
2. 指数波动率：index_vol > 35% 年化 = 市场恐慌，套利收益难以预测
3. 相关性骤升：危机中所有资产相关性趋近1，对冲失效
4. 低波动率 low_vol / oscillating = 最佳套利环境
规则：
- high_vol + index_vol > 0.35 → 坚决反对
- trending（单边大涨/大跌）且 |trend_pct| > 5% → 谨慎，建议减仓
- low_vol / oscillating → 支持"""

    def _rule_vote(self, signal, extra: dict) -> AgentVote:
        regime  = signal.market_regime
        idx_vol = signal.index_vol
        cor     = signal.corr_20d
        z       = abs(signal.zscore)
        concerns = []

        # 一票否决：系统性高风险
        if regime == "high_vol" or idx_vol > 0.35:
            return AgentVote(self.name, False, 0.88, "高波动市场，套利双腿系统性风险高",
                             [f"index_vol={idx_vol*100:.0f}%", "high_vol regime"],
                             suggested_size_adj=0.5, suggested_stop_adj=0.5)

        score = 0

        # 环境加分
        if regime == "low_vol":
            score += 2
        elif regime == "oscillating":
            score += 2
        elif regime == "trending":
            score += 1
            concerns.append("趋势市套利风险高，趋势可能持续强化")
        else:
            score += 1

        # 指数波动率精细化
        if idx_vol < 0.15:
            score += 2
        elif idx_vol < 0.20:
            score += 1
        elif idx_vol > 0.28:
            score -= 1
            concerns.append(f"指数年化波动{idx_vol*100:.0f}%偏高，市场不稳定")

        # 在 low_vol/oscillating 环境中额外校验信号质量
        vol_r = getattr(signal, "vol_ratio", signal.stock_vol / max(signal.index_vol, 0.001))
        tv    = signal.avg_turnover_m

        if regime in ("low_vol", "oscillating"):
            # 相关性校验
            if signal.signal_type == "ab_spread" and cor < 0.4:
                score -= 1
                concerns.append(f"低波动期AB相关性({cor:.2f})仍不足")
            elif signal.signal_type != "ab_spread":
                if cor > 0.75:
                    score -= 1
                    concerns.append(f"相关性{cor:.2f}过高，强弱差异弱")
                elif cor < 0.35:
                    score -= 1
                    concerns.append(f"相关性{cor:.2f}过低，信号噪音大")

            # 波动率比（个股异动程度）
            if vol_r > 3.5:
                score -= 1
                concerns.append(f"个股波动/指数={vol_r:.1f}，个股异动大于市场，对冲效率低")

            # 低流动性在低波动期意味着价格发现不充分
            if tv < 200 and signal.signal_type != "ab_spread":
                score -= 1
                concerns.append(f"成交额{tv:.0f}M偏低，低波动期流动性不足风险更高")

        # 极端 Z 在低波动环境下疑似结构性偏离
        if z > 3.0 and regime == "low_vol":
            score -= 2
            concerns.append(f"低波动期Z={z:.2f}极端，疑似结构性偏离")

        vote = score >= 3  # 提高门槛：原来 >= 2
        conf = min(0.88, 0.40 + score * 0.10)
        size_adj = 0.7 if regime == "trending" else (1.0 if score >= 4 else 0.8)
        return AgentVote(self.name, vote, conf,
                         f"环境:{regime}，指数波动{idx_vol*100:.0f}%，得分{score}/6",
                         concerns[:2], suggested_size_adj=size_adj)


class StrategyAgent(BaseFinancialAgent):
    """策略逻辑：验证微型套利的数学逻辑是否成立"""
    name      = "策略智能体"
    specialty = "套利策略逻辑验证"
    system_prompt = """你是量化套利策略专家，验证微型套利的收益逻辑。
分析重点：
1. 预期收益 vs 止损：take_profit_pct / stop_loss_pct 的盈亏比是否 ≥ 2
2. 持仓期 1~3天 能否达成止盈目标（基于波动率估算）
3. 价差偏离幅度是否在历史典型回归区间内（2%~6%最优，>10%可能结构性偏移）
4. Z-score 在 1.2~2.0 之间的历史回归概率最高（≥2.5时反转风险上升）
规则：
- spread_pct ∈ [2%, 6%] → 微型套利目标，支持
- spread_pct > 8% → 警惕结构性问题，减半仓
- 盈亏比 < 1.5 → 反对"""

    def _rule_vote(self, signal, extra: dict) -> AgentVote:
        spread  = abs(signal.spread_pct)
        tp      = signal.take_profit_pct
        sl      = signal.stop_loss_pct
        rr      = tp / max(sl, 0.001)
        cor     = signal.corr_20d
        vol_r   = getattr(signal, "vol_ratio", signal.stock_vol / max(signal.index_vol, 0.001))
        tv      = signal.avg_turnover_m
        concerns = []

        score = 0

        # 盈亏比
        if rr >= 2.0:   score += 2
        elif rr >= 1.5: score += 1
        else:
            concerns.append(f"盈亏比{rr:.1f}<1.5，风险收益不匹配")
            return AgentVote(self.name, False, 0.8, f"盈亏比{rr:.1f}不合格", concerns,
                             suggested_size_adj=0.0)

        # 价差区间：强弱对冲 spread 常 >10%，需单独对待
        if signal.signal_type == "ab_spread":
            if 2.0 <= spread <= 6.0:    score += 2
            elif spread < 2.0:          concerns.append(f"价差{spread:.1f}%不足以覆盖成本")
            elif 6.0 < spread <= 10.0:  score += 1; concerns.append(f"价差{spread:.1f}%偏大")
            else:                        concerns.append(f"价差{spread:.1f}%疑似结构性偏离"); score -= 1
        else:
            # 强弱对冲 spread 天然大，关注 Z-score 和相关性
            z = abs(signal.zscore)
            if z >= 1.5 and cor >= 0.45:  score += 2
            elif z >= 1.2 and cor >= 0.35: score += 1
            else:
                concerns.append(f"Z={z:.2f}+corr={cor:.2f}，强弱信号质量不足")

        # 流动性与策略质量交叉：低流动性下高价差 = 无法全额获利
        if tv < 500 and spread > 10:
            score -= 1
            concerns.append(f"低流动({tv:.0f}M)+高价差({spread:.0f}%)，实际获利打折")

        # 相关性对策略有效性的影响
        if cor > 0.7 and signal.signal_type != "ab_spread":
            concerns.append(f"相关性{cor:.2f}过高，强弱差异易被市场消化")
            score -= 1

        vote = score >= 3
        conf = min(0.90, 0.40 + score * 0.12)
        return AgentVote(self.name, vote, conf,
                         f"价差{spread:.1f}%，盈亏比{rr:.1f}，逻辑{score}/5",
                         concerns[:2],
                         suggested_size_adj=0.6 if spread > 10 else 1.0)


class RiskAgent(BaseFinancialAgent):
    """风控：最终把关，从最坏情况出发评估风险"""
    name      = "风控智能体"
    specialty = "风险控制与仓位管理"
    system_prompt = """你是严格的量化风控专家，从最坏情况出发评估每笔交易。
分析重点：
1. 最大亏损评估：如果双腿同向运动（对冲失效），最大亏损是多少？
2. 流动性风险：止损时是否能以合理价格成交（B股尤其注意）
3. 相关性崩溃风险：market_regime=high_vol时，AB股可能双双暴跌
4. 仓位与资金匹配：suggested_position_pct * 2腿 * 资金 是否在承受范围
5. 小资金（5~20万）最高单组风险3%
规则：
- 流动性不OK → 一票否决
- 对冲失效最大损失 > 5% → 建议减仓至0.5x
- 所有风险通过 → 支持，给出精确止损建议"""

    def _rule_vote(self, signal, extra: dict) -> AgentVote:
        concerns = []
        stop_adj = 0.0
        size_adj = 1.0

        # 一票否决：流动性
        if not signal.liquidity_ok:
            return AgentVote(self.name, False, 0.95, "流动性未通过，一票否决",
                             ["无法保证止损成交", "成交额不达标"],
                             suggested_size_adj=0.0)

        # 对冲失效估算（双腿同向3σ移动）
        sv  = signal.stock_vol if signal.stock_vol > 0 else 0.25
        iv  = signal.index_vol if signal.index_vol > 0 else 0.20
        max_loss_1d = sv / np.sqrt(252) * 3  # 单腿3σ日内损失
        if max_loss_1d > 0.05:
            concerns.append(f"单腿3σ日损失{max_loss_1d*100:.1f}%，波动率较高")
            size_adj = 0.7

        # 高z-score反转风险
        if abs(signal.zscore) > 2.5:
            concerns.append(f"Z={abs(signal.zscore):.2f}>2.5，反转概率上升，建议减仓")
            size_adj = min(size_adj, 0.8)
            stop_adj = 0.3  # 放宽止损以容忍短暂扩散

        # 止损合理性
        sl = signal.stop_loss_pct
        daily_move = sv / np.sqrt(252)
        if sl < daily_move:
            stop_adj = max(stop_adj, daily_move * 100 - sl * 100)
            concerns.append(f"止损{sl*100:.2f}%小于日均波动{daily_move*100:.2f}%，建议放宽")

        # market_regime
        if signal.market_regime == "high_vol":
            size_adj = min(size_adj, 0.5)
            concerns.append("高波动市场，建议减半仓位")

        # 补充：成交额过低时对冲出场困难（关键风险）
        tv = signal.avg_turnover_m
        vol_r = getattr(signal, "vol_ratio", signal.stock_vol / max(signal.index_vol, 0.001))
        if tv < 200 and signal.signal_type != "ab_spread":
            concerns.append(f"强弱对冲成交额{tv:.0f}M过低，止损难以成交")
        if vol_r > 3.5 and signal.stock_vol > 0.4:
            concerns.append(f"波动率比{vol_r:.1f}高+个股波动{signal.stock_vol*100:.0f}%，对冲失效风险大")

        vote = len(concerns) < 3  # 恢复 < 3，但新增了更精准的顾虑条件
        conf = 0.85 if vote else 0.75
        reason = f"风控通过，仓位×{size_adj:.1f}" if vote else f"风险过高，建议放弃"
        return AgentVote(self.name, vote, conf, reason, concerns[:3],
                         suggested_stop_adj=round(stop_adj, 3),
                         suggested_size_adj=round(size_adj, 3))


# ══════════════════════════════════════════════════════════════════
# 多智能体投票引擎
# ══════════════════════════════════════════════════════════════════

_ALL_AGENTS = [
    TechnicalAgent(),
    FundFlowAgent(),
    MarketEnvAgent(),
    StrategyAgent(),
    RiskAgent(),
]

MIN_YES_VOTES = 4   # ≥4票允许开仓


def run_voting(signal, api_key: str = "",
               extra_context: dict = None,
               parallel: bool = True,
               provider: str = PROVIDER_ANTHROPIC) -> VotingResult:
    """
    对单个信号运行5智能体投票。
    provider: "anthropic"（默认）或 "openai"
    parallel=True 时并发调用 API，约5~10秒完成。
    无 api_key 时全部降级为规则代理，不消耗 API 费用。
    """
    extra = extra_context or {}
    votes: list[AgentVote] = []

    if parallel and api_key:
        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = {pool.submit(agent.vote, signal, api_key, extra, provider): agent
                    for agent in _ALL_AGENTS}
            for fut in as_completed(futs, timeout=_VOTE_TIMEOUT):
                try:
                    votes.append(fut.result())
                except Exception as e:
                    agent = futs[fut]
                    logger.warning(f"[{agent.name}] 投票超时或失败: {e}")
                    votes.append(AgentVote(agent.name, False, 0.2, "投票超时", ["网络异常"]))
    else:
        for agent in _ALL_AGENTS:
            votes.append(agent.vote(signal, api_key, extra, provider))

    return _aggregate_votes(signal, votes)


def _aggregate_votes(signal, votes: list[AgentVote]) -> VotingResult:
    yes_votes = sum(1 for v in votes if v.vote)
    no_votes  = len(votes) - yes_votes
    allow     = yes_votes >= MIN_YES_VOTES

    # 聚合止损调整（取最大建议增幅，即最保守）
    stop_adjs  = [v.suggested_stop_adj for v in votes if v.vote]
    size_mults = [v.suggested_size_adj for v in votes]

    stop_adj  = max(stop_adjs) if stop_adjs else 0.0
    # 仓位取所有智能体建议的调和平均（偏保守）
    size_mult = _harmonic_mean([m for m in size_mults if m > 0]) if size_mults else 1.0
    size_mult = max(0.3, min(1.5, size_mult))

    final_stop = signal.stop_loss_pct + stop_adj / 100
    final_stop = round(final_stop, 4)

    # 汇总摘要
    yes_agents = [v.agent for v in votes if v.vote]
    no_agents  = [v.agent for v in votes if not v.vote]
    verdict    = "✅ 允许开仓" if allow else "❌ 拒绝开仓"
    summary    = (
        f"{verdict}（{yes_votes}/{len(votes)}票）\n"
        f"支持：{', '.join(yes_agents) or '无'}\n"
        f"反对：{', '.join(no_agents) or '无'}\n"
        f"综合仓位乘数：×{size_mult:.2f}  最终止损：{final_stop*100:.2f}%"
    )

    return VotingResult(
        yes_votes=yes_votes,
        no_votes=no_votes,
        allow_trade=allow,
        final_stop_pct=final_stop,
        final_size_mult=size_mult,
        agent_votes=votes,
        summary=summary,
    )


def _harmonic_mean(values: list[float]) -> float:
    if not values:
        return 1.0
    return len(values) / sum(1.0 / max(v, 1e-9) for v in values)
