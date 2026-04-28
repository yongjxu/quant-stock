# -*- coding: utf-8 -*-
"""
FastAPI Web 管理后台
提供 RESTful API + 极简管理页面
启动：uvicorn api.app:app --host 0.0.0.0 --port 8080
"""
from datetime import datetime

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

from api.routes import (
    analytics_routes, ai_routes,
    order_routes, position_routes, strategy_routes,
)

_AUTH_TOKEN: str = ""
_bearer = HTTPBearer(auto_error=False)


def create_app(auth_token: str = "", enable_docs: bool = True) -> FastAPI:
    global _AUTH_TOKEN
    _AUTH_TOKEN = auth_token

    app = FastAPI(
        title="量化交易管理后台",
        description="低风险套利框架 — 策略管理 / 持仓 / 收益分析 / AI优化",
        version="1.0.0",
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── 路由注册 ────────────────────────────────────────────────
    for router in [
        strategy_routes.router,
        position_routes.router,
        order_routes.router,
        analytics_routes.router,
        ai_routes.router,
    ]:
        app.include_router(router, dependencies=[Depends(_auth_check)])

    # ── 系统接口 ────────────────────────────────────────────────
    @app.get("/health")
    def health():
        from db.database import check_health
        return {
            "status": "ok",
            "db":     check_health(),
            "time":   datetime.now().isoformat(),
        }

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return _DASHBOARD_HTML

    return app


# ── Bearer Token 鉴权 ───────────────────────────────────────────
def _auth_check(credentials: HTTPAuthorizationCredentials = Depends(_bearer)):
    if not _AUTH_TOKEN:
        return   # 未配置 token 则跳过鉴权
    if not credentials or credentials.credentials != _AUTH_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的 Bearer Token",
        )


# ── 极简管理页面（单页 HTML）──────────────────────────────────
_DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <title>量化交易管理后台</title>
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <style>
    body{font-family:'PingFang SC',sans-serif;background:#0f1117;color:#e0e0e0;margin:0;padding:20px}
    h1{color:#4fc3f7;border-bottom:1px solid #333;padding-bottom:8px}
    .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;margin:16px 0}
    .card{background:#1e2130;border-radius:8px;padding:16px;border-left:4px solid #4fc3f7}
    .card h3{margin:0 0 8px;color:#81d4fa;font-size:14px}
    .card .val{font-size:24px;font-weight:bold;color:#fff}
    .card .sub{font-size:12px;color:#888;margin-top:4px}
    table{width:100%;border-collapse:collapse;font-size:13px}
    th{background:#1a1e2e;padding:8px;text-align:left;color:#888}
    td{padding:8px;border-bottom:1px solid #1a1e2e}
    .buy{color:#00C851} .sell{color:#FF4444} .green{color:#4CAF50} .red{color:#F44336}
    .btn{background:#1565c0;color:#fff;border:none;padding:6px 12px;border-radius:4px;cursor:pointer;font-size:12px}
    .btn:hover{background:#1976d2} .btn.danger{background:#c62828} .btn.danger:hover{background:#d32f2f}
    select,input{background:#1a1e2e;border:1px solid #333;color:#e0e0e0;padding:4px 8px;border-radius:4px}
    .section{margin:20px 0} .label{color:#888;font-size:12px;margin-right:8px}
  </style>
</head>
<body>
  <h1>⚡ 量化交易管理后台</h1>
  <div id="status" style="color:#888;font-size:12px;margin-bottom:12px">加载中...</div>

  <!-- KPI -->
  <div class="grid" id="kpi"></div>

  <!-- 策略 -->
  <div class="section">
    <h2 style="color:#4fc3f7">策略管理</h2>
    <div id="strategies"></div>
  </div>

  <!-- 持仓 -->
  <div class="section">
    <h2 style="color:#4fc3f7">当前持仓</h2>
    <table id="positions">
      <tr><th>代码</th><th>名称</th><th>数量</th><th>成本价</th><th>现价</th><th>市值</th><th>浮盈</th></tr>
    </table>
  </div>

  <!-- 损失分析 -->
  <div class="section">
    <h2 style="color:#4fc3f7">今日损失分析</h2>
    <div id="loss" style="background:#1e2130;padding:12px;border-radius:8px;font-size:13px"></div>
    <button class="btn" onclick="loadLoss()" style="margin-top:8px">刷新损失报告</button>
  </div>

  <!-- AI 建议 -->
  <div class="section">
    <h2 style="color:#4fc3f7">AI 优化建议</h2>
    <button class="btn" onclick="getAISuggest()">获取 AI 建议</button>
    <div id="ai_suggest" style="margin-top:8px;background:#1e2130;padding:12px;border-radius:8px;font-size:13px;white-space:pre-wrap"></div>
  </div>

  <script>
    const BASE = '';
    const headers = {'Content-Type':'application/json'};

    async function api(path, method='GET', body=null) {
      const token = localStorage.getItem('token') || '';
      const opts = { method, headers: {...headers, 'Authorization': token ? `Bearer ${token}` : ''} };
      if (body) opts.body = JSON.stringify(body);
      const r = await fetch(BASE + path, opts);
      return r.json();
    }

    async function loadAll() {
      try {
        const [summary, positions, strategies] = await Promise.all([
          api('/analytics/summary'), api('/positions/'), api('/strategies/')
        ]);
        renderKPI(summary);
        renderPositions(positions);
        renderStrategies(strategies);
        document.getElementById('status').textContent = '最后更新：' + new Date().toLocaleTimeString();
      } catch(e) { document.getElementById('status').textContent = '加载失败：' + e.message; }
    }

    function renderKPI(s) {
      const pnlColor = s.cum_pnl >= 0 ? 'green' : 'red';
      document.getElementById('kpi').innerHTML = `
        <div class="card"><h3>总资产</h3><div class="val">¥${(s.total_asset||0).toLocaleString()}</div><div class="sub">现金 ¥${(s.cash||0).toLocaleString()}</div></div>
        <div class="card"><h3>累计盈亏</h3><div class="val ${pnlColor}">¥${(s.cum_pnl||0).toFixed(2)}</div><div class="sub">${(s.cum_pnl_pct||0).toFixed(3)}% | 年化 ${(s.annual_return_pct||0).toFixed(1)}%</div></div>
        <div class="card"><h3>最大回撤</h3><div class="val red">${(s.max_drawdown_pct||0).toFixed(2)}%</div><div class="sub">胜率 ${(s.win_rate_pct||0).toFixed(1)}%</div></div>
        <div class="card"><h3>资金利用率</h3><div class="val">${(s.capital_utilization||0).toFixed(1)}%</div><div class="sub">成交 ${s.total_trades||0} 笔</div></div>
      `;
    }

    function renderPositions(positions) {
      const tbody = positions.map(p => `
        <tr>
          <td>${p.symbol}</td><td>${p.name}</td><td>${p.qty}</td>
          <td>${(p.cost_price||0).toFixed(4)}</td><td>${(p.market_price||0).toFixed(4)}</td>
          <td>¥${(p.market_value||0).toFixed(2)}</td>
          <td class="${p.unrealized_pnl>=0?'green':'red'}">¥${(p.unrealized_pnl||0).toFixed(2)}</td>
        </tr>`).join('');
      document.getElementById('positions').innerHTML = `
        <tr><th>代码</th><th>名称</th><th>数量</th><th>成本价</th><th>现价</th><th>市值</th><th>浮盈</th></tr>
        ${tbody || '<tr><td colspan=7 style="color:#888;text-align:center">暂无持仓</td></tr>'}`;
    }

    function renderStrategies(strategies) {
      document.getElementById('strategies').innerHTML = strategies.map(s => `
        <div style="display:flex;align-items:center;gap:12px;padding:8px;background:#1e2130;border-radius:6px;margin-bottom:8px">
          <span style="width:140px">${s.name}</span>
          <span style="color:${s.enabled?'#4CAF50':'#888'}">${s.enabled?'●运行中':'○已停止'}</span>
          <button class="btn" onclick="toggleStrategy('${s.name}', ${s.enabled})">${s.enabled?'停止':'启动'}</button>
        </div>`).join('');
    }

    async function toggleStrategy(name, enabled) {
      await api(`/strategies/${name}/${enabled?'stop':'start'}`, 'POST');
      loadAll();
    }

    async function loadLoss() {
      const data = await api('/analytics/loss');
      document.getElementById('loss').innerHTML = JSON.stringify(data, null, 2);
    }

    async function getAISuggest() {
      document.getElementById('ai_suggest').textContent = '请求中...';
      const data = await api('/ai/suggest/params');
      document.getElementById('ai_suggest').textContent = JSON.stringify(data, null, 2);
    }

    loadAll();
    setInterval(loadAll, 30000);
  </script>
</body>
</html>
"""
