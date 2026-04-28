#!/bin/bash
# ============================================================
# 轻量量化交易框架 一键安装脚本
# 使用：bash install.sh [--dev]
# ============================================================
set -e

PYTHON=${PYTHON:-python3}
VENV_DIR=".venv"

echo "=== 量化交易框架安装 ==="
echo "Python: $($PYTHON --version)"

# 检查 Python 版本
$PYTHON -c "import sys; assert sys.version_info >= (3,10), 'Python 3.10+ required'" \
  || { echo "错误：需要 Python 3.10+"; exit 1; }

# 创建虚拟环境
if [ ! -d "$VENV_DIR" ]; then
  echo "创建虚拟环境..."
  $PYTHON -m venv $VENV_DIR
fi

# 激活
source $VENV_DIR/bin/activate 2>/dev/null || source $VENV_DIR/Scripts/activate 2>/dev/null

# 升级 pip
pip install --upgrade pip -q

# 安装依赖
echo "安装依赖..."
pip install -r requirements.txt -q

# 初始化配置文件
if [ ! -f "config.yaml" ]; then
  cp config.yaml.example config.yaml
  echo "已生成 config.yaml，请修改填写真实参数"
fi

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "已生成 .env，请填写券商账号等敏感配置"
fi

# 创建目录
mkdir -p data/reports logs

# 初始化数据库
echo "初始化数据库..."
$PYTHON -c "from db.database import init_db; init_db()"

echo ""
echo "=== 安装完成 ==="
echo "启动仿真模式：python run.py --mode simulation"
echo "启动实盘模式：python run.py --mode live"
echo "启动回测模式：python run.py --mode backtest --start 2024-01-01 --end 2024-12-31"
echo "仅启动 API  ：python run.py --api-only"
