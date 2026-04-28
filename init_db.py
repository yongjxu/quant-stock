# -*- coding: utf-8 -*-
"""
数据库初始化脚本
用法：python init_db.py
"""

import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from modules.db import init_schema, sync_policy_watchlist, get_db_stats
from modules.policy_analyzer import get_all_policy_stocks


def main():
    print("正在初始化数据库表结构...")
    try:
        init_schema()
        print("  ✓ 表结构创建完成（9张表）")
    except Exception as e:
        print(f"  ✗ 初始化失败: {e}")
        sys.exit(1)

    print("正在同步政策研究股票池...")
    try:
        policy_stocks = get_all_policy_stocks()
        sync_policy_watchlist(policy_stocks)
        print(f"  ✓ 同步完成，共 {len(policy_stocks)} 只股票")
    except Exception as e:
        print(f"  ✗ 政策股票同步失败: {e}")

    print("数据库状态：")
    try:
        stats = get_db_stats()
        for table, count in stats.items():
            print(f"  {table:30s}: {count} 行")
    except Exception as e:
        print(f"  ✗ 获取统计失败: {e}")

    print("\n数据库初始化完成！")


if __name__ == "__main__":
    main()
