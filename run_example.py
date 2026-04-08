#!/usr/bin/env python3
"""
ForecastPro Agent 示例运行脚本

运行完整预测管道并生成管理报告
"""

import sys
import os
import warnings

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from forecastpro import ForecastProAgent

# 忽略警告
warnings.filterwarnings('ignore')

def main():
    """运行示例"""
    print("=" * 80)
    print("ForecastPro AI需求预测Agent - 示例运行")
    print("=" * 80)

    # 创建Agent实例
    agent = ForecastProAgent(
        time_col='date',
        demand_col='demand',
        freq='D',
        random_seed=42
    )

    # 数据文件路径
    data_path = os.path.join(os.path.dirname(__file__), 'example_data.csv')

    if not os.path.exists(data_path):
        print(f"错误: 数据文件不存在: {data_path}")
        print("请确保example_data.csv文件存在")
        return

    # 运行完整预测管道
    try:
        report = agent.run_full_pipeline(data_path)
        print("\n✅ 示例运行完成!")
    except Exception as e:
        print(f"\n❌ 运行过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()