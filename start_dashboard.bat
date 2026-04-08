@echo off
REM ForecastPro Dashboard 启动脚本 (Windows)

echo 🚀 启动 ForecastPro AI需求预测仪表板...
echo ========================================

REM 检查streamlit是否安装
where streamlit >nul 2>nul
if errorlevel 1 (
    echo ❌ 未找到streamlit，请先安装: pip install streamlit
    pause
    exit /b 1
)

REM 检查Python依赖
echo 🔍 检查Python依赖...
python -c "import pandas, numpy, streamlit, plotly" 2>nul
if errorlevel 1 (
    echo ⚠️  部分依赖可能缺失，尝试安装...
    pip install -r requirements_dashboard.txt 2>nul || echo 请手动安装依赖
)

REM 启动仪表板
echo 🌐 启动Streamlit仪表板...
echo 📊 仪表板将在浏览器中打开...
echo 🔗 如果未自动打开，请访问: http://localhost:8501
echo 🛑 按 Ctrl+C 停止服务
echo ========================================

streamlit run dashboard.py