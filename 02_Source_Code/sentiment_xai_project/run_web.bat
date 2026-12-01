@echo off
rem 一键启动浏览器版（默认 8000 端口，自动打开浏览器）
cd /d "%~dp0"

set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"

echo Using: %PY%
"%PY%" web_app.py %*
if errorlevel 1 pause
