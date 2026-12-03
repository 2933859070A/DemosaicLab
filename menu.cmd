@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv313\Scripts\python.exe" (
    echo Virtual environment not found.
    echo Please check the README first.
    pause
    exit /b 1
)
".venv313\Scripts\python.exe" -m lab.menu
if errorlevel 1 pause
