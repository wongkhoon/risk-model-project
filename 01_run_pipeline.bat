@echo off
powershell.exe -NoProfile -File "%~dp0run_all.ps1"
exit /b %errorlevel%
