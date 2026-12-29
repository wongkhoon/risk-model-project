@echo off
powershell.exe -NoProfile -File "%~dp0run_api.ps1"
exit /b %errorlevel%
