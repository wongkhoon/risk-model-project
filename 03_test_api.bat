@echo off
powershell.exe -NoProfile -File "%~dp0run_test.ps1"
exit /b %errorlevel%
