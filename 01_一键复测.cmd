@echo off
setlocal
pushd "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul
if defined PAPER_PYTHON goto custom
if exist "%~dp0.venv\Scripts\python.exe" goto local
if exist "%~dp0..\..\fall-detection-pose\venv\Scripts\python.exe" goto recovered
if exist "G:\fall-detection-pose\venv\Scripts\python.exe" goto original
py -3.13 -u run.py %*
goto finish
:custom
"%PAPER_PYTHON%" -u run.py %*
goto finish
:local
"%~dp0.venv\Scripts\python.exe" -u run.py %*
goto finish
:recovered
"%~dp0..\..\fall-detection-pose\venv\Scripts\python.exe" -u run.py %*
goto finish
:original
"G:\fall-detection-pose\venv\Scripts\python.exe" -u run.py %*
:finish
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Run failed. See the log or the setup guide.
popd
if not defined PAPER_NO_PAUSE pause
exit /b %RESULT%
