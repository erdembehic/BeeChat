@echo off
rem BeeChat - Windows: cift tiklayin. Ilk acilista kurulum yapar.
chcp 65001 >nul
set PYTHONUTF8=1
cd /d "%~dp0"
if exist ".venv\.kuruldu" goto run
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" || (
  echo Python 3.11 veya ustu gerekli: https://www.python.org/downloads/
  pause
  exit /b 1
)
echo Kurulum yapiliyor, bir kez. Internet hizina gore birkac dakika surebilir...
%PY% -m venv .venv || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
echo ok> ".venv\.kuruldu"
:run
".venv\Scripts\python.exe" start.py %*
if errorlevel 1 pause
exit /b
:fail
echo Kurulum tamamlanamadi; yukaridaki hatayi kontrol edin.
pause
exit /b 1
