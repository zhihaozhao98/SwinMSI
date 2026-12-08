@echo off
rem SwinMSI for Windows: drag an .imzML file onto this file, or double-click it and choose the file.
setlocal
title SwinMSI
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

if not exist "%~dp0swinmsi_sr.py" (
    echo Please extract the whole downloaded ZIP file first: right-click it, then "Extract All".
    goto end
)

where uv >nul 2>nul
if errorlevel 1 goto install
goto run

:install
echo SwinMSI needs the free program "uv" (https://docs.astral.sh/uv), which sets up Python for you.
choice /C YN /M "Install uv now"
if errorlevel 2 goto end
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
where uv >nul 2>nul
if errorlevel 1 (
    echo uv could not be installed. Please see docs\USER_GUIDE.md.
    goto end
)

:run
echo Starting SwinMSI. The first start downloads Python packages and takes a few minutes.
echo.
if "%~1"=="" (
    uv run --script "%~dp0swinmsi_sr.py"
) else (
    uv run --script "%~dp0swinmsi_sr.py" "%~1"
)

:end
echo.
pause
