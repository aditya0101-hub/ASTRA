@echo off
title Drone Analyzer — Controller Setup
color 0A

:: ════════════════════════════════════════════════════════════════════
::  SETUP_CONTROLLER.bat
::  Run this ONCE to identify your controller axis indices and save
::  them automatically to config\settings.py.
::  Double-click this file with your controller connected.
:: ════════════════════════════════════════════════════════════════════

cd /d "%~dp0"

echo.
echo  ===================================================
echo    DRONE PILOT PERFORMANCE ANALYZER
echo    Controller Setup
echo  ===================================================
echo.

:: Check virtual environment
if not exist "drone_env\Scripts\activate.bat" (
    echo  [ERROR] Virtual environment not found.
    echo  Run setup first: python -m venv drone_env
    echo  Then: drone_env\Scripts\activate
    echo  Then: pip install -r requirements.txt
    pause
    exit /b 1
)

call drone_env\Scripts\activate.bat

:: Check controller is connected
echo  Checking for controller...
python -c "import pygame; pygame.init(); pygame.joystick.init(); n=pygame.joystick.get_count(); pygame.quit(); exit(0 if n>0 else 1)" >nul 2>&1
if errorlevel 1 (
    echo.
    echo  [ERROR] No controller detected.
    echo  Connect your transmitter then press any key to retry.
    pause
    python -c "import pygame; pygame.init(); pygame.joystick.init(); n=pygame.joystick.get_count(); pygame.quit(); exit(0 if n>0 else 1)" >nul 2>&1
    if errorlevel 1 (
        echo  [ERROR] Still not detected. Check connection and try again.
        pause
        exit /b 1
    )
)

echo  [OK] Controller found. Launching axis finder...
echo.

python scripts\find_axes.py

echo.
if errorlevel 1 (
    echo  Setup exited with an error. Check messages above.
) else (
    echo  Setup complete. You can now use START_RECORDING.bat
)
pause
