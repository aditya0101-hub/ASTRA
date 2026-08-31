@echo off
title Drone Analyzer — Session Recorder
color 0A
cd /d "%~dp0"

:: Enable ANSI colours on Windows 10+
reg add HKCU\Console /v VirtualTerminalLevel /t REG_DWORD /d 1 /f >nul 2>&1

echo.
echo  ====================================================
echo    DRONE PILOT PERFORMANCE ANALYZER
echo    Simultaneous Session Recorder v3
echo  ====================================================
echo.

:: ────────────────────────────────────────────────────────────────────
:: STEP 1 — Virtual environment
:: ────────────────────────────────────────────────────────────────────
if not exist "drone_env\Scripts\activate.bat" (
    echo  [ERROR] Virtual environment not found.
    echo  Run setup:  python -m venv drone_env
    echo  Then:       drone_env\Scripts\activate
    echo  Then:       pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)
call drone_env\Scripts\activate.bat

:: ────────────────────────────────────────────────────────────────────
:: STEP 2 — Install obs-websocket-py silently if missing
:: ────────────────────────────────────────────────────────────────────
python -c "import obswebsocket" >nul 2>&1
if errorlevel 1 (
    echo  Installing obs-websocket-py...
    pip install obs-websocket-py --quiet
    python -c "import obswebsocket" >nul 2>&1
    if errorlevel 1 (
        echo  [ERROR] Could not install obs-websocket-py.
        echo  Run manually:  pip install obs-websocket-py
        pause
        exit /b 1
    )
    echo  [OK] obs-websocket-py installed.
)

:: ────────────────────────────────────────────────────────────────────
:: STEP 3 — Controller check
:: ────────────────────────────────────────────────────────────────────
echo  Checking controller...
python -c "import pygame;pygame.init();pygame.joystick.init();n=pygame.joystick.get_count();pygame.quit();exit(0 if n>0 else 1)" >nul 2>&1
if errorlevel 1 (
    echo.
    echo  [ERROR] No controller detected. Connect it and press any key.
    pause >nul
    python -c "import pygame;pygame.init();pygame.joystick.init();n=pygame.joystick.get_count();pygame.quit();exit(0 if n>0 else 1)" >nul 2>&1
    if errorlevel 1 (
        echo  [ERROR] Still not detected. Exiting.
        pause
        exit /b 1
    )
)
echo  [OK] Controller detected.

:: ────────────────────────────────────────────────────────────────────
:: STEP 4 — OBS running check
:: ────────────────────────────────────────────────────────────────────
echo  Checking OBS Studio...
:CHECK_OBS_RUNNING
tasklist /FI "IMAGENAME eq obs64.exe" 2>nul | find /I "obs64.exe" >nul 2>&1
if errorlevel 1 (
    tasklist /FI "IMAGENAME eq obs.exe" 2>nul | find /I "obs.exe" >nul 2>&1
    if errorlevel 1 (
        echo.
        echo  ====================================================
        echo   OBS Studio is NOT running.
        echo   Please open OBS Studio now.
        echo   Then press any key here to continue.
        echo  ====================================================
        pause >nul
        goto CHECK_OBS_RUNNING
    )
)
echo  [OK] OBS Studio is running.

:: ────────────────────────────────────────────────────────────────────
:: STEP 5 — Check OBS WebSocket port is open (TCP level)
::          Port 4455 = OBS 28+    Port 4444 = OBS 27
::          If REFUSED → WebSocket not enabled → show exact steps
:: ────────────────────────────────────────────────────────────────────
echo  Checking OBS WebSocket...

:CHECK_WS_PORT
:: Test port 4455 first
python -c "import socket; s=socket.create_connection(('localhost',4455),timeout=2); s.close(); print('OPEN')" >nul 2>&1
if not errorlevel 1 (
    echo  [OK] OBS WebSocket is active on port 4455.
    set OBS_WS_READY=1
    goto WS_READY
)

:: Test port 4444 fallback
python -c "import socket; s=socket.create_connection(('localhost',4444),timeout=2); s.close(); print('OPEN')" >nul 2>&1
if not errorlevel 1 (
    echo  [OK] OBS WebSocket is active on port 4444.
    set OBS_WS_READY=1
    goto WS_READY
)

:: Both ports refused — WebSocket is not enabled
echo.
echo  =====================================================
echo   OBS WebSocket is NOT enabled.
echo  =====================================================
echo.
echo   Do this RIGHT NOW in OBS Studio:
echo.
echo   1. Click the menu:  Tools
echo   2. Click:           WebSocket Server Settings
echo   3. TICK the box:    Enable WebSocket server
echo   4. Port:            4455    ^<-- leave as default
echo   5. Password:        leave BLANK
echo   6. Click:           OK
echo.
echo   Then come back here and press any key.
echo  =====================================================
echo.
pause >nul

:: Re-check after user enables it
python -c "import socket; s=socket.create_connection(('localhost',4455),timeout=2); s.close()" >nul 2>&1
if not errorlevel 1 goto WS_READY
python -c "import socket; s=socket.create_connection(('localhost',4444),timeout=2); s.close()" >nul 2>&1
if not errorlevel 1 goto WS_READY

echo  Still not open. Follow the steps above exactly and press any key.
pause >nul
goto CHECK_WS_PORT

:WS_READY

:: ────────────────────────────────────────────────────────────────────
:: STEP 6 — Session name
:: ────────────────────────────────────────────────────────────────────
echo.
set /p SESSION_NAME="  Session name (press Enter for auto-name): "
echo.

:: ────────────────────────────────────────────────────────────────────
:: STEP 7 — Launch
:: ────────────────────────────────────────────────────────────────────
echo  Launching simultaneous recorder...
echo.

if "%SESSION_NAME%"=="" (
    python scripts\launcher.py
) else (
    python scripts\launcher.py --session-name "%SESSION_NAME%"
)

if errorlevel 1 (
    echo.
    echo  [ERROR] Session ended with an error. See messages above.
) else (
    echo.
    echo  ====================================================
    echo   Session complete.
    echo   Open START_DASHBOARD.bat to analyse it.
    echo  ====================================================
)
echo.
pause
