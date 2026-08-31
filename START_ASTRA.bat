@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"

echo ============================================
echo   ASTRA - AI for Drone Simulation Training,
echo   Rating and Assessment
echo ============================================
echo.
echo   Starting the dashboard. Switch between
echo   Analysis and Training from inside it.
echo ============================================
echo.

rem Same interpreter-selection reasoning as run_training_mode.bat: prefer
rem a Python version with prebuilt wheels available for this project's
rem dependencies (opencv-python, pygame, etc. currently lack wheels for
rem the newest Python -- 3.14 at time of writing) over blindly using
rem whatever "py -3" resolves to.
set PYCMD=
for %%V in (3.13 3.12 3.11 3.10) do (
    if "!PYCMD!"=="" (
        py -%%V -c "import sys" >nul 2>&1
        if not errorlevel 1 set PYCMD=py -%%V
    )
)

if "%PYCMD%"=="" (
    echo No Python 3.10-3.13 installation found via the "py" launcher.
    echo.
    echo Versions currently visible to the py launcher:
    py -0
    echo.
    echo Install Python 3.13 from https://www.python.org/downloads/
    echo ^(check "Add python.exe to PATH" during install^), then run this
    echo launcher again.
    pause
    exit /b 1
)

echo Using interpreter: %PYCMD%
for /f "delims=" %%i in ('%PYCMD% -c "import sys; print(sys.executable)"') do echo   -^> %%i
echo.

rem ---- Dependency check ---------------------------------------------------
echo Checking dependencies...
%PYCMD% -c "import streamlit, pandas, numpy, cv2, plotly" 2>nul
if errorlevel 1 (
    echo   Some dashboard dependencies are missing -- installing...
    %PYCMD% -m pip install --quiet streamlit pandas numpy opencv-python plotly
    %PYCMD% -c "import streamlit, pandas, numpy, cv2, plotly" 2>nul
    if errorlevel 1 (
        echo.
        echo ERROR: dependencies still missing after install on %PYCMD%.
        echo Run this yourself and read the full output:
        echo   %PYCMD% -m pip install streamlit pandas numpy opencv-python plotly
        pause
        exit /b 1
    )
)
echo Dependencies OK.
echo.

%PYCMD% -m streamlit run run_dashboard.py

if errorlevel 1 (
    echo.
    echo ASTRA exited with an error - see above.
    pause
    exit /b 1
)

endlocal
