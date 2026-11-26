@echo off
setlocal EnableExtensions

set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

set "OPEN_BROWSER=1"
if /I "%~1"=="--no-browser" set "OPEN_BROWSER=0"

echo ==============================================================================
echo   FlytBase Drone Security Analyst - Windows Startup
echo ==============================================================================

set "VENV_ACTIVATE=%PROJECT_ROOT%.venv\Scripts\activate.bat"
set "VENV_PYTHON=%PROJECT_ROOT%.venv\Scripts\python.exe"

echo [1/5] Checking virtual environment...
if not exist "%VENV_ACTIVATE%" (
    echo [ERROR] Virtual environment activation script not found at:
    echo         "%VENV_ACTIVATE%"
    echo         Create it first with: python -m venv .venv
    exit /b 1
)
if not exist "%VENV_PYTHON%" (
    echo [ERROR] Virtual environment Python not found at "%VENV_PYTHON%".
    exit /b 1
)

call "%VENV_ACTIVATE%"
if errorlevel 1 (
    echo [ERROR] Failed to activate .venv.
    exit /b 1
)
echo [OK] Activated .venv: "%VENV_PYTHON%"

if not exist "%PROJECT_ROOT%.env" (
    echo [INFO] .env file not found; using default offline simulation settings.
)

echo [2/5] Verifying required Python dependencies...
"%VENV_PYTHON%" -c "import fastapi, uvicorn, streamlit, cv2, numpy, pydantic, pydantic_settings, yaml, langchain, langchain_google_genai, google.genai, httpx, drone_security" 1>nul 2>nul
if errorlevel 1 (
    echo [ERROR] One or more required dependencies are missing or broken in .venv.
    echo         Install them with: "%VENV_PYTHON%" -m pip install -r requirements.txt
    exit /b 1
)
echo [OK] All required dependencies verified.

echo [3/5] Starting FastAPI backend on http://127.0.0.1:8000 ...
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if %errorlevel%==0 goto :fastapi_already_running

ver >nul
start "FlytBase FastAPI Backend - 8000" "%VENV_PYTHON%" -m uvicorn drone_security.api.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 (
    echo [ERROR] Failed to launch FastAPI backend process.
    exit /b 1
)
goto :wait_fastapi

:fastapi_already_running
echo [INFO] FastAPI backend already running on port 8000. Skipping duplicate launch.

:wait_fastapi
powershell -NoProfile -Command "$ready=$false; for($i=0;$i -lt 30;$i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 2; if($r.StatusCode -eq 200){ $ready=$true; break } } catch {}; Start-Sleep -Milliseconds 500 }; if(-not $ready){ exit 1 }"
if errorlevel 1 (
    echo [ERROR] FastAPI backend did not become healthy on http://127.0.0.1:8000/health within 15s.
    exit /b 1
)
echo [OK] FastAPI backend is healthy at http://127.0.0.1:8000.

echo [4/5] Starting Streamlit dashboard on http://127.0.0.1:8501 ...
powershell -NoProfile -Command "if (Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if %errorlevel%==0 goto :streamlit_already_running

if not defined DRONE_SECURITY_API_URL set "DRONE_SECURITY_API_URL=http://127.0.0.1:8000"
ver >nul
start "FlytBase Streamlit Dashboard - 8501" "%VENV_PYTHON%" -m streamlit run dashboard/app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true --browser.gatherUsageStats false
if errorlevel 1 (
    echo [ERROR] Failed to launch Streamlit dashboard process.
    exit /b 1
)
goto :wait_streamlit

:streamlit_already_running
echo [INFO] Streamlit dashboard already running on port 8501. Skipping duplicate launch.

:wait_streamlit
powershell -NoProfile -Command "$ready=$false; for($i=0;$i -lt 40;$i++){ try { $r=Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8501' -TimeoutSec 2; if($r.StatusCode -eq 200){ $ready=$true; break } } catch {}; Start-Sleep -Milliseconds 500 }; if(-not $ready){ exit 1 }"
if errorlevel 1 (
    echo [ERROR] Streamlit dashboard did not become reachable on http://127.0.0.1:8501 within 20s.
    exit /b 1
)
echo [OK] Streamlit dashboard is ready at http://127.0.0.1:8501.

echo [5/5] Opening dashboard...
if "%OPEN_BROWSER%"=="1" (
    start "" "http://127.0.0.1:8501"
) else (
    echo [INFO] Browser auto-open skipped via --no-browser flag.
)

echo.
echo ==============================================================================
echo   FlytBase Drone Security Analyst is running!
echo   - FastAPI Backend   : http://127.0.0.1:8000  [Docs: /docs]
echo   - Streamlit Console : http://127.0.0.1:8501
echo   - Stop Services     : run stop_project.bat
echo ==============================================================================
exit /b 0
