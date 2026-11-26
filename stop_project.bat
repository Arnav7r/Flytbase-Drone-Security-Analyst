@echo off
setlocal EnableExtensions

echo ==============================================================================
echo   FlytBase Drone Security Analyst - Stopping Services
echo ==============================================================================

powershell -NoProfile -Command ^
  "$ports = @(8000, 8501); $stopped = 0;" ^
  "foreach ($port in $ports) {" ^
  "  $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique;" ^
  "  foreach ($procId in $conns) {" ^
  "    if ($procId -le 0) { continue };" ^
  "    $proc = Get-Process -Id $procId -ErrorAction SilentlyContinue;" ^
  "    if ($null -eq $proc) { continue };" ^
  "    if ($proc.ProcessName -match '^(python|uvicorn|streamlit)') {" ^
  "      Stop-Process -Id $procId -Force -ErrorAction SilentlyContinue;" ^
  "      Write-Host ('[OK] Stopped ' + $proc.ProcessName + ' (PID ' + $procId + ') on port ' + $port + '.');" ^
  "      $stopped++;" ^
  "    } else {" ^
  "      Write-Host ('[WARN] Port ' + $port + ' is used by non-project process ' + $proc.ProcessName + ' (PID ' + $procId + '); left running.');" ^
  "    }" ^
  "  }" ^
  "};" ^
  "if ($stopped -eq 0) { Write-Host '[INFO] No running FastAPI (8000) or Streamlit (8501) processes found.' }"

exit /b 0
