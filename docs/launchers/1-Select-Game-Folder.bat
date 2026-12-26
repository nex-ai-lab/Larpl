@echo off
setlocal
title Larp - Step 1: Select Title Folder
set "LARP_ROOT=%~dp0"
if "%LARP_ROOT:~-1%"=="\" set "LARP_ROOT=%LARP_ROOT:~0,-1%"

echo ====================================================================
echo  STEP 1: Select the Xbox Series (GDK) title folder (MicrosoftGame.config)
echo ====================================================================
echo.
powershell.exe -NoProfile -ExecutionPolicy Bypass -STA -Command "Add-Type -AssemblyName System.Windows.Forms; $dlg = New-Object System.Windows.Forms.FolderBrowserDialog; $dlg.Description = 'Select the GDK title folder containing MicrosoftGame.config'; $dlg.ShowNewFolderButton = $false; if ($dlg.ShowDialog() -eq 'OK') { $sel = $dlg.SelectedPath.TrimEnd('\'); if (Test-Path -LiteralPath (Join-Path $sel 'MicrosoftGame.config')) { [IO.File]::WriteAllText((Join-Path $env:LARP_ROOT 'game-dir.txt'), $sel + \"`r`n\", [Text.UTF8Encoding]::new($false)); Write-Host ('OK! Saved title folder: ' + $sel) -ForegroundColor Green } else { Write-Host ('ERROR: MicrosoftGame.config not found in: ' + $sel) -ForegroundColor Red; exit 1 } } else { Write-Host 'Cancelled.' -ForegroundColor Yellow; exit 2 }"
if errorlevel 1 (
    echo.
    echo You can also create game-dir.txt manually in this folder with the full path to the title folder.
)
echo.
pause
