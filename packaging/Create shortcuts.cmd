@echo off
rem Creates "EDA Studio" shortcuts on the Desktop and in the Start Menu for the
rem EDA Studio.exe next to this file. Run it again after moving the folder.
rem Optional: pass a folder to create the shortcut there instead (used for testing).
setlocal
set "APPDIR=%~dp0"
set "ONLYDIR=%~1"
if not exist "%APPDIR%EDA Studio.exe" (
  echo Could not find "EDA Studio.exe" next to this file.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$app = Join-Path $env:APPDIR 'EDA Studio.exe';" ^
  "Get-ChildItem -LiteralPath $env:APPDIR -Recurse -File | Unblock-File -ErrorAction SilentlyContinue;" ^
  "$shell = New-Object -ComObject WScript.Shell;" ^
  "if ($env:ONLYDIR) { $dirs = @($env:ONLYDIR) } else { $dirs = @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs')) };" ^
  "foreach ($d in $dirs) { $l = $shell.CreateShortcut((Join-Path $d 'EDA Studio.lnk')); $l.TargetPath = $app; $l.WorkingDirectory = $env:APPDIR; $l.IconLocation = $app + ',0'; $l.Description = 'EDA Studio - exploratory data analysis'; $l.Save(); Write-Host ('Shortcut created: ' + (Join-Path $d 'EDA Studio.lnk')) }"
if errorlevel 1 (
  echo.
  echo Creating the shortcuts failed. You can still start EDA Studio.exe directly.
  pause
  exit /b 1
)
if "%ONLYDIR%"=="" (
  echo.
  echo Done - start EDA Studio from the Desktop or the Start Menu.
  timeout /t 4 >nul
)
