# Builds EDA Studio into dist\EDA Studio\EDA Studio.exe and creates Desktop + Start Menu shortcuts.
#   powershell -ExecutionPolicy Bypass -File build.ps1            # full build
#   powershell -ExecutionPolicy Bypass -File build.ps1 -NoShortcut
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Theme <name> # another theme folder in frontend\src\theme (default: open)
param([switch]$NoShortcut, [string]$Theme = 'open')
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Set-Location $root

if (-not (Test-Path "$root\.venv\Scripts\python.exe")) {
    Write-Host '> Creating Python environment...'
    python -m venv .venv
    & "$root\.venv\Scripts\python.exe" -m pip install --upgrade pip
    # CPU-only PyTorch (neural models) - the default index would pull the much larger CUDA build
    & "$root\.venv\Scripts\pip.exe" install torch --index-url https://download.pytorch.org/whl/cpu
    & "$root\.venv\Scripts\pip.exe" install -r requirements.txt
}

Write-Host "> Building the user interface (theme: $Theme)..."
Push-Location "$root\frontend"
if (-not (Test-Path node_modules)) { npm install }
$env:THEME = $Theme
npm run build
if ($LASTEXITCODE -ne 0) { throw 'UI build failed' }
Pop-Location

Write-Host '> Packaging the application...'
& "$root\.venv\Scripts\pyinstaller.exe" eda_studio.spec --noconfirm --clean
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }

$exe = Join-Path $root 'dist\EDA Studio\EDA Studio.exe'
# license, third-party notices and the files for recipients go next to the program
$appDir = Join-Path $root 'dist\EDA Studio'
Copy-Item "$root\LICENSE.txt", "$root\NOTICE.txt", "$root\THIRD-PARTY-NOTICES.txt", "$root\packaging\READ ME FIRST.txt", "$root\packaging\Create shortcuts.cmd" -Destination $appDir -Force
if (-not $NoShortcut) {
    Write-Host '> Creating shortcuts...'
    $shell = New-Object -ComObject WScript.Shell
    $targets = @(
        [Environment]::GetFolderPath('Desktop'),
        (Join-Path ([Environment]::GetFolderPath('Programs')) '')
    )
    foreach ($dir in $targets) {
        $lnk = $shell.CreateShortcut((Join-Path $dir 'EDA Studio.lnk'))
        $lnk.TargetPath = $exe
        $lnk.WorkingDirectory = Split-Path $exe
        $lnk.IconLocation = "$exe,0"
        $lnk.Description = 'EDA Studio - interactive exploratory data analysis'
        $lnk.Save()
    }
}
Write-Host "`nDone: $exe"
