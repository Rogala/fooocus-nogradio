@echo off
rem Updates the Fooocus code and the Python packages. Models, images (outputs\), config.txt,
rem the embedded Python (python\) and the caches (.cache\) are kept.
setlocal EnableExtensions
cd /d "%~dp0"
set "ROOT=%~dp0"
set "CACHE=%ROOT%.cache"
set "TEMP=%CACHE%\temp"
set "TMP=%CACHE%\temp"
set "PIP_CACHE_DIR=%CACHE%\pip"
set "PYTHONNOUSERSITE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
if not exist "%TEMP%" mkdir "%TEMP%"

if exist "%ROOT%.git" (
    where git >nul 2>nul && (
        echo Updating the code with git ...
        git pull --ff-only || (echo git could not update - local changes? See the messages above. & goto :end)
        goto :packages
    )
)
echo This folder was not downloaded with git, so the code cannot be updated automatically.
echo Download the new version as a ZIP, unpack it and copy its files over this folder
echo (python\, models\, outputs\ and config.txt are not in the ZIP, so they stay as they are).
echo Then run update.bat or run.bat again to update the packages.

:packages
if exist "%ROOT%python\.installed" (
    "%ROOT%python\python.exe" "%ROOT%setup_env.py"
) else (
    echo The packages are installed on the next start of run.bat.
)

:end
pause
