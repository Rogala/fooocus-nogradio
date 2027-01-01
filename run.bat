@echo off
rem Fooocus launcher for Windows (64-bit). Double-click it, or pass options, e.g.:
rem   run.bat --preset realistic
rem   run.bat --listen --port 7865
rem
rem The first start sets everything up inside this folder, nothing is installed into Windows:
rem   1. downloads the official embedded Python from python.org into python\ (checksum verified)
rem   2. installs the PyTorch build for this computer (NVIDIA CUDA, Intel Arc XPU or CPU) into its own folder, e.g.
rem      python-cu132 (another graphics card can need another build, each one is kept)
rem   3. installs the other packages from requirements_versions.txt
rem Later starts only check that the packages are up to date and start Fooocus.
rem To uninstall, delete the folder.
setlocal EnableExtensions
cd /d "%~dp0"
set "ROOT=%~dp0"

rem Keep all temp files and caches inside this folder (not on drive C:). The system TEMP is remembered
rem for the web browser that Fooocus opens, so the browser keeps its own temp files where they were.
set "FOOOCUS_SYSTEM_TEMP=%TEMP%"
set "FOOOCUS_SYSTEM_TMP=%TMP%"
set "CACHE=%ROOT%.cache"
set "TEMP=%CACHE%\temp"
set "TMP=%CACHE%\temp"
set "PIP_CACHE_DIR=%CACHE%\pip"
set "HF_HOME=%CACHE%\huggingface"
set "TORCH_HOME=%CACHE%\torch"
set "PYTHONNOUSERSITE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
if not exist "%TEMP%" mkdir "%TEMP%"

rem Windows' own curl and tar (other copies in PATH, e.g. from Git, handle "D:\..." paths differently)
set "CURL=%SystemRoot%\System32\curl.exe"
set "TAR=%SystemRoot%\System32\tar.exe"
set "PYDIR=%ROOT%python"
set "PY=%PYDIR%\python.exe"

if not exist "%PYDIR%\.installed" (
    call :install_python
    if errorlevel 1 goto :failed
)

rem setup_env.py picks (and the first time installs) the Python folder with the PyTorch build for the graphics card,
rem e.g. python-cu132, and writes its name to python_env.txt
set "FOOOCUS_LAUNCHER=1"
:start
"%PY%" "%ROOT%setup_env.py" %*
if errorlevel 1 goto :failed
set "PYENV="
set /p PYENV=<"%CACHE%\python_env.txt"
if not defined PYENV goto :failed

"%ROOT%%PYENV%\python.exe" "%ROOT%launch.py" %*
rem 42: another graphics card was chosen in the interface (modules\device_choice.py), start again
if %errorlevel% equ 42 (
    set "FOOOCUS_RESTARTED=1"
    goto :start
)
goto :end


rem ------------------------------------------------------------------ embedded Python
:install_python
set "PYVER=3.14.10"
set "PYZIP=python-%PYVER%-embed-amd64.zip"
set "PYURL=https://www.python.org/ftp/python/%PYVER%/%PYZIP%"
set "PYSHA=90905e64a840557d8c1bc4f5b74db3d7ee85e3ffb217611cac1c7813acea4159"
set "PIPWHL=pip-26.3-py3-none-any.whl"
set "PIPURL=https://files.pythonhosted.org/packages/07/25/ee8c38ae72d66b844ce8eb9711ba905dba21ca1a8a0c960057c41cd23337/%PIPWHL%"
set "PIPSHA=f3b60b20ffaadd4415ed7957212a38ac63fa4c5fa375bd0f4a797777940fad13"

if /i not "%PROCESSOR_ARCHITECTURE%"=="AMD64" (
    echo This launcher supports 64-bit Intel/AMD Windows only ^(found: %PROCESSOR_ARCHITECTURE%^).
    exit /b 1
)
if not exist "%CURL%" (echo curl.exe was not found. Windows 10 version 1803 or newer is required. & exit /b 1)
if not exist "%TAR%" (echo tar.exe was not found. Windows 10 version 1803 or newer is required. & exit /b 1)

echo.
echo === First start: setting up Python %PYVER% in "%PYDIR%"
if exist "%PYDIR%" rmdir /s /q "%PYDIR%"
mkdir "%PYDIR%"

echo Downloading %PYURL%
"%CURL%" -L --fail --retry 3 -o "%CACHE%\%PYZIP%" "%PYURL%" || (echo Download failed. Check the internet connection. & exit /b 1)
call :check_sha256 "%CACHE%\%PYZIP%" %PYSHA% || exit /b 1
"%TAR%" -xf "%CACHE%\%PYZIP%" -C "%PYDIR%" || (echo Could not unpack %PYZIP%. & exit /b 1)
del "%CACHE%\%PYZIP%"

rem The embedded Python ignores site-packages and the script folder unless its ._pth file lists them.
rem Paths are relative to python\ ("..": the Fooocus folder).
(
    echo python314.zip
    echo .
    echo Lib\site-packages
    echo ..
    echo import site
) > "%PYDIR%\python314._pth"

echo Downloading pip
"%CURL%" -L --fail --retry 3 -o "%CACHE%\%PIPWHL%" "%PIPURL%" || (echo Download failed. Check the internet connection. & exit /b 1)
call :check_sha256 "%CACHE%\%PIPWHL%" %PIPSHA% || exit /b 1
rem A wheel is a zip file: unpacking it into site-packages installs pip (used as "python -m pip")
mkdir "%PYDIR%\Lib\site-packages"
"%TAR%" -xf "%CACHE%\%PIPWHL%" -C "%PYDIR%\Lib\site-packages" || (echo Could not unpack pip. & exit /b 1)
del "%CACHE%\%PIPWHL%"
"%PY%" -m pip --version || (echo pip does not start. & exit /b 1)

echo %PYVER%> "%PYDIR%\.installed"
echo Python is ready.
exit /b 0


:check_sha256
set "HASH="
for /f "skip=1 delims=" %%h in ('certutil -hashfile "%~1" SHA256') do if not defined HASH set "HASH=%%h"
set "HASH=%HASH: =%"
if /i not "%HASH%"=="%~2" (
    echo Checksum mismatch for "%~nx1" - the download is damaged or was changed. Deleted it, please try again.
    del "%~1"
    exit /b 1
)
exit /b 0


:failed
echo.
echo Setup failed - see the messages above. Run run.bat again to retry.

:end
pause
