@echo off
setlocal
set "ROOT=%~dp0.."
cd /d "%ROOT%"

echo ============================================
echo   DAIN Push
echo   Root: %ROOT%
echo ============================================
echo.

git status --short --branch
echo.
git push %*
set "RESULT=%errorlevel%"

echo.
if "%RESULT%"=="0" (
    echo   Push succeeded.
) else (
    echo   Push FAILED with code %RESULT% - check your network and credentials.
)
echo.
pause
