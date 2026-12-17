@echo off
title AgriScan AI Server
cd /d "%~dp0"
echo ============================================
echo   AgriScan AI - Server start ho raha hai...
echo ============================================
if exist "venv\Scripts\activate.bat" (
    call "venv\Scripts\activate.bat"
) else (
    echo [WARN] venv folder nahi mila. System Python use ho raha hai.
    echo        Agar error aaye to README ka Step 3 dekhein.
)
python app.py
echo.
echo ============================================
echo   Server band ho gaya. Agar upar koi ERROR hai
echo   to is window ka screenshot bhej dein.
echo ============================================
pause
