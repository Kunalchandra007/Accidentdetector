@echo off
echo ========================================
echo   Starting Flask Backend Server
echo ========================================
echo.
echo Backend API will run at:
echo http://localhost:5000
echo.
echo Press Ctrl+C to stop the server
echo ========================================
echo.

call env\Scripts\activate.bat
cd backend
python app.py

pause
