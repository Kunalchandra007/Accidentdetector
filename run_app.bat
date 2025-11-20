@echo off
echo ========================================
echo   Accident Detection Web Application
echo ========================================
echo.
echo Starting the application...
echo.
echo The app will open in your browser at:
echo http://localhost:8501
echo.
echo Press Ctrl+C to stop the server
echo ========================================
echo.

REM Activate virtual environment and run streamlit
call env\Scripts\activate.bat
streamlit run app.py

pause
