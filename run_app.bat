@echo off
echo ===========================================
echo Starting Sentiment Analysis App...
echo ===========================================

cd Project

if not exist "venv" (
    echo Virtual environment not found! Creating one...
    python -m venv venv
)

echo Activating Virtual Environment...
call venv\Scripts\activate

echo Installing/Verifying Dependencies...
pip install -r requirements.txt

echo.
echo Launching Application...
echo Open http://127.0.0.1:5000 in your browser.
echo Press Ctrl+C to stop the server.
echo.

python app.py

pause
