@echo off
cd /d "%~dp0"
title Dashboard Analisis & Prediksi Kapal GRU
echo =================================================================
echo   MEMULAI DASHBOARD KAPAL ACEH SINGKIL (DEEP LEARNING GRU)
echo   Alamat: http://localhost:8501
echo =================================================================
python -m streamlit run app.py --server.port 8501 --server.address localhost --server.showEmailPrompt false --browser.gatherUsageStats false
pause
