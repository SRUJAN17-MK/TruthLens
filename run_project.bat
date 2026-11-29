@echo off
title Explainable Fake News Detection - Localhost Server
echo ======================================================================
echo Starting Explainable Fake News Detection System on Localhost...
echo ======================================================================
cd /d "%~dp0Explainable-Fake-News-Detection-using-Transformers-Based-Models"
python -m streamlit run app.py --server.port 8501
pause
