@echo off
call venv\Scripts\activate
streamlit run frontend\streamlit_app.py --server.port 8501
pause
