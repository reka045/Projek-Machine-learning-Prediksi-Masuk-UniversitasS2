# UniChance
1. `pip install -r requirements.txt`
2. Unduh dataset Kaggle "Graduate Admissions" (mohansacharya) → taruh `Admission_Predict_Ver1.1.csv` di folder `data/`
3. `python train.py`
4. `python app.py` → buka http://127.0.0.1:5000
Deploy: `gunicorn app:app` (Render/Railway/PythonAnywhere). Pastikan `model/` ikut ter-upload.
