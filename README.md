<<<<<<< HEAD
# Road Type Classifier (Synthetic demo)

This small demo generates synthetic GIS-like road patches (asphalt, gravel, dirt), trains a RandomForest on simple color-histogram features, and serves predictions via a Flask app.

Quick steps:

1. Activate your virtualenv (you already have `myenv`):

```powershell
(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& "c:\Users\Dell\OneDrive\Desktop\ML PROJECT\myenv\Scripts\Activate.ps1")
```

2. Install requirements:

```powershell
pip install -r requirements.txt
```

3. Train model:

```powershell
python train.py
```

4. Start server:

```powershell
python app.py
```

Open http://127.0.0.1:5000/ in your browser and upload an image.
=======
# ML-PROJECT
ML
>>>>>>> 887f5e0ef85d187c4406861383b17a9142485d9f
