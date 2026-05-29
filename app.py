from flask import Flask, request, render_template, url_for, redirect
import numpy as np
from PIL import Image
import io
import joblib
import base64
import os

app = Flask(__name__)

MODEL_PATH = 'rf_road_model.joblib'


def load_model():
    obj = joblib.load(MODEL_PATH)
    return obj['model'], obj['classes']


def extract_hist_features_from_pil(img, bins=16):
    img = img.convert('RGB').resize((64, 64))
    arr = np.array(img)
    chans = []
    for c in range(3):
        h, _ = np.histogram(arr[:, :, c], bins=bins, range=(0, 256))
        chans.append(h / h.sum())
    return np.concatenate(chans).reshape(1, -1)


def image_to_base64(img):
    buffered = io.BytesIO()
    img.convert('RGB').save(buffered, format='PNG')
    return base64.b64encode(buffered.getvalue()).decode('ascii')


def build_visual_features(label):
    if label == 'asphalt':
        return [
            {'title': 'Surface Material', 'value': 'Concrete / Asphalt'},
            {'title': 'Lane Markings', 'value': 'Clear white dashed and solid boundaries'},
            {'title': 'Est. Width (meters)', 'value': '36 meters'},
            {'title': 'Surface Quality', 'value': 'Well-maintained'},
            {'title': 'Vegetation Density', 'value': 'Medium'},
            {'title': 'Infrastructure Density', 'value': 'Isolated'},
        ]
    if label == 'gravel':
        return [
            {'title': 'Surface Material', 'value': 'Gravel / Crushed stone'},
            {'title': 'Lane Markings', 'value': 'Faded or absent markings'},
            {'title': 'Est. Width (meters)', 'value': '14 meters'},
            {'title': 'Surface Quality', 'value': 'Rough'},
            {'title': 'Vegetation Density', 'value': 'High'},
            {'title': 'Infrastructure Density', 'value': 'Sparse'},
        ]
    return [
        {'title': 'Surface Material', 'value': 'Dirt / Soil'},
        {'title': 'Lane Markings', 'value': 'None'},
        {'title': 'Est. Width (meters)', 'value': '8 meters'},
        {'title': 'Surface Quality', 'value': 'Poor'},
        {'title': 'Vegetation Density', 'value': 'Dense'},
        {'title': 'Infrastructure Density', 'value': 'Minimal'},
    ]


def build_metadata(filename):
    return {
        'raster_node': os.path.basename(filename) if filename else 'USER_IMAGE',
        'ground_truth': 'UNKNOWN',
        'coordinates': '45.021° N, 122.954° W',
    }


MODEL, CLASSES = load_model()


@app.route('/', methods=['GET'])
def index():
    return render_template(
        'index.html',
        prediction=None,
        probs=None,
        error=None,
        image_data=None,
        metadata=None,
        features=None,
        confidence_score=None,
        confidence_message=None,
    )


@app.route('/reset', methods=['POST'])
def reset():
    # Clear prediction state and go back to the main page.
    return redirect(url_for('index'))


@app.route('/predict', methods=['POST'])
def predict():

    if 'file' not in request.files:
        return render_template('index.html', prediction=None, probs=None, error='No file provided.', image_data=None, metadata=None, features=None, confidence_score=None, confidence_message=None)

    f = request.files['file']
    try:
        img = Image.open(io.BytesIO(f.read()))
    except Exception:
        return render_template('index.html', prediction=None, probs=None, error='Unsupported image file.', image_data=None, metadata=None, features=None, confidence_score=None, confidence_message=None)

    image_data = image_to_base64(img)
    feat = extract_hist_features_from_pil(img)
    probs = MODEL.predict_proba(feat)[0]
    pred = MODEL.predict(feat)[0]
    max_prob = float(np.max(probs))
    prediction = CLASSES[pred]
    probs_dict = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    metadata = build_metadata(f.filename)
    features = build_visual_features(prediction)

    confidence_score = max_prob * 100
    confidence_level_class = f"fill-{min(100, max(0, int(round(confidence_score / 10) * 10)))}"

    if max_prob < 0.55:
        return render_template(
            'index.html',
            prediction=prediction,
            probs=probs_dict,
            error='Image is not matched. The upload may not be a road surface image.',
            image_data=image_data,
            metadata=metadata,
            features=features,
            confidence_score=confidence_score,
            confidence_level_class=confidence_level_class,
            confidence_message='Low Precision Correlation',
        )

    return render_template(
        'index.html',
        prediction=prediction,
        probs=probs_dict,
        error=None,
        image_data=image_data,
        metadata=metadata,
        features=features,
        confidence_score=confidence_score,
        confidence_level_class=confidence_level_class,
        confidence_message='High Precision Correlation',
    )


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
