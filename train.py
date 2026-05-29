import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
from dataset import generate_synthetic_dataset


def extract_hist_features(X, bins=16):
    # X: (N,H,W,3) uint8
    feats = []
    for img in X:
        chans = []
        for c in range(3):
            h, _ = np.histogram(img[:, :, c], bins=bins, range=(0, 256))
            chans.append(h / h.sum())
        feats.append(np.concatenate(chans))
    return np.array(feats)


def main():
    print('Generating synthetic dataset...')
    X, y = generate_synthetic_dataset(num_per_class=200, img_size=64)
    X_feat = extract_hist_features(X)
    X_train, X_test, y_train, y_test = train_test_split(X_feat, y, test_size=0.2, random_state=42, stratify=y)
    print('Training RandomForest...')
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print('\nClassification report:')
    print(classification_report(y_test, preds, target_names=['asphalt','gravel','dirt']))
    joblib.dump({'model': clf, 'classes': ['asphalt','gravel','dirt']}, 'rf_road_model.joblib')
    print('\nSaved model to rf_road_model.joblib')


if __name__ == '__main__':
    main()
