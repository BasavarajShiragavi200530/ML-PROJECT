import numpy as np
from PIL import Image, ImageDraw


def _asphalt(img_size):
    arr = np.random.normal(loc=60, scale=12, size=(img_size, img_size)).astype(np.uint8)
    # add faint lighter lines to mimic lane markings
    for i in range(3):
        x = np.random.randint(0, img_size)
        arr = np.clip(arr + (np.exp(-((np.arange(img_size)-x)**2)/(2*(2+i)**2)) * 40).astype(np.uint8)[:, None], 0, 255)
    return arr


def _gravel(img_size):
    arr = np.random.normal(loc=120, scale=40, size=(img_size, img_size)).astype(np.uint8)
    # speckle
    speckles = (np.random.rand(img_size, img_size) < 0.05)
    arr[speckles] = np.random.randint(80, 200, size=speckles.sum())
    return arr


def _dirt(img_size):
    base = np.full((img_size, img_size), 140, dtype=np.uint8)
    noise = np.random.normal(scale=18, size=(img_size, img_size)).astype(np.int16)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    # add smoother larger blotches
    for _ in range(3):
        cx, cy = np.random.randint(0, img_size, size=2)
        rr = np.ogrid[:img_size, :img_size]
        mask = (rr[0]-cx)**2 + (rr[1]-cy)**2 < (np.random.randint(img_size//8, img_size//4)**2)
        arr[mask] = np.clip(arr[mask] - np.random.randint(10, 40), 0, 255)
    return arr


def generate_synthetic_dataset(num_per_class=200, img_size=64, seed=42):
    np.random.seed(seed)
    classes = ['asphalt', 'gravel', 'dirt']
    X = []
    y = []
    for idx, cls in enumerate(classes):
        for _ in range(num_per_class):
            if cls == 'asphalt':
                im = _asphalt(img_size)
            elif cls == 'gravel':
                im = _gravel(img_size)
            else:
                im = _dirt(img_size)
            # convert to RGB by stacking
            im_rgb = np.stack([im, im, im], axis=2)
            X.append(im_rgb)
            y.append(idx)
    X = np.array(X)
    y = np.array(y)
    return X, y


if __name__ == '__main__':
    X, y = generate_synthetic_dataset(5, img_size=64)
    print('Sample shapes:', X.shape, y.shape)
