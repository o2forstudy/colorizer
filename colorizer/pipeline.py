
import os

import tensorflow as tf
import numpy as np
import cv2

from . import rgbtolab

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load pretrained model
model = tf.keras.models.load_model(
    os.path.join(BASE_DIR, "model.06-2.5489.hdf5"),
    compile=False
)

# Load 313 AB color-bin centers
q_ab = np.load(
    os.path.join(BASE_DIR, "pts_in_hull.npy")
)

T = 0.38
epsilon = 1e-8


def colorize_image(image_path):

    # 1. Load grayscale image
    grey_image = rgbtolab.grey_to_normed(image_path)

    # grey_image: (256, 256, 1)

    # Add batch dimension
    grey_image = np.expand_dims(grey_image, axis=0)

    # (1, 256, 256, 1)

    # 2. Model prediction
    prediction = model.predict(grey_image, verbose=0)

    print("Prediction shape:", prediction.shape)

    # (1, 64, 64, 313)

    # 3. Reshape prediction
    prediction = prediction.reshape(64 * 64, 313)

    # 4. Annealed mean decoding
    prediction = np.exp(
        np.log(prediction + epsilon) / T
    )

    prediction = prediction / np.sum(
        prediction, axis=1, keepdims=True
    )

    # 5. Decode 313 classes into AB channels
    q_a = q_ab[:, 0].reshape(1, 313)
    q_b = q_ab[:, 1].reshape(1, 313)

    predicted_a = np.sum(
        prediction * q_a, axis=1
    ).reshape(64, 64)

    predicted_b = np.sum(
        prediction * q_b, axis=1
    ).reshape(64, 64)

    # 6. Resize AB to 256x256
    predicted_a = cv2.resize(
        predicted_a, (256, 256),
        interpolation=cv2.INTER_CUBIC
    )

    predicted_b = cv2.resize(
        predicted_b, (256, 256),
        interpolation=cv2.INTER_CUBIC
    )

    # 7. Convert AB to OpenCV LAB range
    predicted_a = predicted_a + 128
    predicted_b = predicted_b + 128

    predicted_a = np.clip(
        predicted_a, 0, 255
    ).astype(np.uint8)

    predicted_b = np.clip(
        predicted_b, 0, 255
    ).astype(np.uint8)

    # 8. Get original L channel
    original_gray = cv2.imread(
        image_path, cv2.IMREAD_GRAYSCALE
    )

    original_gray = cv2.resize(
        original_gray, (256, 256)
    )

    gray_bgr = cv2.cvtColor(
        original_gray, cv2.COLOR_GRAY2BGR
    )

    lab = cv2.cvtColor(
        gray_bgr, cv2.COLOR_BGR2LAB
    )

    L = lab[:, :, 0]

    # 9. Construct LAB image
    output_lab = np.zeros(
        (256, 256, 3), dtype=np.uint8
    )

    output_lab[:, :, 0] = L
    output_lab[:, :, 1] = predicted_a
    output_lab[:, :, 2] = predicted_b

    # 10. Convert LAB to BGR
    colorized = cv2.cvtColor(
        output_lab, cv2.COLOR_LAB2BGR
    )

    cv2.imwrite("colorized_image.png", colorized)

    return colorized


if __name__ == "__main__":
    while True:
        n = int(input('enter n two digit'))

        image_path = f"archive/data/train_black/image00{n}.jpg"
        colorize_image(image_path)
