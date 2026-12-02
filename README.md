# Black and white image colorizer

A small Django app that colors a grayscale photo with a pretrained Keras model. Upload a JPG, PNG, or WEBP, and the page shows the original next to the color result.

## Requirements

- Python 3.12
- The weight file `colorizer/colorizer/model.06-2.5489.hdf5`
- The color-bin file `colorizer/colorizer/pts_in_hull.npy`

## Setup

From the project root:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r colorizer/requirements.txt
```

## Run

```bash
cd colorizer
python manage.py runserver
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/). The first start is slow because TensorFlow loads the model when the app starts.

## How it works

1. The upload is resized to 256×256 grayscale and scaled to 0–1.
2. The model predicts 313 AB color bins at 64×64.
3. Those bins are turned into A and B channels, resized back to 256×256, and combined with the photo’s lightness.
4. The LAB image is converted to color and shown in the browser.

## Layout

```
colorizer/
  manage.py
  requirements.txt
  templates/home.html          # upload page
  colorizer/
    view.py                    # upload handling
    pipeline.py                # colorization
    rgbtolab.py                # grayscale preprocessing
    model.06-2.5489.hdf5
    pts_in_hull.npy
```

`preprocessing_pyfiles/` and the copy of `pipeline.py` at the project root are the earlier scripts used to prepare images and try the model outside Django.
