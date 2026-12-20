# Quick Draw

Draw a sketch and watch a neural network guess what it is in real time.

[**Try the 200-category model**](https://sickboydroid.github.io/quick-draw/) · [345 categories](https://sickboydroid.github.io/quick-draw/345/) · [11 categories](https://sickboydroid.github.io/quick-draw/11/)

![Live drawing predictions](assets/demo.gif)

The project uses 64 × 64 grayscale drawings from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset). The default CNN recognizes 200 curated categories. Both CNNs use four convolution and pooling blocks, a 256-unit dense layer and softmax probabilities. The original 11-category model uses dense layers.

The browser demo runs inference on the device using TensorFlow.js and WebAssembly.

## Train a model

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download/download_data.py
```

The downloader saves one NumPy array per category. By default it downloads 10,000 drawings for each of 345 categories. See the [download instructions](download/README.md) for smaller datasets.

Open [train.ipynb](train.ipynb) and edit the settings in the first code cell, including the number of categories, drawings per stage, categories loaded together, batch size, epochs and maximum stages per run. The notebook trains a CNN on successive groups of drawings, keeping fixed validation and test examples. It saves the best model and resumes from the latest completed stage. The 200-category selection is recorded in [categories_200.json](categories_200.json).

## Run the demo locally

With the saved models and Python dependencies available:

```bash
python web_interface/export_model.py
python -m http.server 8000 --directory web_interface
```

Open [localhost:8000](http://localhost:8000). The exporter creates a page for each saved model, using the 200-category best checkpoint at the root.


## Saved models

See [saved_models/README.md](saved_models/README.md) for the available checkpoints and label mappings. The published checkpoints are included in this repository.

GitHub Pages exports the published checkpoints automatically whenever a model or the browser interface changes.
