# Quick Draw

Draw a sketch and watch a neural network guess what it is in real time.

[**Try Quick Draw**](https://sickboydroid.github.io/quick-draw/)

![Live drawing predictions](assets/demo.gif)

The project uses 64 × 64 grayscale drawings from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset). The default CNN recognizes 200 curated categories. The 200- and 345-category CNNs use four convolution and pooling blocks and a 256-unit dense layer. The 20-category CNN uses three blocks and a 128-unit dense layer. The original 11-category model uses dense layers.

The browser demo runs inference on the device using TensorFlow.js and WebAssembly. It downloads compact 16-bit browser weights and converts them back to float32 for inference.

## Train a model

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download/download_data.py
```

The downloader saves one NumPy array per category. By default it downloads 10,000 drawings for each of 345 categories. See the [download instructions](download/README.md) for smaller datasets.

Train with three settings:

```bash
python train.py --categories 200 --samples 250 --epochs 15
```

Alternatively, set the same three values in [train.ipynb](train.ipynb). The trainer uses successive groups of drawings, reserves fixed validation and test examples and automatically keeps the highest validation-accuracy checkpoint. Running it again starts from the saved best model. The 200-category selection is recorded in [categories_200.json](categories_200.json).

## Run the demo locally

With the saved models and Python dependencies available:

```bash
python web_interface/export_model.py
python -m http.server 8000 --directory web_interface
```

Open [localhost:8000](http://localhost:8000). The model selector starts with the 200-category checkpoint and loads other models only when selected. You can begin drawing while the selected model loads. The four model options are listed by category count.

Open the category gallery to browse example drawings for all 345 categories. Generate the gallery images from the dataset with `python web_interface/generate_examples.py`. Each category uses the most confidently recognized drawing from a seeded sample of the full dataset.

## Saved models

See [saved_models/README.md](saved_models/README.md) for the available checkpoints and label mappings. The published checkpoints are included in this repository.

GitHub Pages exports the published checkpoints automatically whenever a model or the browser interface changes.
