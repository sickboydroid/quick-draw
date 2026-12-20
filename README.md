# Quick Draw

A convolutional neural network that guesses what I'm drawing in real time.

[**Try it in your browser**](https://sickboydroid.github.io/quick-draw/)

![Drawing a triangle with live class predictions](assets/demo.gif)

I built this while learning neural networks with TensorFlow. I started with a dense classifier and have since expanded it to a convolutional network that recognizes all **345 Quick, Draw! categories**. The canvas accepts mouse and touch input and updates the five most likely classes as the sketch takes shape.

## How it works

- Drawings are cropped, centered, resized to 64 × 64 grayscale images, and normalized before inference.
- The CNN uses four convolutional layers (32, 64, 128, and 128 filters), each followed by max pooling, then a 256-unit dense layer and 345 output logits. Softmax converts the logits into probabilities.
- The included training notebook uses Adam, sparse categorical cross-entropy, dropout and staged training with fixed validation and test sets.
- The browser demo runs the exported `model_345_best.keras` checkpoint in a dedicated worker using TensorFlow.js and WebAssembly, with a JavaScript CPU fallback. Inference takes place on the user's device.

## Getting started

The browser demo includes the trained weights. To run it locally:

```bash
git clone https://github.com/sickboydroid/quick-draw.git
cd quick-draw
python -m http.server 8000 --directory web_interface
```

Open `http://localhost:8000`.

## Dataset and training

The data comes from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset). All 345 categories are rasterized from their original simplified stroke coordinates at 64 × 64. The default subset contains 10,000 drawings per category (3,450,000 drawings, about 14.1 GB as NumPy arrays).

To download the dataset and train a model, install the Python dependencies from the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download/download_data.py
```

For a smaller experiment, select categories and limit the number of drawings:

```bash
python download/download_data.py --classes apple butterfly tree --limit 5000
```

The script writes one `.npy` file per category to `Data/`. See [the data format](download/README.md) and [all available categories](download/categories.txt).

Open `guess_me_convo.ipynb` for CNN training and evaluation. The notebook streams new batches of drawings from the memory-mapped files, keeps class IDs fixed, and saves its best and latest checkpoints with their label mappings. It can also be run using `ipython guess_me_convo.ipynb` from the project directory. The original dense model experiment remains in `guess_me.ipynb`. The `guess_me_convo_saved.ipynb` notebook resumes training from the included best checkpoint. Open `category_accuracy.ipynb` to evaluate 500 randomly sampled drawings per category. It ranks accuracy and false-positive counts, reports each category’s share of all mistakes, and highlights overlap between the 100 lowest-accuracy categories and the 100 most frequent false-positive categories.

For the reduced 200-category experiment, `categories_200.json` lists the retained and excluded categories. Open `guess_me_200.ipynb` to train the same CNN with groups of 100 categories, at most 15 epochs per stage, and best-checkpoint saving to `saved_models/best_200.keras`.

Open `weights_visualize.ipynb` to inspect convolution kernels, weight distributions, and classifier weights in the saved CNN checkpoints.

To export a newly trained CNN to the browser demo:

```bash
python web_interface/export_model.py --model saved_models/model_345_best.keras --labels saved_models/model_345_best.labels.json
```

## Project structure

```text
quick-draw/
├── guess_me_convo.ipynb   # CNN training and evaluation
├── guess_me.ipynb         # Original dense classifier
├── guess_me_convo_saved.ipynb # Resume CNN training
├── category_accuracy.ipynb # Evaluate each category
├── categories_200.json    # Retained and excluded categories
├── guess_me_200.ipynb     # Train the 200-category CNN
├── weights_visualize.ipynb # Visualize saved CNN weights
├── saved_models/          # Best Keras checkpoint and labels
├── download/              # Dataset downloader and category list
├── web_interface/         # Browser demo, weights and model exporter
├── requirements.txt      # Dataset and notebook dependencies
└── assets/                # Demo recording
```

Data source and attribution: [Google Creative Lab — Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset).
