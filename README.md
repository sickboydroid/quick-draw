# Quick Draw

A convolutional neural network that guesses what I'm drawing in real time.

[**Try it in your browser**](https://sickboydroid.github.io/quick-draw/)

![Live predictions for a radio, birthday cake, donut, wine bottle and hourglass](assets/demo.gif)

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

Open `train_cnn.ipynb` for staged CNN training and evaluation. Set `resume_from` and the starting batch to continue from a checkpoint. The original dense experiment is in `train_dense.ipynb`.

`evaluate_categories.ipynb` samples 500 drawings per category and reports per-category accuracy, false positives, and the overlap between the weakest and most frequently confused categories. `visualize_weights.ipynb` displays convolution kernels, weight distributions, and classifier weights.

`guess_me_200.ipynb` trains the reduced CNN using the selection in `categories_200.json`. It processes groups of 100 categories for up to 15 epochs per stage and saves best and latest checkpoints so training can resume.

See [saved model details](saved_models/README.md) for architectures, checkpoints, and label mappings.

To export a newly trained CNN to the browser demo:

```bash
python web_interface/export_model.py --model saved_models/model_345_best.keras --labels saved_models/model_345_best.labels.json
```

## Project structure

```text
quick-draw/
├── README.md                  # Project guide and setup instructions
├── .gitignore                 # Excludes local data and generated files
├── requirements.txt           # Python dependencies
├── train_dense.ipynb          # Original dense classifier experiment
├── train_cnn.ipynb            # CNN training, resume and evaluation
├── guess_me_200.ipynb         # Train and resume the 200-category CNN
├── categories_200.json        # Retained and excluded categories
├── evaluate_categories.ipynb  # Accuracy and false positives by category
├── visualize_weights.ipynb    # Inspect trained CNN weights
├── .github/workflows/pages.yml # Deploy the browser demo to GitHub Pages
├── saved_models/
│   └── README.md              # Model architectures, checkpoints and labels
├── download/
│   ├── README.md              # Download instructions and data format
│   ├── categories.txt         # All available Quick, Draw! categories
│   └── download_data.py       # Download and rasterize original strokes
├── assets/
│   └── demo.gif               # Recording of the drawing demo
└── web_interface/
    ├── index.html             # Canvas and prediction layout
    ├── style.css              # Browser interface styling
    ├── script.js              # Drawing, preprocessing and UI updates
    ├── inference-worker.js    # Runs CNN inference in a worker
    ├── model.js               # Worker communication and prediction API
    ├── model.json             # Exported architecture and category mapping
    ├── weights.bin            # Exported CNN parameters
    ├── export_model.py        # Convert a Keras checkpoint for the browser
    └── vendor/
        ├── README.md          # TensorFlow.js version and attribution
        ├── LICENSE            # TensorFlow.js license
        ├── tf-core.min.js     # TensorFlow.js inference runtime
        ├── tf-backend-cpu.min.js # CPU inference backend
        ├── tf-backend-wasm.min.js # WebAssembly inference backend
        ├── tfjs-backend-wasm.wasm # WebAssembly runtime
        ├── tfjs-backend-wasm-simd.wasm # SIMD runtime
        └── tfjs-backend-wasm-threaded-simd.wasm # Threaded SIMD runtime
```

Data source and attribution: [Google Creative Lab — Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset).
