# Quick Draw

A small neural network that guesses what I'm drawing in real time.

[**Try it in your browser**](https://sickboydroid.github.io/quick-draw/)

![Drawing an apple, a tree and a butterfly with live class predictions](assets/demo.gif)

I built this while learning neural networks with TensorFlow. The idea was to take a simple dense classifier beyond a training notebook and see how it behaves on actual drawings. The canvas accepts mouse and touch input and updates the five most likely classes as the sketch takes shape.

## How it works

- The input is a flattened 64 × 64 grayscale image, with white strokes on a black background.
- Drawings are cropped, centered, resized, and normalized before inference.
- The model uses three dense ReLU layers (128, 128, and 64 units), followed by 11 output logits. Softmax converts those logits into class probabilities.
- Training uses Adam, sparse categorical cross-entropy, L2 regularization, and early stopping.
- The browser demo uses the same trained weights, exported as a small binary file. Matrix multiplication, ReLU and softmax are implemented in JavaScript, so the demo runs locally in the browser without a model server.

The included trained model recognizes **apple, butterfly, car, clock, elephant, flower, guitar, octopus, sailboat, snowman, and tree**. Other objects can produce unexpected guesses, and even familiar classes can be confused when a drawing is unusual. A car being mistaken for an elephant in the recording shows there is still plenty to explore.

## Getting started

The pretrained model is included, so downloading training data is optional for inference.

```bash
git clone https://github.com/sickboydroid/quick-draw.git
cd quick-draw
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python load_saved_model.py
```

Open the local Gradio link printed in the terminal. To run the static browser demo locally instead, use `python -m http.server 8000 --directory web_interface` and open `http://localhost:8000`.

## Dataset and training

The data comes from Google's [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset). I selected 30 familiar categories and rasterized their original simplified stroke coordinates at 64 × 64. The complete subset contains 4,627,848 drawings and occupies about 19 GB as NumPy arrays.

To reproduce the dataset:

```bash
python download_data.py
```

For a smaller experiment, download a limited number of drawings for each of the 30 categories:

```bash
python download_data.py --limit 5000
```

Individual categories can also be selected with `--classes`, for example `--classes apple butterfly tree`. The script writes one `.npy` file per category to `Data/`. See [the data format and category counts](Data/README.md).

Open `guess_me.ipynb` for the training experiment. It samples from the available data and selects the 11 target categories. The notebook saves the model and matching JSON class labels when training finishes. To export your own trained model to the web demo, run:

```bash
python export_model.py --model model_11_final.keras --labels model_11_final.labels.json
```

## Project structure

```text
quick-draw/
├── guess_me.ipynb         # Training and evaluation
├── data_loader.py         # Memory-efficient sampling and normalization
├── download_data.py       # Download and rasterize original stroke data
├── drawing_ui.py          # Gradio drawing interface
├── load_saved_model.py    # Run the included trained model
├── export_model.py        # Export model weights for browser inference
├── saved_models/          # Pretrained model and its label mapping
├── web_interface/         # Static browser implementation
└── assets/                # Demo recording
```

Data source and attribution: [Google Creative Lab — Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset).
