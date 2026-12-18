from pathlib import Path
import json

from tensorflow.keras.models import load_model
from drawing_ui import create_drawing_app, APP_CSS


root = Path(__file__).resolve().parent
model = load_model(root / "saved_models/best.keras", compile=False)
labels = json.loads((root / "saved_models/best.labels.json").read_text())
app = create_drawing_app(model, labels)
app.launch(height=900, footer_links=[], css=APP_CSS)
