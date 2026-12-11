# Disaster-image model workflow

This workspace connects an image classifier to DisasterSense's image-report route. You have **two options**: (A) use a ready-made Kaggle **model** via download, or (B) **train** your own from an image-folder dataset.

---

## Option A — Use the pre-trained Kaggle model (`raxitgupta/disaster-models`)

`kagglehub.model_download(...)` downloads a **pre-trained model (a checkpoint)** — this is **inference, not training**, and it is **not** a dataset. Steps (run locally; needs your Kaggle credentials):

```bash
python -m pip install -r ml/requirements.txt

# 1) Download AND inspect the model (reports format, architecture, class count)
python ml/download_model.py
```

The inspector prints each file and, for a `.pt`, whether it's **TorchScript** / **state_dict** / **full module**, plus the inferred number of output classes. Then serve it:

```bash
# 2) Serve it. Provide class names IN THE SAME ORDER the model was trained on.
export DISASTERSENSE_EXTERNAL_MODEL="/path/from/step1/model.pt"
export DISASTERSENSE_MODEL_CLASSES="flood,earthquake,cyclone,wildfire"   # edit to match the model
# export DISASTERSENSE_MODEL_ARCH="resnet"   # only if the inspector couldn't infer it
export DISASTERSENSE_VISION_API_KEY="a-long-private-secret"
python -m uvicorn ml.inference_api:app --host 127.0.0.1 --port 8001

# 3) Point Next.js at it (server-side env), then restart the web app:
#    DISASTERSENSE_VISION_URL=http://127.0.0.1:8001
#    DISASTERSENSE_VISION_API_KEY=<same secret>
```

Notes & honesty:
- The loader (`ml/external_model.py`) handles **TorchScript**, **state_dict** (rebuilds an EfficientNet/ResNet/MobileNet/DenseNet/VGG backbone), and **pickled nn.Module**.
- **Class names are mandatory** and must match the model's training order — the tool never invents them. If the download ships a `classes.json`, it's used automatically.
- If the state_dict doesn't match the guessed backbone, set `DISASTERSENSE_MODEL_ARCH`.
- Check `GET /health` → `model_loaded: true` before relying on it.

---

## Option B — Train the Nepal flood/landslide historical model (tabular)

The Kaggle dataset `anittharu/nepal-landslide-and-flood-historical-data` is a **tabular historical incident + meteorology dataset**, not an image dataset. It should be used for the **Weather & Flood Monitor**, not added to the image classifier.

The dataset description indicates historical incident labels sourced from Nepal BIPAD records with NASA POWER-derived meteorological signals such as precipitation, soil moisture, temperature, and humidity. Because the exact downloaded files/column names can change, the workflow inspects the real schema before training.

### Download and inspect

```bash
python -m pip install -r ml/requirements.txt
python ml/download_nepal_historical_dataset.py
```

The script prints the downloaded file paths, CSV columns, likely target labels, and candidate numeric features. It uses this exact KaggleHub call internally:

```python
import kagglehub
path = kagglehub.dataset_download("anittharu/nepal-landslide-and-flood-historical-data")
print("Path to dataset files:", path)
```

### Train only after inspecting the actual target column

```bash
python ml/train_nepal_hazard_model.py \
  --data-dir data/kaggle/nepal-landslide-flood-historical \
  --target event_type \
  --output-dir models/nepal-hazard-model
```

Replace `event_type` with the target column printed by the inspect script if needed. The trainer:

- accepts the real numerical meteorology/hydrology columns found in the downloaded table;
- removes likely ID/incident/damage leakage columns;
- trains a class-balanced `RandomForestClassifier` baseline;
- creates a stratified held-out test split and writes actual precision, recall, macro F1, accuracy, class report, and confusion matrix;
- saves `nepal_hazard_pipeline.joblib`, `hazard_model_metadata.json`, and `evaluation.json`.

> Important: if the data contains only historical flood and landslide incident rows, the model can classify **hazard type among those incidents**, but it cannot claim a general `no hazard` or flood-occurrence probability. The trainer detects and prints this limitation. For early-warning occurrence prediction, add verified non-event/control periods plus time/geographic holdout validation.

### Serve and connect the tabular model

```bash
export DISASTERSENSE_HAZARD_MODEL_PATH="$PWD/models/nepal-hazard-model/nepal_hazard_pipeline.joblib"
export DISASTERSENSE_HAZARD_API_KEY="generate-a-long-private-secret"
python -m uvicorn ml.nepal_hazard_inference_api:app --host 127.0.0.1 --port 8002
```

Then configure the Next.js server (never expose these as `NEXT_PUBLIC_*` values):

```env
DISASTERSENSE_HAZARD_MODEL_URL=http://127.0.0.1:8002
DISASTERSENSE_HAZARD_API_KEY=the-same-private-secret
```

The Weather & Flood Monitor will show the model status, the actual exported feature schema, and class probabilities only when this trained service reports `model_loaded: true`.

## Option C — Train your own image classifier (folder-driven)

Below is the training pipeline. **Classes are discovered from your dataset's subfolders**, so you can train on any categories you want.

### Important: one dataset ≠ all categories

The Kaggle dataset `sarthaktandulje/disaster-damage-5class` contains only **six** classes: `Fire`, `Smoke (Only)`, `Flood`, `Landslide`, `Earthquake`, `Normal`. A model trained only on it can predict only those six. It **cannot** detect tsunami, volcano, cyclone, hailstorm, dust storm, fog, lightning, cold wave, etc., because that dataset has no images of them.

To cover the full climate/disaster taxonomy (heavy rainfall, flood, flash flood, cyclone, thunderstorm, cloudburst, landslide, avalanche, extreme heat, extreme cold, drought, wildfire/forest fire, fire, smoke, dense fog, hailstorm, strong winds, storm surge, tsunami, earthquake, volcanic eruption, lightning, dust/sandstorm), create **one image folder per category** and put labeled images in each. Combine this Kaggle dataset with additional datasets for the remaining categories. The pipeline trains on whatever class folders it finds — no code change needed.

Recommended layout:

```
data/disasters/
  flood/            *.jpg
  earthquake/       *.jpg
  cyclone/          *.jpg
  wildfire/         *.jpg        # mapped to forest_fire
  tsunami/          *.jpg
  dust_storm/       *.jpg
  normal/           *.jpg        # mapped to non_disaster
  ...
```

Folder names are normalized to the app's canonical categories (for example `Smoke (Only)`→`smoke`, `Wildfire`→`forest_fire`, `Sandstorm`→`dust_storm`, `Normal`→`non_disaster`). Unrecognized folder names are still trained as their own class. The training task is image classification only; it does **not** provide severity, location, casualty, bounding-box, or segmentation labels.

> Check the dataset's current Kaggle terms/license and cite/credit its author before using or redistributing it. The publisher describes it as intended for research and education. Do not commit the downloaded dataset, Kaggle credentials, or trained checkpoints into this repository.

## 1. Create an isolated Python environment

From the repository root:

```bash
python -m venv .venv-vision
# Linux/macOS
source .venv-vision/bin/activate
# Windows PowerShell: .venv-vision\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r ml/requirements.txt
```

For GPU training, install the PyTorch/torchvision wheels that match the host's CUDA version from the official PyTorch installation selector, then install the remaining requirements. CPU training works but can be slow.

## 2. Download the Kaggle dataset with KaggleHub

Configure KaggleHub using your own Kaggle login/token. Prefer a local environment variable or the documented KaggleHub credential file; **never put the token in this repository or a browser-facing variable**.

```bash
python ml/download_dataset.py --output-dir data/kaggle/disaster-damage-5class
```

This uses the KaggleHub dataset handle and prints the downloaded path and detected class counts. It indexes labeled images inside class-named folders and skips unrecognized paths instead of guessing labels. If the Kaggle archive's folder structure differs, inspect it and pass the directory containing the six class folders to `--data-dir` in the training command.

The same download can be made in a Python notebook with:

```python
import kagglehub
path = kagglehub.dataset_download("sarthaktandulje/disaster-damage-5class")
print("Path to dataset files:", path)
```

## 3. Train and evaluate

```bash
# Point --data-dir at the folder that contains your per-category subfolders.
python ml/train.py \
  --data-dir data/disasters \
  --output-dir models/disaster-classifier \
  --epochs 15 \
  --batch-size 32 \
  --pretrained
```

Remove `--pretrained` to train without ImageNet initialization (the default). `--pretrained` may download ImageNet weights from torchvision. Choose `--device cpu`, `--device cuda`, or `--device auto`.

The script:

- verifies readable images and maps supported folder-label variants;
- makes a reproducible stratified 70/15/15 train/validation/test split;
- augments training images, uses class-weighted loss, and trains EfficientNet-B0;
- selects the checkpoint by **validation macro recall**, with macro F1 as the tie-breaker, and uses early stopping;
- evaluates the selected checkpoint once on the held-out test split;
- saves `best.pt` and the actual run's `evaluation.json` under the output directory.

The Python indexer/split unit tests can be run without the ML dependencies:

```bash
python -m unittest ml.tests.test_dataset_index
```

Do not use demo experiment records in the web app as a substitute for the model's `evaluation.json`. No Kaggle data, training run, or result is bundled by default, so no test metrics are claimed here.

## 4. Start the inference service

From the repository root, with the trained file available:

```bash
export DISASTERSENSE_MODEL_PATH="$PWD/models/disaster-classifier/best.pt"
export DISASTERSENSE_VISION_API_KEY="generate-a-long-private-shared-secret"
python -m uvicorn ml.inference_api:app --host 127.0.0.1 --port 8001
```

Check that it reports `model_loaded: true`:

```bash
curl -H "x-api-key: $DISASTERSENSE_VISION_API_KEY" http://127.0.0.1:8001/health
```

The service exposes:

- `GET /health` — model loaded state, version, architecture, and class order.
- `POST /predict` — accepts one image using the multipart form field `file` and returns class scores.

By default bind to localhost. In production, place the service behind a private network/proxy, configure a long random shared API key, and add appropriate authentication, request limits, logging, and model monitoring.

## 5. Connect Next.js to the model service

Add these **server-side** variables to the Next.js runtime environment (not `NEXT_PUBLIC_*`):

```env
DISASTERSENSE_VISION_URL=http://127.0.0.1:8001
DISASTERSENSE_VISION_API_KEY=the-same-private-shared-secret
```

If Next.js and FastAPI run in separate containers, use the private service DNS name instead of `127.0.0.1`. Restart the Next.js server after changing environment variables. The **Submit Report** page polls `/api/vision/status` and shows whether a checkpoint is actually loaded.

When connected, uploading an image—or a video with a browser-generated poster frame—runs the trained six-class image classifier. The result, class score vector, model version, media, post, and any eligible event/alert changes are stored in PostgreSQL. When the model service is missing or unavailable, the report is still saved and the UI clearly reports that only the text/filename fallback ran.

## Label mapping and limits

Folder names normalize to app categories. Examples:

| Folder name (any case/spacing) | App disaster type |
|---|---|
| Fire | `fire` |
| Smoke (Only) | `smoke` |
| Flood / Floods | `flood` |
| Flash Flood | `flash_flood` |
| Heavy Rainfall / Rain | `heavy_rainfall` |
| Cyclone / Hurricane / Typhoon | `cyclone` |
| Thunderstorm / Storm | `thunderstorm` |
| Cloudburst | `cloudburst` |
| Landslide / Mudslide | `landslide` |
| Avalanche | `avalanche` |
| Extreme Heat / Heatwave | `extreme_heat` |
| Extreme Cold / Cold Wave | `extreme_cold` |
| Drought | `drought` |
| Wildfire / Forest Fire / Bushfire | `forest_fire` |
| Dense Fog / Fog | `dense_fog` |
| Hailstorm / Hail | `hailstorm` |
| Strong Winds / Gale | `strong_winds` |
| Storm Surge | `storm_surge` |
| Tsunami | `tsunami` |
| Earthquake / Quake | `earthquake` |
| Volcanic Eruption / Volcano | `volcanic_eruption` |
| Lightning | `lightning` |
| Dust Storm / Sandstorm | `dust_storm` |
| Normal / Non-Disaster | `non_disaster` |

Any folder name not in this table is trained as its own class and shown in the app as a generic emergency category. The model's output score is a softmax score, **not a calibrated probability or confirmation**. Image categories do not encode severity; the training script does not produce a severity model. The classifier cannot locate a scene, estimate affected people, detect emergency intent, provide object boxes, or verify source authenticity. Human review and independent official confirmation remain essential.

## Files

- `ml/download_dataset.py` — KaggleHub download helper and class counts.
- `ml/dataset_index.py` — class-label normalization, folder scan, stratified splits.
- `ml/model.py` — shared EfficientNet-B0 architecture and normalization constants.
- `ml/train.py` — training, validation, held-out test evaluation and checkpoint export.
- `ml/inference_api.py` — optional private FastAPI checkpoint-serving process.
- `ml/tests/test_dataset_index.py` — dependency-light dataset/index tests.
