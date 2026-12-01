# Brain Tumor Detection

A deep-learning project that classifies brain MRI images into four categories:
glioma, meningioma, no tumor, and pituitary tumor. It includes a Streamlit
interface for trying the included CNN and MobileNetV2 models, plus scripts for
training and evaluation.

> **Disclaimer:** This project is for educational and research purposes only.
> It is not a medical device and must not be used to diagnose or guide treatment.

## Run the application

Use Python 3.10 or 3.11, then install the dependencies and start Streamlit:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Upload a `.jpg`, `.jpeg`, or `.png` MRI image and select a model. The saved
models are in `models/`; run Streamlit from the project root so their relative
paths resolve.

## Models

| Model | Saved file |
| --- | --- |
| Original CNN | `models/brain_tumor_model.keras` |
| Improved CNN | `models/brain_tumor_improved.keras` |
| MobileNetV2 | `models/brain_tumor_mobilenet.keras` |

The app currently offers the Original CNN and MobileNetV2 models.

## Training and evaluation

The MRI dataset is not included in this repository. Place it under `dataset/`
with this class-folder layout:

```text
dataset/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

Training scripts use the `Training` split; evaluation scripts may also require
the `Testing` split. Run commands from the project root:

```bash
python train.py
python train_improved.py
python train_mobilenet.py
```

Training outputs and evaluation plots are saved under `models/`.
