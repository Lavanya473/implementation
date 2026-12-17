# CSG Skin Lesion Analysis – working prototype

Streamlit app for the **Concept-Spatial Grounding (CSG)** model (DINOv2 + Bio_ClinicalBERT + trained grounding heads).
It runs on **any Windows / macOS / Linux laptop, with or without a GPU**.

> Research prototype – not a medical diagnostic tool.

## What the app does

| Tab | What you get |
|---|---|
| 🩺 **Lesion analysis** | Upload a dermoscopic image (or pick a test sample) → predicted lesion region, border & interior maps, heat maps for 7 dermoscopic concepts, grounding of any free-text query, the closest matching finding descriptions and the most similar test-set cases. Samples also show Dice against the ground-truth mask. |
| 🔎 **Text → image search** | Type a description → the best-matching images out of the 1,600 test images. |
| 📊 **Model results** | Test metrics, comparison with the CLIP baselines, training curves and all figures from the training run. |
| ℹ️ **About** | Architecture diagram, method summary, limitations. |

## How to run it

**Requirement:** Python **3.10 – 3.13** ([python.org](https://www.python.org/downloads/); on Windows tick *“Add python.exe to PATH”*).
The first run needs internet to install packages (~1–2 GB, a few minutes). After that the app runs offline.

### Windows
Double-click **`run_app.bat`**. The first time it creates a virtual environment in `.venv` and installs everything; after that it starts straight away. Your browser opens at <http://localhost:8501>. Close the black window to stop the app.

### macOS / Linux
```bash
cd implementation
./run_app.sh
```

### Manual (any OS)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Choosing a model and device (left sidebar)

**Model**
* **Full model (offline, 784 MB)** – `models/csg_v3_final.pt`. Contains the DINOv2 and Bio_ClinicalBERT backbones as well as the trained heads, so it **needs no internet at all**.
* **Slim model (4 MB)** – `models/csg_v3_final_slim.pt`. Contains only the trained CSG heads. The public backbones (~780 MB) are downloaded from Hugging Face the first time, then cached. Use it when you want to share a small folder (you can delete the full model to save space).

Both give **identical predictions**. This was verified in testing.

**Run on**
* **CPU** – works on every laptop, about 0.4–1 s per image. 4 GB of free RAM is enough.
* **GPU (CUDA)** – listed automatically if an NVIDIA GPU and the CUDA build of PyTorch are present.
  On Windows, `pip install torch` installs the CPU version; to use an NVIDIA GPU run **`install_gpu_windows.bat`** once (after `run_app.bat`).
* **Apple GPU (MPS)** – listed automatically on Apple-silicon Macs.

## Folder contents

```
implementation/
├── app.py                    Streamlit interface
├── csg_model.py              model definition + loading (reproduces the training notebook exactly)
├── requirements.txt
├── run_app.bat / run_app.sh  one-click launchers
├── install_gpu_windows.bat   optional NVIDIA GPU support on Windows
├── models/
│   ├── csg_v3_final.pt       full model (offline)
│   └── csg_v3_final_slim.pt  slim model
├── assets/
│   ├── bio_clinicalbert/vocab.txt   tokenizer vocabulary (needed for offline use)
│   └── architecture.png
├── gallery/                  1,600 test-set thumbnails, captions, precomputed embeddings, 16 samples with masks
├── results/                  figures from the training run
└── .streamlit/config.toml
```

## Sharing the folder
Zip the whole `implementation` folder (without `.venv` if it exists) and send it. On the other laptop, unzip and run `run_app.bat` / `run_app.sh`.
To make the zip small (~25 MB), delete `models/csg_v3_final.pt` and use the **Slim model**. The receiving laptop then needs internet once.

## Troubleshooting
* **`python` not found** – reinstall Python and tick *Add to PATH*, or use the `py` launcher: `py -m venv .venv`.
* **Port already in use** – `streamlit run app.py --server.port 8502`.
* **Slim model fails to load** – it needs internet the first time; switch to the Full model to work offline.
* **Re-install packages** – delete the `.venv` folder and run the launcher again.

## Verification
The loader was checked against the outputs of the Colab training run. Text and image embeddings match with cosine similarity 1.000, and the reported metrics (text→image R@10 = 18.9 %, lesion Dice = 0.825) come from that run.
