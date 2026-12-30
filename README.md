# OCT-Rescue

Deep learning for retinal OCT image classification and anomaly detection on the Noor Eye Hospital dataset (CNV, DRUSEN, NORMAL).

This is an educational project, not a medical diagnosis tool.

**Live demo:** https://zouhair-elalaoui.github.io/oct-rescue-retinal-ai/demo/

The project compares models of increasing complexity:

- two baselines: **softmax regression** and **k-nearest neighbours (kNN)** on raw pixels,
- a **SmallCNN** trained from scratch (4 convolutional blocks, 97,539 parameters),
- a **ResNet18** fine-tuned from ImageNet weights,
- a **convolutional autoencoder** trained on normal images only (anomaly detection),
- **Grad-CAM** to interpret the ResNet18 predictions,
- a **web demo** that runs entirely in the browser.

## Demo

The demo is a static page hosted on GitHub Pages: the models (ONNX) run in your browser with onnxruntime-web, nothing is uploaded to a server.

Open https://zouhair-elalaoui.github.io/oct-rescue-retinal-ai/demo/, load an OCT image (or use an example) to get the predicted class and the Grad-CAM. The *Résultats* and *Modèles* pages show the test results and a sheet for each model.

To run it locally (the page must be served over HTTP, opening the file directly does not work):

```bash
cd demo
python -m http.server 8000
```

Then open http://localhost:8000.

## Dataset

Noor Eye Hospital OCT images, 3 classes: `CNV`, `DRUSEN`, `NORMAL`.
The dataset is not included in this repository. Download it and place it in `data/Noor/` (one folder per class, one sub-folder per patient) **before running any notebook**: notebook 01 reads the images from there.
Link: https://data.mendeley.com/datasets/8kt969dhx6/2

## Method

- Cleaning: unreadable images, label conflicts and exact duplicates (MD5) removed; near-duplicates detected with perceptual hashing (pHash).
- Split: **by patient**, 70 / 15 / 15 (334 / 50 / 51 patients), so no patient appears in two sets.
- Class balance: the training set is balanced by undersampling (3,577 images per class); no class weights.
- Hyperparameters and model selection use the **validation set only**; the test set is evaluated once per final model.
- Tuning at 128 px, final training at 224 px.
- Metrics are reported per image and per patient (mean probability over a patient's slices, bootstrap 95 % confidence interval over the 51 test patients).

## Results

Test set: 51 patients, 2,451 images, read once per final model.
Patient-level scores average the probabilities of all slices of a patient; the confidence interval (95 %) is a bootstrap over the 51 patients.

| Model | Macro-F1 (image) | AUC (image) | Accuracy (patient) | 95 % CI |
|---|---|---|---|---|
| Softmax regression | 0.409 | 0.599 | 0.431 | 0.29 – 0.57 |
| kNN | 0.402 | 0.587 | 0.549 | 0.41 – 0.69 |
| SmallCNN | 0.636 | 0.795 | **0.784** | 0.67 – 0.88 |
| ResNet18 | **0.664** | **0.822** | **0.784** | 0.67 – 0.88 |

Patients correctly classified, by class:

| Model | CNV (19) | DRUSEN (17) | NORMAL (15) |
|---|---|---|---|
| Softmax regression | 13 | 4 | 5 |
| kNN | 12 | 6 | 10 |
| SmallCNN | 17 | 13 | 10 |
| ResNet18 | 14 | 11 | 15 |

- The baselines are clearly below the deep models.
- ResNet18 is better per image (macro-F1 0.664 vs 0.636, AUC 0.822 vs 0.795); per patient, ResNet18 and SmallCNN are tied (78.4 % each, overlapping confidence intervals, only 51 test patients).
- DRUSEN is the hardest class for every model.
- The autoencoder detects anomalies poorly (AUC 0.62 per image, 0.72 per patient): fairly good on CNV, not on DRUSEN.

Notebook `07_comparaison_modeles` produces the full colored tables and ROC curves.

## Notebooks

Run them from the `notebooks/` folder, in this order:

| Notebook | Content |
|---|---|
| `01_data_pipeline_split` | Data scan, EDA, cleaning, patient-level split, manifests |
| `02_softmax_regression` | Softmax regression baseline (single configuration) |
| `03_knn` | kNN baseline (single configuration) |
| `04A_smallcnn_optimisation` | SmallCNN hyperparameter search (validation) |
| `04B_smallcnn_final` | SmallCNN final training and test evaluation |
| `05A_resnet18_noor_optimise` | ResNet18 hyperparameter search (validation) |
| `05B_final_resnet18` | ResNet18 final training and test evaluation |
| `05C_gradcam_final` | Grad-CAM on the final ResNet18 |
| `06A_autoencodeur_optimisation` | Autoencoder hyperparameter search (validation) |
| `06B_autoencodeur_final` | Autoencoder final training, threshold and test evaluation |
| `07_comparaison_modeles` | Colored comparison tables, accuracy with confidence intervals, ROC curves |

Notebook 07 only reads the results saved by the previous notebooks: it does not retrain anything.

**Re-running.** The `outputs/` folder already contains the results of our run. The final notebooks refuse to read the test set twice (`assert` on `test_metrics.json`), and 04B / 06B skip training if the model file exists. To re-run a model from scratch, delete its folder under `outputs/` first. Keep `outputs/data_noor/` unless you also re-run notebook 01.

## Installation

We worked with [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv venv --python 3.12
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

(`pip install -r requirements.txt` works too.) For GPU training, install PyTorch with CUDA first, following https://pytorch.org/get-started/locally/. A GPU is recommended for notebooks 04 to 06.

Once installed, put the dataset in `data/Noor/`, start Jupyter from the `notebooks/` folder and run the notebooks **in the order of the table above** (01, 02, 03, 04A, 04B, 05A, 05B, 05C, 06A, 06B, 07): each one reads the files produced by the previous ones.

```bash
cd notebooks
uv run jupyter notebook
```

## Project structure

```
data/Noor/            raw images (not versioned)
notebooks/            notebooks listed above
demo/                 static web demo (index.html, ONNX models, images)
outputs/data_noor/    manifests and preprocessing config (from notebook 01)
outputs/softmax/      softmax regression results
outputs/knn/          kNN results
outputs/smallcnn/     SmallCNN results (optimisation/ and final/)
outputs/resnet/       ResNet18 results and Grad-CAM
outputs/autoencoder/  autoencoder results
outputs/comparaison/  comparison tables and figures (notebook 07)
requirements.txt
```

## Limitations

- The test set has only 51 patients, so confidence intervals are wide.
- One dataset from one hospital: generalisation to other devices or centres is not evaluated.

## Project Team

Developed as an academic Big Data and Artificial Intelligence project at the **National School of Applied Sciences of Tetouan (ENSA Tetouan), Morocco**.

**Team members**

- EL ALAOUI SALEH Zouhair
- BEN SALAH Aya
- PROBI Nouhaila
- HABIBI Rania

**Supervisor:** Pr. BELCAID Anass

**Academic year:** 2026–2027

## Full Project Report

For the complete academic report, including the methodology, implementation details and extended evaluation, see:

[Read the full project report (PDF)](report/report.pdf)
