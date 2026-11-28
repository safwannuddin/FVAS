# FVAS

Facial Visibility Assessment System

A deep learning image classifier for airport e-gates. It looks at a face image and reports what is blocking the face (`glasses`, `hand`, `mask`, `other`, `sunglasses`, or `none`), so the gate can tell the passenger what to remove.

## Project structure

```
FVAS/
├── FVAS_Face_Obstruction_Detection.ipynb   # the full project, in order: EDA → cleaning → models → evaluation
├── NOTEBOOK_GUIDE.md                       # section-by-section explanation of the notebook
├── data_split.csv                          # train / validation / test assignment of every image
├── figures/                                # charts used in the report
├── models/                                 # training logs (+ saved best model)
├── requirements.txt
└── data/                                   # dataset (not in git) - one folder per class
```

## Dataset

Face Obstructions (Kaggle, janwidziski): 19,163 images in 6 classes. Download it and put the class folders inside `data/`.

## Setup

```bash
conda create -n fvas python=3.11 -y
conda activate fvas
pip install -r requirements.txt
python -m ipykernel install --user --name fvas --display-name "Python (fvas)"
jupyter notebook
```

Open the notebook, pick the **Python (fvas)** kernel, and run all cells.
