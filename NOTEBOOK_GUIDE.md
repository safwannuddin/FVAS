# Notebook Guide: FVAS Face Obstruction Detection

This guide explains `FVAS_Face_Obstruction_Detection.ipynb` section by section: what each part does, which functions are used, how they work, and what the results mean for the report. Numbers quoted here come from the notebook run on the full dataset.

---

## How to run it on your laptop (Windows + Anaconda)

Open **Anaconda Prompt** (or Git Bash), then run:

```bash
cd Downloads/msc/deep_learning/Course_work/FVAS
conda create -n fvas python=3.11 -y
conda activate fvas
pip install -r requirements.txt
python -m ipykernel install --user --name fvas --display-name "Python (fvas)"
jupyter notebook
```

In the browser, open `FVAS_Face_Obstruction_Detection.ipynb`, choose the kernel **Python (fvas)**, and run the cells from top to bottom (`Kernel → Restart & Run All`).

- The dataset must be in `data/<class>/` (glasses, hand, mask, none, other, sunglasses), which is already the case on your laptop. `data/` is in `.gitignore`, so the images are never pushed to GitHub.
- There's no GPU, so training runs on the CPU. On a normal laptop expect roughly 2–4 minutes per epoch for each model.
- Charts are saved into `figures/` (use them in the report). Models and training logs are saved into `models/`.

---

## Section 1: Setup

**What it does:** imports the libraries, fixes random seeds, creates the folders, and reads the class names.

| Library | Used for |
|---|---|
| `os`, `random` | file paths, listing folders, seeds |
| `numpy`, `pandas` | arrays and the image table (DataFrame) |
| `matplotlib`, `seaborn` | all charts |
| `PIL` (Pillow) | opening images, reading size/mode, resizing |
| `hashlib` | MD5 hash of each file, to find exact duplicates |
| `imagehash` | perceptual hash (pHash), to find near-duplicates |
| `tensorflow` / `keras` | building and training the CNNs |
| `sklearn` | stratified group split, class weights, metrics |

- `SEED = 42` is set for `random`, `numpy` and `tensorflow` so the split and the training are repeatable.
- `CLASS_NAMES = sorted(os.listdir(DATA_DIR))` gives `['glasses', 'hand', 'mask', 'none', 'other', 'sunglasses']`. Their position in this list becomes the label number (0–5).
- `save_fig(name)` saves every chart to `figures/` at 200 dpi, ready for the report.

---

## Section 2: Data Understanding (EDA)

### 2.1 DataFrame of images
A loop over every class folder builds a table with one row per image: `filepath`, `filename`, `label`.
- **Fix recorded in the notebook:** `os.listdir()` returns files in a different order on Windows and Linux, so the table is sorted. Without that, the random split would give different images on different machines.
- Check: all 19,163 file names are unique, as the brief says.

### 2.2 Class distribution
`value_counts()` counts the images per class.

| class | images | % |
|---|---|---|
| none | 8,555 | 44.6 |
| mask | 6,148 | 32.1 |
| sunglasses | 1,677 | 8.8 |
| hand | 989 | 5.2 |
| other | 985 | 5.1 |
| glasses | 809 | 4.2 |

- Imbalance ratio 10.6 : 1 (none vs glasses). `none` + `mask` = 76.7% of the data.
- **Report point:** a model that always answers "none" would be about 45% accurate. That's why accuracy alone is misleading and macro-F1 is used later.

### 2.3 File formats
The extension is taken from the file name and compared with `crosstab`.
- `none` is mostly PNG (5,614 of 8,555); the other classes are mostly JPEG.
- **Report point (shortcut risk):** JPEG compression leaves block artefacts and PNG doesn't, so a CNN could learn "no artefacts → none". This is fixed later with JPEG augmentation.

### 2.4 Image properties
`Image.open()` reads only the image **header** (it doesn't decode the pixels), so getting the width, height, mode and format of 19,163 images takes under a second. `os.path.getsize` gives the file size.
- 1,557 files named `.jpg` are really PNG, and 2 are GIF, so **the extension can't be trusted**. PIL reads the real format from the file content, so this causes no errors.
- Colour modes: 19,144 RGB, 13 RGBA, 4 P (palette), 2 L (grayscale). All are converted to RGB later.

### 2.5 Descriptive statistics
`describe()` plus median, mode and variance for width, height, aspect ratio, pixels and file size.
- Width ranges from 51 to 4,912 px (mean 362, median 180, mode 1024). There are 2,433 different image sizes.
- **Key finding:** size depends on the class. `mask` images are big (median width 838 px; 3,002 of the 3,007 1024×1024 images are masks), while `none` images are small (median 111 px, max 960).
- **Report point:** after resizing, small `none` images look blurry and big `mask` images look sharp, so the model could learn "blurry = none". This is called **shortcut learning**. A real e-gate camera gives every passenger the same image quality, so the model must not rely on it. It's handled with resolution augmentation (4.5) and checked with a robustness test (Section 6).

### 2.6 Charts (saved in `figures/`)
- `hist_width_height_filesize.png`: histograms (log scale, because of the long tail of huge images)
- `boxplot_size_by_class.png`: width and file size per class (shows the size–class link)
- `scatter_width_height.png`: width vs height coloured by class (none = small square cluster; mask = spread upwards)
- 81.2% of images are square.

### 2.7 Sample images (`sample_images_per_class.png`)
Six random images per class. What they show:
- Classes come from **different sources**: `none` = tight low-res face crops; `mask` = portraits with **digitally added** masks; the rest = mixed web photos.
- **Label noise:** a person wearing glasses inside `none`, a flower bouquet inside `hand`, a cloth-covered face inside `hand`.
- A cartoon in `glasses`, and some grayscale photos.

### 2.8 Brightness, contrast, saturation
Each image is decoded as a 64×64 thumbnail, and the mean pixel value (brightness), standard deviation (contrast) and HSV saturation are computed.
- Brightness and contrast are similar for all classes, so lighting is **not** a shortcut.
- `none` has higher saturation (≈100 vs 75–80) because tight face crops are mostly skin.
- A few hundred grayscale-looking images are spread over all classes. They're kept, because an e-gate camera can produce poor colour too.

---

## Section 3: Data Quality Verification

| Check | How | Result | Action |
|---|---|---|---|
| Corrupt files | `Image.verify()` + `Image.load()` in try/except | 0 | none |
| Wrong extension | header format vs extension | 1,559 | ignore; PIL reads the real format |
| Non-RGB mode | `im.mode` | 19 | convert to RGB when loading |
| Tiny images | shortest side < 64 px | 31 | remove |
| Extreme aspect ratio | < 0.5 or > 2.0 | 12 | keep (looked at them: valid content) |
| Exact copies in one class | MD5 of the file bytes | 289 extra copies | keep one |
| Same image in two classes | MD5 + pHash groups | 1,218 images | remove all copies |
| Near-duplicates in one class | pHash distance ≤ 4 | 3,501 images | keep, but keep each group in one split |

### How the duplicate checks work
- **MD5** (`hashlib.md5`) turns the file bytes into a 32-character code. Identical files get identical codes.
- **pHash** (`imagehash.phash`) shrinks the image, applies a DCT (the frequency transform JPEG also uses), and keeps 64 bits describing the overall structure. Similar-looking images get similar bits even after resizing or re-saving. The difference between two hashes is the **Hamming distance**: the number of bits that differ. It's computed for all pairs with `np.bitwise_count(h[i] ^ h[j:])` (XOR then count the 1-bits).
- Threshold chosen by **looking at examples**: at distance ≤ 4 the pairs were the same photo (including the same face with a different synthetic mask), while at distance 6 they were mostly different people.
- **Union-find** joins pairs into groups (if A≈B and B≈C, then A, B and C form one group).

### The biggest finding: `hand` vs `other`
- **58% of `hand` images are byte-identical to images in `other`** (569 shared files). The shared images include real hand cases and real "other" cases (scarf, fan, plant), so their label is effectively random.
- Keeping them would (1) ask the model to learn two answers for one picture and (2) put the same picture in training as `hand` and in testing as `other`, which is data leakage.
- Decision: remove every image whose (near-)copy appears in another class.
- Business note: for the e-gate, hand and other lead to the **same instruction** ("please uncover your face"), so hand↔other confusion matters less than, say, mask→none.

---

## Section 4: Data Preparation

### 4.1 Cleaning
Applied in order: remove label-conflict groups, then images with shortest side < 64 px, then extra exact copies.
- 19,163 → **17,629 images** (1,534 removed, 8.0%).
- `hand` 989 → 409 and `other` 985 → 400 (both lose about 59%). The imbalance rises to **21 : 1**.
- Chart: `class_distribution_before_after_cleaning.png`.

### 4.2 Split: stratified and group-aware
`StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)` splits the data into 20 folds that each keep the class proportions (**stratified**) and never split a near-duplicate group (**group-aware**). Folds 0–2 → test, 3–5 → validation, 6–19 → train.
- Train 12,334 / validation 2,646 / test 2,649 (70/15/15).
- Class proportions are identical in all three splits (e.g. none 47.6–47.7%).
- Groups shared between splits: **0**, so there's no leakage.
- The split is saved to `data_split.csv`.

### 4.3 Resizing
- **Input size 128×128**: the median `none` image is about 110 px, so a bigger input would mostly upscale (blur) those images. 128 px still shows frames, masks and fingers, and it's practical on a CPU.
- `load_image()` uses `im.draft()` (fast reduced-size JPEG decoding), `.convert('RGB')`, and `.resize((128,128), BILINEAR)`.
- All 17,629 images are stored in one `uint8` array (867 MB) instead of float32 (which would be 4× bigger). Scaling to 0–1 happens inside the model.
- A sanity-check grid confirms that images and labels still match.
- `mean_image_per_class.png`: the average face of each class. `none` fills the frame (tight crops), mask/glasses/sunglasses are centred portraits, and hand/other are unstructured. This is another possible shortcut (framing), and the reason for zoom/shift augmentation.

### 4.4 Class weights
`compute_class_weight('balanced')` gives weight = n_samples / (n_classes × n_in_class): none 0.35, mask 0.49, sunglasses 1.81, glasses 3.89, hand 7.21, other 7.34. During training, the loss of each image is multiplied by its class weight, so the rare classes count as much as the big ones.

### 4.5 Augmentation (training images only)
**a) Image quality** (`quality_augment`, in the `tf.data` pipeline):
- 50%: `tf.image.random_jpeg_quality(30–95)`, which adds JPEG artefacts to every class (removes the PNG shortcut)
- 30%: shrink to 40–100% then resize back, which adds blur to every class (removes the resolution shortcut)

**b) Geometry and colour** (Keras layers inside each model, active only during `fit`): `RandomFlip('horizontal')`, `RandomRotation(0.1)`, `RandomZoom(0.15)`, `RandomTranslation(0.1, 0.1)`, `RandomBrightness(0.2)`, `RandomContrast(0.2)`.
- No vertical flip, because an upside-down face never happens at an e-gate.
- Example: `augmentation_examples.png`.

### 4.6 `tf.data` pipelines
`Dataset.from_tensor_slices((X, y))` → `shuffle` (train only) → `map(quality_augment)` (train only) → `batch(32)` → `prefetch(AUTOTUNE)`. Prefetch prepares the next batch while the current one is training. That gives 386 training steps per epoch.

---

## Section 5: Modelling

Three models, all trained on the same split, at the same input size, with the same augmentation, class weights and callbacks, so the comparison is fair. The test set is not used here.

### 5.1 Training settings and helpers
- `N_EPOCHS`, `VERBOSE`, `LEARNING_RATE` are constants at the top.
- `get_callbacks(name)` returns four Keras callbacks:
  - **EarlyStopping** stops when `val_loss` hasn't improved for *patience* epochs and restores the best weights.
  - **ReduceLROnPlateau** halves the learning rate when `val_loss` stalls, so the model takes smaller steps near a minimum.
  - **ModelCheckpoint** saves the best model to `models/<name>_best.keras`.
  - **CSVLogger** writes every epoch to `models/<name>_history.csv` (useful for the report, and it's what made the restart recovery possible).
- `plot_history()` draws the accuracy and loss curves. `val_scores()` prints validation accuracy and **macro-F1**.
- **Why macro-F1:** F1 = harmonic mean of precision and recall, computed per class and then averaged equally. A rare class like `other` counts as much as `none`, so a model can't score well by ignoring the small classes.
- Loss: `sparse_categorical_crossentropy` (labels are integers 0–5). Optimiser: **Adam**, which adapts the learning rate for each weight.

### 5.2 Model 1: Baseline CNN (from scratch)
Architecture (`keras.Sequential`):
`Input(128,128,3) → augmentation → Rescaling(1/255) → 4 × [Conv2D(3×3) → BatchNorm → ReLU → MaxPool(2×2)] with 32/64/128/256 filters → GlobalAveragePooling → Dense(256) → ReLU → Dropout(0.5) → Dense(6) → Softmax`
- 457,670 parameters (1.75 MB).
- **Conv2D** slides 3×3 filters over the image to detect patterns. **BatchNorm** normalises each layer's outputs, which makes training faster and more stable. **ReLU** keeps positive values only (non-linearity). **MaxPooling** halves the size and keeps the strongest response. **GlobalAveragePooling** averages each feature map to one number (far fewer parameters than `Flatten`). **Dropout(0.5)** randomly switches off half the neurons in training, which reduces overfitting. **Softmax** turns the outputs into class probabilities.

**Attempt 1 failed, and this is recorded in the notebook.** Early stopping stopped at epoch 7 and restored epoch 1 (val macro-F1 **0.33**).
- *Cause:* the training loss is class-weighted but the validation loss wasn't. Class weights make the model predict rare classes more, which raises the *unweighted* val loss even when the model is getting better at the task, so early stopping trusted the wrong signal.
- *Fix:* the validation set gets the same class weights as **sample weights** (`val_ds_w`), so val_loss measures the same balanced objective. Patience was also raised to 6.

**Attempt 2:** ran all 20 epochs, with the best at epoch 20. **Val accuracy 0.785, val macro-F1 0.648.**
- The validation curve jumps a lot in early epochs, which is typical for BatchNorm from scratch at lr 1e-3. Losses were still falling at epoch 20, so it's under-trained rather than overfitted. It was stopped there because of CPU time (≈3.5 min/epoch).

### 5.3 Model 2: MobileNetV2 (transfer learning)
- ImageNet-pretrained MobileNetV2 (`include_top=False`) with a new head: `GlobalAveragePooling → Dropout(0.3) → Dense(6, softmax)`. Inputs are scaled to [-1, 1] with `Rescaling(1/127.5, offset=-1)`.
- **This is still building and training a real model.** The pretrained network is downloaded as weights, all training happens in the notebook, and no prediction API is called.
- **Depthwise separable convolutions** split a normal convolution into a per-channel 3×3 filter plus a 1×1 mixing step, which is about 8–9× fewer calculations. **Inverted residual blocks** expand → filter → compress, with a shortcut connection. This makes the model small and fast, which suits an e-gate.
- **Stage 1 (frozen base, lr 1e-3):** only the head trains (7,686 weights). Best epoch 3: **val macro-F1 0.735**, already better than the 20-epoch baseline.
- **Stage 2 (fine-tuning, lr 1e-4):** the last 40 layers of the base are unfrozen (1.66 M weights), with BatchNorm kept frozen so its ImageNet statistics aren't damaged by small batches. The smaller learning rate adapts the features without wiping them out.
- **Kernel restart:** the session time limit stopped the kernel during fine-tuning. Thanks to `ModelCheckpoint` and `CSVLogger`, nothing was lost. The notebook re-ran the earlier cells, checked that the split was identical, reloaded the checkpoint, and resumed from epoch 5 (`initial_epoch=5`, `CSVLogger(append=True)`, `ModelCheckpoint(initial_value_threshold=…)` so the old best isn't overwritten by a worse one). A `NameError` (a variable from a skipped cell) is also recorded and fixed. The resume cells are wrapped in `if '...' not in globals()`, so they're skipped in a normal top-to-bottom run.
- **Final (best val_loss, fine-tuning epoch 10): val accuracy 0.929, val macro-F1 0.813.**
- Validation accuracy is often **higher** than training accuracy here. That's normal: training images are augmented and degraded and dropout is active, while validation images are clean.

### 5.4 Model 3: EfficientNetB0 (transfer learning)
- Same two-stage recipe. EfficientNet scales depth, width and resolution together (**compound scaling**) and uses MBConv blocks with **squeeze-and-excitation** (the network learns which channels matter most for each image). Keras' EfficientNet normalises the input itself and expects 0–255 pixels, so an `Identity` layer is used as "preprocessing".
- 4.06 M parameters. Stage 1 (frozen) best: **val macro-F1 0.736**. Stage 2 unfreezes the last 60 layers (from `block6b`) with lr 1e-4.
- Fine-tuning best at epoch 4, then val_loss got worse while training accuracy kept rising (0.88 → 0.95), so it **overfits sooner** than MobileNetV2 (twice the parameters, and only 280 images in the smallest class). Early stopping restored epoch 4.
- **Final: val accuracy 0.923, val macro-F1 0.802.**

### Model selection (on validation, not test)
| | val accuracy | val macro-F1 |
|---|---|---|
| Baseline CNN | 0.785 | 0.648 |
| **MobileNetV2** | **0.929** | **0.813** |
| EfficientNetB0 | 0.923 | 0.802 |

MobileNetV2 is chosen **before** looking at the test set, so the test score is an honest estimate. (Another restart side effect is recorded here: `cnn_val` came from a skipped cell, so a `NameError` appears and is fixed by recomputing it.)

---

## Section 6: Evaluation

All three models are scored **once** on the 2,649 test images.

### 6.1 Test scores
| | accuracy | macro-F1 | weighted-F1 |
|---|---|---|---|
| Baseline CNN | 0.797 | 0.670 | 0.835 |
| **MobileNetV2** | **0.935** | **0.838** | **0.943** |
| EfficientNetB0 | 0.932 | 0.833 | 0.940 |

`classification_report` gives precision (of the images predicted as class X, how many really are X), recall (of the real X images, how many were found) and F1 for each class. MobileNetV2:

| class | precision | recall | F1 |
|---|---|---|---|
| glasses | 0.766 | 0.974 | 0.857 |
| hand | 0.598 | 0.968 | 0.739 |
| mask | 0.990 | 0.939 | 0.964 |
| none | 0.997 | 0.925 | 0.960 |
| other | 0.395 | 0.850 | 0.540 |
| sunglasses | 0.971 | 0.963 | 0.967 |

- Recall is high everywhere, and **precision is low for the rare classes**. This is the effect of class weights: the model prefers to flag an obstruction rather than miss one. Because `mask` is 15× bigger than `other`, the 6% of masks predicted as `other` make up a big share of all `other` predictions.

### 6.2 Confusion matrices (`confusion_matrices.png`)
`confusion_matrix(normalize='true')`: each row is a true class and shows where its images went. The diagonal is recall. The baseline confuses none→glasses (19%) and hand→other (25%). The transfer models are 0.82–0.97 on the diagonal.

### 6.3 Size and speed
| | parameters | file size* | ms / image (CPU, batch 1) |
|---|---|---|---|
| Baseline CNN | 0.46 M | 5.6 MB | 59 |
| MobileNetV2 | 2.27 M | 23.0 MB | 69 |
| EfficientNetB0 | 4.06 M | 38.4 MB | 75 |

\*includes the optimizer state saved by `model.save()`. All three are fast enough for an e-gate. Most of the time is Keras' `predict()` overhead.

### 6.4 Per-class F1 and the e-gate view (`per_class_f1.png`)
The gate really makes one decision: **clear → open**, or **obstructed → give an instruction**.

| | gate decision accuracy | false pass (obstructed → opened) | false stop (clear → stopped) | instruction accuracy (hand = other) |
|---|---|---|---|---|
| Baseline CNN | 0.866 | 0.65% | 27.4% | 0.805 |
| **MobileNetV2** | **0.963** | **0.22%** | 7.5% | 0.936 |
| EfficientNetB0 | 0.963 | 0.43% | 7.3% | 0.934 |

- **False pass** is the security risk. MobileNetV2 lets through about 3 of 1,388 obstructed faces.
- **False stop** costs time but isn't a security risk (about 1 in 13 clear faces gets an unnecessary instruction).
- Merging hand and other barely changes accuracy, so the low F1 of `other` comes from precision, not from hand/other mix-ups.

### 6.5 Robustness test (`robustness_degraded_examples.png`)
Every test image is shrunk to 48 px, enlarged back, and saved as JPEG quality 30. This tests whether the models learned the resolution/compression shortcut found in the EDA.

| | macro-F1 clean → degraded | predictions changed | obstructed called "none": clean → degraded |
|---|---|---|---|
| Baseline CNN | 0.670 → 0.667 | 14.2% | 0.65% → 3.82% |
| MobileNetV2 | 0.838 → 0.787 | 8.4% | 0.22% → 2.23% |
| EfficientNetB0 | 0.833 → 0.783 | 7.7% | 0.43% → 2.81% |

- No collapse towards `none`, so the quality augmentation worked. But there is a drop: partly real information loss (thin frames vanish at 48 px), and partly some remaining dataset bias. **Recommendation:** check image quality at the gate and ask for a retake when the image is too blurry.

### 6.6 Grad-CAM (`gradcam_examples.png`)
**How it works:** `tf.GradientTape` records the forward pass. We take the gradient of the predicted class score with respect to an 8×8 feature map late in the network (`block_13_expand_relu`). The average gradient per channel is that channel's importance, and the weighted sum of the channels, after ReLU, gives the heatmap, which is resized to 128×128 and overlaid.
- The model looks at the right things: lenses (sunglasses), frames/nose bridge (glasses), the mask, the fingers (hand), the leaf/straw (other), and the whole face (none). This supports **trust and explainability** for border officers.

### 6.7 Error analysis (`misclassified_examples.png`)
172 of 2,649 test images are wrong. Among the 16 most confident mistakes, **most are labelling errors**: images labelled `none` that clearly show sunglasses or glasses, and images labelled `mask` that show a scarf or balaclava. So the true accuracy is higher than 93.5%. The dataset needs relabelling and multi-label support (mask + sunglasses).

### 6.8 Confidence threshold (`confidence_threshold.png`)
If the top probability is below a threshold, the gate refers the passenger to an officer instead of guessing.

| threshold | handled automatically | referred | accuracy on handled | macro-F1 on handled |
|---|---|---|---|---|
| none | 100% | 0% | 93.5% | 0.838 |
| 0.70 | 92.2% | 7.8% | **96.4%** | 0.896 |
| 0.90 | 82.4% | 17.6% | 98.1% | 0.933 |

0.70 is a sensible default. The final choice is a business decision (staff vs queues).

### 6.9 Saving the model
- `best_model.keras` (native Keras format, 23 MB), which the Flask app will load. This one is pushed to GitHub.
- **Recorded error:** saving the full model as legacy `.h5` raised `TypeError: cannot pickle 'module' object` in Keras 3 and left a broken 800-byte file. Fix: delete it and save the **architecture as JSON** (`to_json`) + **weights as HDF5** (`save_weights('best_model.weights.h5')`), the same JSON + weights approach as the week 6 tutorial. The failing line is commented out so *Run All* doesn't stop there.
- `class_names.json` stores the label order for the app.
- Check: the model rebuilt from JSON + weights gives exactly the same predictions as the `.keras` file.

### 6.10 Using the saved model like the e-gate (`egate_demo_predictions.png`)
`egate_check(image_path)`: load → resize to 128 → predict → if confidence < 0.70 then "an officer will assist you", otherwise a class-specific instruction (e.g. *"Please remove your sunglasses."*). All 6 demo images (one per class) were correct. This function is the core of the Flask app.

---

## Section 7: Summary (key points for the report)
1. Data quality was the biggest challenge: hand/other duplicates, label noise, and source/size/format shortcuts. Cleaning, group-aware splitting and quality augmentation were essential.
2. Transfer learning beats from-scratch training by a large margin (macro-F1 0.84 vs 0.67).
3. **MobileNetV2 is the best fit for an e-gate:** most accurate, half the size of EfficientNetB0, fast on a CPU, and the lowest false-pass rate (0.22%).
4. A 0.70 confidence threshold gives 96.4% accuracy on 92% of passengers.
5. Limitations: label noise, single label per image, few `hand`/`other` images, a small robustness gap, and no fairness testing (no demographic labels). Keep humans in the loop.

---

## Where each part goes in the report

| Report section | Notebook section | Figures / tables to use |
|---|---|---|
| Data Understanding | 2, 3 | `class_distribution.png`, descriptive stats table (2.5), `hist_width_height_filesize.png`, `boxplot_size_by_class.png`, `scatter_width_height.png`, `sample_images_per_class.png`, `boxplot_brightness_contrast_saturation.png`, `hand_other_duplicates.png`, data-quality table (3.6) |
| Data Preparation | 4 | `class_distribution_before_after_cleaning.png`, split table (4.2), `mean_image_per_class.png`, class-weight table (4.4), `augmentation_examples.png` |
| Modelling | 5 | architecture summaries, `baseline_cnn_attempt1_history.png` + `baseline_cnn_history.png` (failed → fixed), `mobilenetv2_history.png`, `efficientnetb0_history.png`, validation selection table |
| Evaluation | 6 | test score table, `confusion_matrices.png`, `per_class_f1.png`, size/speed table, e-gate metrics table, robustness table, `gradcam_examples.png`, `misclassified_examples.png`, `confidence_threshold.png`; model saving (6.9) |
| Deployment | 6.10, 7, 8 | `deployment_architecture.png`, `app_proceed.png`, `app_action.png`, `app_officer.png`, `app_retake.png`, `egate_demo_predictions.png`, Section 8 points |

All result tables are also saved as CSV in `models/` (`model_comparison.csv`, `egate_metrics.csv`, `per_class_f1.csv`, `confidence_threshold.csv`, plus each model's `*_history.csv`).

---

## Section 8: Flask app (deployment)

The app lives in `app/` and uses the saved `models/best_model.keras`. It's a real deployment of the model trained in the notebook: no external AI service is involved.

### How to run
```bash
conda activate fvas
python app/app.py                      # then open http://127.0.0.1:5000
python -m unittest app/test_app.py -v  # 10 tests
```

### Architecture (`figures/deployment_architecture.png`)
`camera / browser → POST /predict → 1. read image → 2. quality check → 3. preprocess → 4. MobileNetV2 → 5. decision → JSON → gate display`
- Optional **Grad-CAM** (`?explain=1`) for the officer view.
- A **monitoring log** stores prediction metadata only, never images.

### Files
| File | What it does |
|---|---|
| `predictor.py` | `EGatePredictor` class: loads the model and class names once at start-up (plus a warm-up call so the first passenger isn't slow), then `preprocess()`, `quality_check()`, `predict()`, `gradcam_overlay()` |
| `app.py` | Flask routes: `/` (web page), `/predict` (POST image → JSON), `/health` (is the model loaded?), `/stats` (monitoring summary); 10 MB upload limit; logging |
| `templates/index.html`, `static/style.css`, `static/app.js` | the web page: upload or webcam tab, "Check face" button, colour-coded result, probability bars, Grad-CAM image, quality details. Plain HTML/CSS/JS, no external libraries, so it works offline |
| `test_app.py` | 10 automated tests with Flask's test client |

### What happens in `/predict`
1. **Read the image** from the upload (form field `image`) or from the webcam (a base64 data URL in JSON). PIL reads the real format from the bytes, so a wrong extension doesn't matter (the EDA found 1,559 such files). The image stays **in memory** and is never saved to disk.
2. **Quality check** (calibrated on 800 real test images):
   - shortest side < 64 px → too small (same rule as the data cleaning)
   - **sharpness** = variance of the Laplacian (a second-derivative filter that responds to edges; blurry images have few edges, so a low variance) < 30 → too blurry. *Calibration:* threshold 30 rejects only 1.8% of normal test photos but catches 70% of very blurry ones (32 px upscaled). This follows the recommendation from the robustness test (notebook 6.5).
   - mean brightness < 25 → too dark, > 235 → too bright (no normal test image falls outside these limits)
3. **Preprocess** exactly like the notebook (`draft → RGB → 128×128 bilinear → uint8`). A test checks the result is **identical** to the notebook's `load_image()`.
4. **Predict** with `model(x, training=False)`. The response includes `latency_ms`, the time of the model call: 134–165 ms per image on the 2-core development server (the screenshots show the exact values). That's well within an e-gate's time budget, and it'll be faster on your laptop.
5. **Decision:**
   - quality failed → **retake** ("Please look at the camera again - image too blurry.")
   - confidence < 0.70 → **officer** ("Please wait - an officer will assist you."), the threshold from notebook 6.8
   - class `none` → **proceed** ("Face clear - please proceed.")
   - otherwise → **action**, with the class-specific instruction ("Please remove your sunglasses.")
6. **Log** timestamp, source, status, class, confidence, latency, blur and brightness to `app/logs/predictions.csv`. `/stats` summarises it (totals per status and class, officer referral rate, mean confidence, mean latency). This is the starting point for **monitoring**: a rising referral rate or falling confidence would signal data drift (new camera, lighting, new types of obstruction).

### Tests (all 10 pass)
`/health`, the web page, no image → 400, a non-image file → 400, tiny image → retake, dark image → retake, **preprocessing identical to the notebook**, **120 real test images (20 per class) → 91.7% correct**, webcam JSON + Grad-CAM, `/stats`.

**Bugs found while building, and fixed:**
- the test runner imported the `app` *folder* instead of `app/app.py`, so the test loads it by file path
- Flask couldn't find the templates when started from a different folder, so explicit `template_folder`/`static_folder` were added
- pandas 3 dropped the `label` column in `groupby().apply()`, so `groupby().sample()` is used instead
- the "result will appear here" placeholder never disappeared because the CSS `display:flex` overrode the HTML `hidden` attribute, so a global `[hidden] {display:none !important}` rule was added (found from the screenshots)

### Screenshots for the report
| File | Shows |
|---|---|
| `figures/app_proceed.png` | clear face → green "Face clear - please proceed" (none 98.0%) |
| `figures/app_action.png` | mask → amber "Please remove your face mask" (99.8%) + Grad-CAM on the mask |
| `figures/app_officer.png` | face partly covered by a thumb, model unsure (none 57.7%, hand 24.7%) → red "an officer will assist you" + Grad-CAM |
| `figures/app_retake.png` | very blurry photo → "Please look at the camera again - image too blurry" |
| `figures/deployment_architecture.png` | the architecture diagram above |

### Points for the Deployment section of the report
- **Deployment type:** an on-premise **edge** deployment at each gate (or one server per terminal), rather than a public cloud. Biometric images shouldn't leave the airport network (UK GDPR special-category data), and an edge setup has no internet latency. MobileNetV2 was chosen partly because it's small enough for edge hardware.
- **Why Flask:** a lightweight Python web framework, so the same TensorFlow code as the notebook runs behind a simple REST API (`/predict` returns JSON). Any client can use it: the gate's own software, a React dashboard, or the web page included here.
- **Production steps (plan, not built):** run behind a production WSGI server (e.g. `gunicorn`/`waitress`) instead of Flask's development server; package as a Docker container; HTTPS and authentication between gate and server; version the model files; roll out to one gate first (pilot), compare with officers' decisions, then expand.
- **Human in the loop:** the 0.70 threshold sends uncertain cases to an officer, and Grad-CAM lets the officer see *why* the model decided. The system advises; it never refuses entry by itself.
- **Privacy:** images processed in memory only and never stored; only metadata is logged.
- **Monitoring and maintenance:** `/stats` + the log track referral rate, confidence and latency. Collect officer corrections as new labelled data, check fairness across demographic groups, and retrain periodically (the notebook pipeline can be re-run end to end).
- **Limitations:** single label per image, label noise in the training data, and the model must be re-validated on real e-gate camera images before live use.
