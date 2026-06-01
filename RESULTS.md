# Training Results

This project was trained and evaluated on the Kaggle ASL Alphabet dataset downloaded with `download_dataset.py`.

## Full Landmark Extraction

- Source images processed: 87,000
- Saved landmark rows: 66,272
- Feature columns: 63 landmark values plus `label`
- Feature normalization: wrist-relative coordinates divided by estimated palm scale
- `NOTHING` was excluded from model training because only 2 images produced detectable hand landmarks.
- The live app handles no-hand frames separately by showing `No hand detected`.

## Full Model Evaluation

- Train/validation/test split: 70% / 15% / 15%, stratified, `random_state=42`
- Trainable classes: 28
- Neural network test accuracy: 99.06%
- Neural network top-3 accuracy: 99.74%
- Random Forest baseline test accuracy: 98.77%
- SVM baseline test accuracy: 98.17%
- Saved ensemble Random Forest holdout accuracy: 98.85%

Top confused pairs:

```text
N confused with M: 14
M confused with N: 10
R confused with U: 3
F confused with SPACE: 2
G confused with H: 2
```

Generated root artifacts:

```text
landmarks.csv
asl_model.h5
label_encoder.pkl
scaler.pkl
rf_model.pkl
training_curves.png
confusion_matrix.png
```

Realtime app status:

```text
Full model loads successfully.
Ensemble Random Forest artifact loads successfully.
Webcam startup path was tested with a controlled one-frame exit.
The live UI shows top-3 AI probabilities, uncertainty, NN/RF agreement, stabilization progress, cooldown, and phrase controls.
```
