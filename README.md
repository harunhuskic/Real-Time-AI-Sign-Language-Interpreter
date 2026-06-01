# Real-Time ASL Sign Language Interpreter

Real-Time AI Sign Language Interpreter uses MediaPipe hand landmarks, TensorFlow/Keras neural networks, and ensemble machine learning to recognize static ASL alphabet signs from a webcam. It includes dataset preparation, model training, evaluation, a realtime prediction UI, stabilization voting, word-buffer controls, and text-to-speech output.

Real-Time ASL Sign Language Interpreter is a computer vision project that recognizes static American Sign Language alphabet gestures from hand landmarks. It uses MediaPipe Hands to extract 21 hand landmarks, normalizes them relative to the wrist, and trains a neural network classifier to predict letters and command classes such as `SPACE`, `DELETE`, and `NOTHING`.

The live application opens a webcam feed, predicts signs in real time, stabilizes repeated predictions with a short voting buffer, builds a word on screen, and can speak the current word using text-to-speech. The project is designed for the Kaggle ASL Alphabet dataset and saves reusable artifacts for training, evaluation, and inference.

## System Architecture

```text
Kaggle ASL Alphabet Dataset
          |
          v
prepare_dataset.py
  OpenCV image loading
  MediaPipe hand landmarks
  Wrist-relative normalization
          |
          v
landmarks.csv
          |
          v
train_model.py
  LabelEncoder + StandardScaler
  Keras neural network
  Random Forest and SVM baselines
          |
          v
asl_model.h5 + label_encoder.pkl + scaler.pkl
          |
          +--------------------+
          |                    |
          v                    v
evaluate_model.py       inference_realtime.py
confusion_matrix.png    Webcam prediction + word buffer + TTS
```

## Installation

Use Python 3.10. The pinned package versions are selected for compatibility with `mediapipe==0.10.9` and `tensorflow==2.13.0`.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On some systems, text-to-speech may require an installed OS speech voice. OpenCV webcam access also requires camera permissions.

## Dataset Setup

Download the ASL Alphabet dataset from Kaggle and point `prepare_dataset.py` at the folder that directly contains the class folders.

You can also download it with the helper script:

```bash
python download_dataset.py
```

The script prints the exact training directory path to pass into `prepare_dataset.py`.

`NOTHING` images usually contain no detectable hand, so MediaPipe will skip most of them. The training script automatically drops any class with too few landmark rows for stratified splitting; the realtime app still handles no-hand frames as `No hand detected`.

Landmarks are normalized in two ways before training: the wrist is used as the origin, and all points are divided by an estimated palm scale. This makes the classifier less sensitive to where the hand is in the frame or how close it is to the camera.

Expected structure:

```text
dataset_root/
  A/
    image1.jpg
    image2.jpg
  B/
    image1.jpg
  ...
  SPACE/
  DELETE/
  NOTHING/
```

Folder names are canonicalized automatically. For example, `space` becomes `SPACE`, `del` becomes `DELETE`, and `nothing` becomes `NOTHING`.

## Run Order

1. Extract landmarks:

```bash
python prepare_dataset.py path\to\dataset_root --output landmarks.csv
```

For a quick real-data check before processing all 87,000 images:

```bash
python prepare_dataset.py path\to\dataset_root --output sample_landmarks.csv --limit-per-class 50
```

Use `--shuffle` with `--limit-per-class` to sample across each class instead of taking the first files alphabetically:

```bash
python prepare_dataset.py path\to\dataset_root --output sample_landmarks.csv --limit-per-class 100 --shuffle
```

For the full dataset, use multiple workers to speed up MediaPipe extraction:

```bash
python prepare_dataset.py path\to\dataset_root --output landmarks.csv --workers 4
```

2. Train the neural network and baselines:

```bash
python train_model.py --csv landmarks.csv --epochs 50 --batch-size 64
```

This saves:

```text
asl_model.h5
label_encoder.pkl
scaler.pkl
training_curves.png
```

3. Evaluate the trained model:

```bash
python evaluate_model.py --csv landmarks.csv
```

This prints the classification report, overall accuracy, top-1 accuracy, top-3 accuracy, and the top confused class pairs. It also saves:

```text
confusion_matrix.png
```

4. Run realtime inference:

```bash
python inference_realtime.py
```

The live app uses the trained neural network as the AI classifier, shows the top three predicted signs with confidence bars, and only writes a character after the stabilization buffer confirms the same sign repeatedly. You can tune live behavior from the command line:

```bash
python inference_realtime.py --confidence 0.85 --buffer-size 15 --buffer-threshold 12 --cooldown 20
```

If letters are not registering during a demo, use a faster mode:

```bash
python inference_realtime.py --ai-mode neural --confidence 0.70 --margin 0.03 --buffer-threshold 6 --cooldown 6
```

If wrong letters are being registered, use a stricter mode:

```bash
python inference_realtime.py --confidence 0.88 --margin 0.12 --buffer-threshold 10
```

By default, the live app runs in `auto` AI mode. If `rf_model.pkl` exists, it combines the neural network with a second trained Random Forest model for ensemble inference. You can force a mode:

```bash
python inference_realtime.py --ai-mode ensemble
python inference_realtime.py --ai-mode neural
```

## Smoke Test

After installation, run the synthetic smoke test to confirm the environment, scripts, training pipeline, evaluation pipeline, and webcam startup are working:

```bash
python smoke_test.py
```

Use this variant on machines without webcam access:

```bash
python smoke_test.py --skip-webcam
```

## Keyboard Controls

| Control | Action |
| --- | --- |
| `Q` | Quit the webcam app |
| `ENTER` | Speak the current word buffer |
| `P` | Pause or resume automatic sign registration |
| `C` | Clear the current phrase |
| `BACKSPACE` | Remove the last character |
| `SPACE` key | Manually add a space |
| `+` / `-` | Raise or lower the confidence threshold |
| `[` / `]` | Lower or raise the ambiguity margin |
| `SPACE` gesture | Add a space to the word buffer |
| `DELETE` gesture | Remove the last character |
| No hand detected | Ignore prediction and show no-hand status |

## Expected Accuracy

With clean landmark extraction and the Kaggle ASL Alphabet dataset, the neural network is expected to reach roughly 95%+ test accuracy. In the completed full run for this project, it reached 99.05% test accuracy and 99.74% top-3 accuracy. Actual realtime results depend on camera conditions, hand position, lighting, and how closely realtime signing matches the training images.

See `RESULTS.md` for the latest full-run metrics.

## Known Limitations

- The model recognizes static alphabet signs and does not understand full ASL grammar.
- Similar hand shapes, especially `M` and `N`, may still be confused. Hold these signs steady and face the palm clearly toward the camera.
- If the app says a sign is ambiguous, it is intentionally refusing to type a likely-wrong letter. Lower the margin with `[` for easier demos, or make the hand pose clearer.
- Realtime performance depends on lighting, camera quality, background clutter, and hand visibility.
- The model uses one detected hand only.
- Dynamic signs and motion-based gestures are outside the current scope.

## Tech Stack

| Component | Technology |
| --- | --- |
| Hand tracking | MediaPipe Hands |
| Image and webcam processing | OpenCV |
| Neural network | TensorFlow / Keras |
| Baseline models | scikit-learn Random Forest and SVM |
| Live ensemble AI | Keras neural network + Random Forest probability blend |
| Data handling | NumPy, pandas |
| Evaluation plots | Matplotlib, Seaborn |
| Text-to-speech | pyttsx3 |
| Progress display | tqdm |

## Authors

Group 2: Edina Bajrić, Harun Huskić
