# CyberGuard: ML Cyberbullying Severity Classifier

CyberGuard is a Python desktop prototype that uses machine learning to classify entered messages as **SAFE**, **MILD**, **MODERATE**, or **SEVERE**. It uses a Tkinter interface and does not connect to social-media accounts or private chats.

## Features

- Logistic Regression with word and character TF-IDF features
- Confidence display with a human-review recommendation for uncertain predictions
- Normalization for selected masked spellings
- Training evaluation with precision, recall, F1, and a confusion matrix

## Files

- `main.py` — desktop app and model prediction
- `train_model.py` — trains and evaluates the classifier
- `text_preprocessing.py` — normalizes selected masked spellings
- `training_data.csv` — starter labeled words and phrases
- `requirements.txt` — Python dependencies
- `im.jpg` — optional background image

## Run

Install Python 3.10 or newer. Open a terminal in the project folder and run:

```bash
python -m pip install -r requirements.txt
python train_model.py
python main.py
```

Training creates `moderation_model.joblib`. If it is missing, the app asks you to train the model; it does not fall back to word-list rules.

## Training data

The CSV uses `text,label` columns and supports standalone words, short phrases, and full messages. Labels are `SAFE`, `MILD`, `MODERATE`, and `SEVERE`. After editing the CSV, rerun `python train_model.py` to rebuild the model.

The included dataset is small and manually written for demonstration. Its evaluation scores are not evidence of real-world accuracy. For a stronger project, use a larger reviewed dataset, check its license, and evaluate on a separate representative test set.

## Limitations

This is a learning prototype, not a production moderation service. The model can miss harmful messages or flag harmless ones, especially with unfamiliar language, context, sarcasm, or spelling. Low-confidence severe predictions are shown as **MODERATE** with a review recommendation. A person should review uncertain messages.
