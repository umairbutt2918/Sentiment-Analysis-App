
import os
import tarfile
import urllib.request
import random
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from models_utils import SimpleVectorizer, LogisticRegression, GradientBoosting
import numpy as np

DATA_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
DATA_ARCHIVE = "aclImdb_v1.tar.gz"
EXTRACT_DIR = "aclImdb"

def download_and_extract():
    if not os.path.exists(DATA_ARCHIVE):
        print("Downloading dataset (this may take a while)...")
        urllib.request.urlretrieve(DATA_URL, DATA_ARCHIVE)
    else:
        print("Archive already downloaded.")
    if not os.path.exists(EXTRACT_DIR):
        print("Extracting...")
        with tarfile.open(DATA_ARCHIVE, "r:gz") as tar:
            tar.extractall()
    else:
        print("Dataset already extracted.")

def load_imdb_texts(base_path="aclImdb"):
    texts = []
    labels = []
    for split in ("train", "test"):
        for label in ("pos", "neg"):
            folder = os.path.join(base_path, split, label)
            if not os.path.exists(folder):
                continue
            for fname in os.listdir(folder):
                path = os.path.join(folder, fname)
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    texts.append(f.read())
                    labels.append(1 if label == "pos" else 0)
    return texts, labels

def main():
    # Step 1: download dataset
    download_and_extract()

    # Step 2: load texts and labels
    texts, labels = load_imdb_texts(EXTRACT_DIR)
    print(f"Loaded {len(texts)} reviews.")

    # For speed during student runs, you can subsample (comment out if you want full dataset)
    # Subsample to 20000 reviews for speed (optional)
    if len(texts) > 20000:
        print("Subsampling to 20000 reviews for faster training (change in script to use full dataset).")
        idx = random.sample(range(len(texts)), 20000)
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]

    X_train_texts, X_test_texts, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Step 3: vectorize with SimpleVectorizer
    vectorizer = SimpleVectorizer(max_features=10000)
    print("Fitting vectorizer...")
    X_train = vectorizer.fit_transform(X_train_texts)
    X_test = vectorizer.transform(X_test_texts)
    print("Vectorization completed. Feature dimension:", X_train.shape[1])

    # Step 4: Train logistic regression
    print("Training Logistic Regression (custom)...")
    logreg = LogisticRegression(learning_rate=0.1, max_iter=1000)
    logreg.fit(X_train, np.array(y_train))
    y_pred_lr = logreg.predict(X_test)
    acc_lr = accuracy_score(y_test, y_pred_lr)
    print("Logistic Regression accuracy:", acc_lr)

    # Step 5: Train Gradient Boosting
    print("Training Gradient Boosting (custom) -- this may take some time...")
    gb = GradientBoosting(n_estimators=30, learning_rate=0.1, max_depth=3, subsample=0.8)
    gb.fit(X_train, np.array(y_train))
    y_pred_gb = gb.predict(X_test)
    acc_gb = accuracy_score(y_test, y_pred_gb)
    print("Gradient Boosting accuracy:", acc_gb)

    # Step 6: Save pickles to disk
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    with open("logistic_regression_model.pkl", "wb") as f:
        pickle.dump(logreg, f)
    with open("gradient_boosting_model.pkl", "wb") as f:
        pickle.dump(gb, f)

    print("Saved vectorizer.pkl, logistic_regression_model.pkl, gradient_boosting_model.pkl")

if __name__ == "__main__":
    main()
