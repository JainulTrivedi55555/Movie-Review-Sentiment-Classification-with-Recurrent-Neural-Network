# Movie Review Sentiment Classification with Recurrent Neural Network

Classifies IMDB movie reviews as positive or negative using a Simple RNN trained on the built-in Keras IMDB dataset. Served through a Streamlit web app where you paste any review and get a sentiment label and confidence score back instantly.

---

## How it works

**Dataset:** Keras's built-in IMDB dataset — 25,000 training reviews and 25,000 test reviews, each labeled positive or negative. Vocabulary capped at the top 10,000 most frequent words. Reviews are already integer-encoded; each integer maps to a word in the IMDB word index.

**Preprocessing:**
- Reviews padded/truncated to a fixed length of 500 tokens using pre-padding
- Word index loaded from `imdb.get_word_index()` and reversed for decoding

**Model Architecture:**

```
Embedding(10000, 128, input_length=500)
    ↓
SimpleRNN(128, activation='relu')
    ↓
Dense(1, activation='sigmoid')
```

- Optimizer: Adam, Loss: Binary Crossentropy
- Early Stopping: monitors `val_loss`, patience=5, restores best weights
- Trained for up to 10 epochs with a 20% validation split and batch size 32

**Inference:**
- User text is lowercased, split into words, and each word is looked up in the IMDB word index (unknown words default to index 2)
- Sequence is padded to length 500 and passed to the model
- Output score > 0.5 → Positive, ≤ 0.5 → Negative

---

## Streamlit App

```bash
streamlit run main.py
```

Paste any movie review into the text area, click **Classify**, and the app returns the sentiment label (Positive / Negative) along with the raw prediction score.

---

## Also included

`embedding.ipynb` — a standalone notebook that walks through word embedding concepts from scratch: one-hot encoding a set of sentences, padding them to a fixed length, and running them through a Keras `Embedding` layer to see how dense vector representations are learned. Good reference if you want to understand what happens before the RNN.

---

## Stack

Python · TensorFlow · Keras · NumPy · Streamlit

---

## Project Layout

```
├── main.py                    # Streamlit web app
├── simplernn.ipynb            # Model training pipeline
├── prediction.ipynb           # Standalone prediction walkthrough
├── embedding.ipynb            # Word embedding concepts notebook
├── simple_rnn_imdb.keras      # Saved trained model
├── requirements.txt
└── .venv/                     # Virtual environment (committed to repo)
```

---

## Run it locally

```bash
git clone https://github.com/JainulTrivedi55555/Movie-Review-Sentiment-Classification-with-Recurrent-Neural-Network.git
cd Movie-Review-Sentiment-Classification-with-Recurrent-Neural-Network
pip install -r requirements.txt
streamlit run main.py
```
