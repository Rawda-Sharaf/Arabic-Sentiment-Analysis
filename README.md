# Arabic Tweet Sentiment Analysis

Classifies Arabic tweets as positive or negative. Two notebooks compare a classical approach (TF-IDF or Count features with a linear SVM) with a small neural network (trainable embedding + SimpleRNN), using the same Arabic-specific preprocessing.

## Results

Accuracy on a held-out 20% split (2,304 tweets):

| Notebook | Model | Accuracy |
|---|---|---|
| 01 | **TF-IDF (1–3 grams, 5,000 features) + linear SVM** | **80.08%** |
| 01 | Count vectors + linear SVM | 79.77% |
| 02 | Embedding + 2 × SimpleRNN | 78.58% after 25 epochs (peak 81.4% at an earlier epoch) |

- The SVM with TF-IDF features is the strongest and simplest option here.
- The RNN reaches about 99% training accuracy, so it overfits. Early stopping on validation loss would keep the better epoch.

## Preprocessing

1. Remove URLs.
2. Replace common emojis with Arabic words that carry their meaning (for example 😂 → ضحك, 💔 → قلب مكسور), so the sentiment signal is not lost when non-Arabic characters are removed.
3. Normalise letter variants (إأآ → ا, ة → ه, ى → ي).
4. Remove non-Arabic characters and NLTK Arabic stop words.

## Dataset

[Arabic Sentiment Twitter Corpus](https://www.kaggle.com/datasets/mksaad/arabic-sentiment-twitter-corpus) on Kaggle: a training file of 45,275 tweets and a test file of 11,520 tweets, balanced between positive and negative. The notebooks download it with `kagglehub`.

## Limitations and next steps

- The preprocessing loop ends with the test file, so both notebooks train and evaluate on an 80/20 split of the 11,520-tweet test file only. Training on the 45,275-tweet training file and scoring on the official test file would give a fairer and probably stronger result.
- In notebook 02 the tokenizer is fitted before the split, and the final classification-report cell did not run.
- A pretrained Arabic language model such as AraBERT would be the natural next comparison.

## Run it

Open a notebook in Colab with the badge at the top, or run locally:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_tfidf_svm.ipynb
```

## Files

| File | Contents |
|---|---|
| `notebooks/01_tfidf_svm.ipynb` | Preprocessing, TF-IDF and Count features, linear SVM |
| `notebooks/02_embedding_rnn.ipynb` | Same preprocessing, Keras tokenizer, embedding + SimpleRNN |
| `requirements.txt` | Python dependencies |

## Author

Rawda Khaled Mohamed · [GitHub](https://github.com/Rawda-Sharaf) · [LinkedIn](https://www.linkedin.com/in/rawda-khaled-sharaf)
