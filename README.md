# Sentiment Analysis in Finance

> CS6120 — Natural Language Processing · TEAM103

Financial news moves markets. This project explores how well different NLP models can read the **sentiment of finance news headlines** — classifying them on a bearish-to-bullish scale — and compares classic and transformer-based approaches on the same task. A Streamlit app lets you type in a headline and see how each model scores it.

## Overview

We collect finance news headlines from two sources (the [Alpha Vantage](https://www.alphavantage.co/) News & Sentiment API and a Yahoo Finance dataset), run exploratory data analysis, and train a spectrum of models ranging from a simple baseline to fine-tuned domain-specific transformers.

**Sentiment labels** follow Alpha Vantage's five-point scale:

`Bearish` · `Somewhat-Bearish` · `Neutral` · `Somewhat-Bullish` · `Bullish`

FinBERT uses a condensed three-class scheme (`Bearish` · `Neutral` · `Bullish`).

## Models

| Model | Type | Notebook(s) |
| --- | --- | --- |
| Logistic Regression | TF-IDF baseline | `alpha_vantage_log_reg.ipynb`, `yahoo_log_reg.ipynb` |
| GloVe + Neural Network | Pre-trained embeddings + feed-forward NN | `alpha_vantage_glove.ipynb`, `yahoo_glove.ipynb` |
| BERT (cased / uncased) & DistilBERT | Fine-tuned transformers | `alpha_vantage_bert.ipynb`, `yahoo_bert.ipynb` |
| FinBERT | Finance-domain transformer (`ProsusAI/finbert`) | `alpha_vantage_finbert.ipynb` |

All trained models are evaluated and compared (accuracy, loss curves, etc.) in `evaulate_models.ipynb`.

## Project structure

```
/                                  # Project root
├── data/                          # Datasets (not tracked) + GloVe embeddings
├── models/                        # Saved/fine-tuned model checkpoints (not tracked)
├── utils/
│   ├── DataUtils.py               # Data fetching & preprocessing helpers (Alpha Vantage, SpaCy)
│   └── GloveUtils.py              # GloVe embedding loading & PyTorch embedding layer
├── EDA_data.ipynb                 # Exploratory Data Analysis
├── alpha_vantage_log_reg.ipynb    # Logistic Regression (Alpha Vantage)
├── alpha_vantage_glove.ipynb      # GloVe + NN (Alpha Vantage)
├── alpha_vantage_bert.ipynb       # BERT-cased / uncased / DistilBERT (Alpha Vantage)
├── alpha_vantage_finbert.ipynb    # FinBERT (Alpha Vantage)
├── yahoo_log_reg.ipynb            # Logistic Regression (Yahoo)
├── yahoo_glove.ipynb              # GloVe + NN (Yahoo)
├── yahoo_bert.ipynb               # BERT (Yahoo)
├── evaulate_models.ipynb          # Cross-model evaluation & plots
├── demo.py                        # Streamlit inference app — `streamlit run demo.py`
└── README.md                      # This file
```

## Dependencies

- **Python 3.12+** and Jupyter Notebook
- **NLP / data:** NLTK, SpaCy, Gensim, Pandas
- **ML:** NumPy, PyTorch, Transformers, Datasets, Evaluate, Accelerate
- **HuggingFace:** huggingface-hub, Transformers, Datasets, Evaluate, Accelerate
- **UI:** Streamlit
- **Plots:** Matplotlib, Seaborn
- **GPU acceleration (optional):** CUDA toolkit — inference and training fall back to CPU automatically

## Getting started

1. **Install the dependencies** listed above.
2. **Add your API key.** Create a `.env` file in the project root and add your free [Alpha Vantage API key](https://www.alphavantage.co/support/#api-key) (required only to fetch fresh data).
3. **Provide the GloVe embeddings.** Place `glove.6B.100d.txt` under `./data/` (used by the GloVe + NN model). Download from the [Stanford GloVe project](https://nlp.stanford.edu/projects/glove/).
4. **Train or download the models** and place the resulting checkpoints under `./models/` (paths are configured in `demo.py`).

## Running the demo

With the dependencies installed and the trained models present under `./models/`, launch the Streamlit app from the project root:

```bash
streamlit run demo.py
```

Enter a news headline, pick a model from the dropdown, and click **Analyze Sentiment** to see the predicted sentiment.

## Reproducing the experiments

Run the notebooks in this order:

1. `EDA_data.ipynb` — inspect and understand the dataset.
2. The per-model training notebooks (`*_log_reg`, `*_glove`, `*_bert`, `*_finbert`).
3. `evaulate_models.ipynb` — compare results across models.

## Team — TEAM103

- Ashish Magadum
- Anna Brunkhorst
- Nader Lobandi
