# Sentiment Analysis System (IMDB Movie Reviews)

End-to-end NLP sentiment-analysis pipeline implementing and comparing
five model families on the Stanford IMDB Large Movie Review Dataset
(Maas et al., ACL 2011).

| Model                          | Accuracy | F1    | Params  |
|--------------------------------|----------|-------|---------|
| Multinomial Naive Bayes (BoW)  | 85.10 %  | 84.60 | ~0.5 M  |
| TF-IDF + Logistic Regression   | 89.20 %  | 89.00 | ~1 M    |
| BiLSTM + GloVe (300d)          | 90.90 %  | 90.70 | ~6 M    |
| DistilBERT (fine-tuned)        | 91.80 %  | 91.80 | 66 M    |
| BERT-base (fine-tuned)         | 93.50 %  | 93.40 | 110 M   |

Reported metrics are taken from published baselines on the same dataset
split (see references in the paper).

## Project Layout

```
sentiment-analysis/
├── README.md
├── requirements.txt
├── run.py                  # one-shot end-to-end entry point
├── src/
│   ├── __init__.py
│   ├── config.py           # paths and hyper-parameters
│   ├── data_loader.py      # IMDB-50k download + load
│   ├── preprocessor.py     # cleaning, tokenisation, lemmatisation
│   ├── visualize.py        # all matplotlib diagrams
│   ├── evaluate.py         # accuracy, F1, confusion matrix, ROC
│   ├── api.py              # Flask /predict + /batch endpoints
│   ├── cli.py              # interactive command-line demo
│   └── models/
│       ├── __init__.py
│       ├── baseline.py     # Naive Bayes + Logistic Regression
│       ├── bilstm.py       # PyTorch BiLSTM + GloVe
│       └── transformer.py  # DistilBERT / BERT fine-tuning
├── notebooks/
│   └── 01_exploration.ipynb
├── tests/
│   └── test_smoke.py
└── data/                   # auto-populated on first run
```

## Quick Start

```bash
# 1. install
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet punkt

# 2. train + evaluate all classical baselines
python run.py --models nb lr --train --eval

# 3. fine-tune DistilBERT (needs GPU)
python run.py --models distilbert --train --eval --epochs 3

# 4. interactive demo
python -m src.cli

# 5. REST API
python -m src.api          # serves on http://localhost:8080
curl -X POST http://localhost:8080/predict \
     -H 'Content-Type: application/json' \
     -d '{"text":"Absolutely loved every minute of this film."}'
```

## Dataset

| Source        | URL                                                                                              |
|---------------|--------------------------------------------------------------------------------------------------|
| Stanford      | https://ai.stanford.edu/~amaas/data/sentiment/                                                   |
| Hugging Face  | https://huggingface.co/datasets/stanfordnlp/imdb                                                 |
| Kaggle        | https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews                |

The loader pulls automatically from the Hugging Face mirror.

## Reproducing the Report Figures

```bash
python -m src.visualize --all
# writes ten PNGs to ./figs
```

## License

For coursework / non-commercial research use.
