# Banglish Sentiment Analysis

Compares three TF-IDF baselines on romanised Bangla sentences.

## Run
    pip install -r requirements.txt
    python sentiment.py
    python sentiment.py khabar khub moja chilo

## Results
| model | accuracy (mean ± std) |
|---|---|
| word unigrams + naive Bayes | 0.72 ± 0.11 |
| word 1-2 grams + logistic regression | 0.71 ± 0.11 |
| char 2-5 grams + logistic regression | 0.68 ± 0.12 |

## Limitations
- Only 60 AI-written sentences in data.csv, so scores are very uncertain
- Results are weak; treat this as a starting framework, not a working classifier
- Next step: collect and label several hundred real sentences
