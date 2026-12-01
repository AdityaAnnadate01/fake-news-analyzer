# Fake News Analyzer

A small machine-learning service that estimates whether a news article's **text resembles** articles labelled *fake* or *real* in a training dataset, explains which words drove the result, and measures how much of its accuracy comes from dataset shortcuts instead of content.

> **What this is not:** a fact-checker. It cannot verify claims. It judges writing patterns learned from one dataset. See [Limitations](#limitations).

## Features

- **Classifier:** TF-IDF (word and two-word phrases) + logistic regression, with a Random Forest option for comparison (`--model rf`).
- **Explainability:** every prediction can list the words that pushed it toward *fake* or *real*.
- **Honest output:** returns `uncertain` when the model is not confident, and refuses texts that are too short instead of guessing.
- **Leakage analysis:** `analysis/run_analysis.py` trains the same model on raw text, cleaned text, and the dataset's `subject` column alone, to show how much accuracy comes from shortcuts.
- **REST API:** FastAPI with automatic Swagger docs, input validation and proper HTTP error codes.
- **Engineering basics:** unit and API tests, GitHub Actions CI, Docker image.

## Project structure

```
app/            FastAPI app, prediction logic, text cleaning, explanations
training/       train.py: builds and saves the model
analysis/       run_analysis.py: dataset stats and the leakage experiment
tests/          pytest tests (model logic + API)
models/         trained model goes here (not committed)
reports/        generated analysis report
data/           put Fake.csv and True.csv here (not committed)
```

## Quick start

Requires Python 3.11 or 3.12.

```bash
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements-dev.txt
```

**1. Get the data.** Download the *Fake and Real News Dataset* (ISOT) from Kaggle and place `Fake.csv` and `True.csv` in `data/`.

**2. Train.**

```bash
python -m training.train                # logistic regression (default)
python -m training.train --model rf     # random forest, to compare
```

This prints precision/recall/F1, a confusion matrix and the most influential words, and saves `models/model.joblib` and `models/metrics.json`.

**3. Run the analysis.**

```bash
python -m analysis.run_analysis         # writes reports/analysis.md
```

**4. Start the API.**

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for interactive Swagger docs.

**5. Test.**

```bash
python -m pytest
```

## API

`POST /predict`

```json
{ "text": "<article text, at least 30 words>", "explain": true }
```

Response (example shape, values will differ):

```json
{
  "label": "real",
  "probability_real": 0.97,
  "probability_fake": 0.03,
  "word_count": 412,
  "disclaimer": "This estimates how much the text resembles ...",
  "top_signals": [
    { "term": "minister", "pushes_toward": "real", "weight": 0.21 }
  ]
}
```

| Status | Meaning |
|---|---|
| 200 | Prediction returned (`label` can be `fake`, `real` or `uncertain`) |
| 422 | Invalid request, or text shorter than 30 words |
| 503 | Service is running but no trained model found |

`GET /health` reports whether a model file is available.

## Docker

Train first (the image copies `models/`), then:

```bash
docker build -t fake-news-analyzer .
docker run -p 8000:8000 fake-news-analyzer
```

## Results

Logistic regression on TF-IDF features (single words and two-word phrases), trained on 30,701 articles and evaluated on 7,676 held-out articles (stratified 80/20 split). Short and duplicate articles were removed first (44,898 → 38,377 articles).

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Fake | 0.99 | 0.97 | 0.98 |
| Real | 0.98 | 0.99 | 0.98 |

Accuracy 0.98, macro F1 0.98. Of 3,437 fake test articles, 3,335 were classified correctly and 102 were called real. Of 4,239 real articles, 4,207 were classified correctly and 32 were called fake. Full metrics are in [`models/metrics.json`](models/metrics.json).

## Findings: why 0.98 does not mean "detects fake news"

The full analysis is in [`reports/analysis.md`](reports/analysis.md). Three results change how the score should be read:

1. **The dataset's `subject` column alone predicts the label perfectly.** A model given only that column, with no article text, scores 1.0000 accuracy. Every subject appears in only one class (for example, `politicsNews` and `worldnews` are all real; `News`, `politics`, `left-news`, `US_News` and `Government News` are all fake). In addition, 91.6% of real articles start with a wire-service dateline, against 0.0% of fake ones. The labels therefore appear to reflect which publishers and sections the articles came from, not whether each claim was checked.
2. **Removing known tells barely changes the score.** Accuracy was 0.9891 on raw text and 0.9825 after removing datelines, URLs and the agency name, so the model finds other cues.
3. **Those cues are about writing style.** Words pushing toward *fake* include `video`, `featured image`, `getty images`, `watch` and `read` (blog and web formatting). Words pushing toward *real* include `said`, weekday names, `spokesman` and `reporters` (formal news-reporting conventions).

The model mostly learns whether an article reads like a wire-service report or like a web blog. Performance on articles from other sources has not been measured here and is likely to be lower.
## Live-article check

To test how the model transfers, I ingested 233 recent articles from the Guardian, a mainstream newspaper, and scored them with the trained model (articles came from hand-chosen search queries, not a random sample). Overall the model labelled 114 (49%) as fake, 73 (31%) as real and 46 (20%) as uncertain.
## Human-reviewed check

To measure false alarms on reliable news, I reviewed 36 Guardian news reports ([which sections, e.g. World, Australia, UK and US news, Business and Politics]). I labelled an article "real" only after [how you checked, e.g. confirming the same events were reported by other reputable outlets]; articles I could not verify, and opinion, sport and culture pieces (which make no factual claims to check), were skipped. Labels come from one reviewer and the articles were hand-selected, not randomly sampled.

| Model verdict on 36 reliable news reports | Count | Share |
|---|---|---|
| Real | 25 | 69% |
| Fake (false alarm) | 8 | 22% |
| Uncertain | 3 | 8% |

With only 36 articles, the 95% range for the false-alarm rate is roughly 12% to 38%. All labels were "real", so this measures how often the model wrongly flags reliable reporting, and says nothing about how well it detects fabricated articles. That would require labelled examples from unreliable sources (for example a second dataset such as LIAR), which is listed under future work.

The result depends strongly on article type (sections with at least 10 articles shown; the `/stats` endpoint gives all sections):

| Guardian section | Articles | Labelled fake |
|---|---|---|
| Australia news | 25 | 12% |
| World news | 23 | 13% |
| Business | 11 | 18% |
| US news | 14 | 29% |
| Technology | 13 | 31% |
| Politics | 11 | 36% |
| Opinion | 24 | 75% |
| Sport | 23 | 78% |
| Football | 11 | 82% |

Grouping sections by hand, 15% of 67 news-reporting articles (Australia, World, UK, US news) were labelled fake, against 84% of 86 articles from opinion, sport, football, culture, TV and radio, books, music and film. The model therefore behaves mostly as a genre and style detector: formal news reports resemble the "real" training articles, and opinion, sport and review writing resembles the "fake" ones. No ground-truth labels were available, so these are model outputs and not error rates, and most sections contain too few articles for firm conclusions.
## Limitations

- **Not a fact-checker.** The model learns the style and topics of the training articles. A true article written in an unusual style can be flagged, and a false one written in a wire-service style can pass.
- **One dataset, one period.** Accuracy on this dataset says little about news from other sources, topics or years. Expect worse results on unseen sources.
- **Shortcuts.** Datasets built from two different sources let models learn source quirks. This project removes known tells (agency dateline, URLs) and measures the effect in the analysis report, but cannot rule out every shortcut.
- **Labels are source-based.** "Fake" and "real" come from which outlet published the article, not from checking each claim.
- **Threshold is arbitrary.** The 0.65 "uncertain" cut-off in `app/config.py` is a starting point, not a calibrated value.

## Roadmap

- Accept a URL, fetch the page and extract the article text
- Probability calibration and a tuned uncertainty threshold
- Evaluate on a second dataset (for example LIAR) to measure how well results transfer
- Charts in the analysis report
