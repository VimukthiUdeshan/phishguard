# PhishGuard: Phishing URL and SMS Spam Detection

[![CI](https://github.com/VimukthiUdeshan/phishguard/actions/workflows/ci.yml/badge.svg)](https://github.com/VimukthiUdeshan/phishguard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

PhishGuard classifies **URLs** as phishing or legitimate and **SMS messages** as spam or ham. It compares classical machine learning (Logistic Regression, Random Forest, XGBoost) with a fine-tuned **DistilBERT** transformer on identical splits, explains every prediction, and serves the models through a **FastAPI** service with a web interface, a **Chrome extension** and a **Docker** image.

<div align="left">

## Project Documentation

Explore the technical report, including the system architecture, methodology, model training, evaluation results, and implementation details.

<a href="docs/PhishGuard_Report.pdf">
  <img src="https://img.shields.io/badge/READ-FULL_REPORT-6D28D9?style=for-the-badge&logo=googledocs&logoColor=white" />
</a>

</div>

## Demo

https://github.com/user-attachments/assets/35b9f65c-e520-4d37-a4a7-523a68cffd92

*Watch the walkthrough above: URL and SMS checks with the classical and DistilBERT engines, the explanation bars and the Chrome extension. Press play and unmute for sound.*

<!--
=====================================================================
DEMO VIDEO / GIF: ADD LATER
1. Record the clip (ScreenToGif works well on Windows, about 15 to 20 s, under 10 MB).
2. Save it as docs/media/demo.gif  (the docs/media folder already exists).
3. Delete this comment block and put this line here instead:

   ![PhishGuard demo](docs/media/demo.gif)

For an .mp4 instead: open this README on github.com, click the pencil (edit)
icon, drag the .mp4 into the editor. GitHub uploads it and pastes a link that
renders as an inline video. Then commit the change.
=====================================================================
-->

## Highlights

- **Two tasks, one pipeline.** URL phishing detection and SMS spam detection share the same evaluation protocol.
- **Fair comparison.** Four model families scored on identical, de-duplicated, stratified 70/15/15 splits.
- **Fine-tuned DistilBERT** (Hugging Face Transformers), trained on a free Colab T4 GPU.
- **Explainable.** Each prediction returns the n-grams that pushed the decision; SHAP is used for global analysis.
- **A documented dataset bias.** SHAP and a real-world test exposed a bias in the public benchmark, which was then corrected (see [Dataset bias case study](#dataset-bias-case-study)).
- **Deployable.** REST API, web UI, Chrome extension and a Docker image.

## Results at a glance

Test-set results (data never used for training or model selection). Full tables are below.

| Task | Best model | F1 | ROC-AUC | False-positive rate |
|---|---|---|---|---|
| URL (91,079 test URLs) | Fine-tuned DistilBERT | 0.9346 | 0.9925 | 1.37% |
| SMS (776 test messages) | Fine-tuned DistilBERT | 0.9630 | 0.9941 | 0.00% |

Character n-gram Logistic Regression is a close and much lighter baseline (URL F1 0.9228, SMS F1 0.9474).

## Architecture

![Architecture](docs/images/architecture.png)

## Datasets

| Dataset | Use | Link |
|---|---|---|
| Phishing Site URLs (Kaggle) | Phishing and legitimate URLs | https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls |
| UCI SMS Spam Collection | Spam and ham messages (English) | https://archive.ics.uci.edu/dataset/228/sms-spam-collection |
| Tranco top-sites list | 100,000 popular domains added as legitimate homepages | https://tranco-list.eu |

After removing duplicates, the final corpora are:

| | Unique rows | Positive class share |
|---|---|---|
| URLs (507,195 Kaggle + 100,000 Tranco) | 607,195 | about 18.8% phishing |
| SMS | 5,171 | 12.63% spam |

Each dataset is split 70/15/15 (train/validation/test) with stratification and a fixed seed. Duplicates are removed **before** splitting to avoid leakage. The validation set picks the best classical model; the test set is used once for the reported numbers. Class imbalance is handled with class weights, not resampling.

## Features and models

**URL features.** 27 handcrafted lexical features (lengths, character counts, host structure, entropy, suspicious words) plus character 3 to 5-gram TF-IDF (up to 300,000 features). The URL scheme is stripped before training and prediction.

**SMS features.** Word 1 to 2-gram TF-IDF (up to 50,000 features).

| Model | Input | Key settings |
|---|---|---|
| Logistic Regression | n-gram TF-IDF | balanced class weights (C=5 for URLs, C=10 for SMS) |
| Random Forest | handcrafted (URL) / TF-IDF (SMS) | 300 trees, balanced class weights |
| XGBoost | handcrafted (URL) / TF-IDF (SMS) | depth 6, learning rate 0.1, `scale_pos_weight` |
| DistilBERT | raw text | `distilbert-base-uncased`, lr 2e-5, batch 32, fp16, URL: 30,000 training URLs, 2 epochs; SMS: full training set, 3 epochs |

## Results

### URL classification

| Model | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|
| LogReg (char n-gram) | 0.9014 | **0.9452** | 0.9228 | **0.9925** | 0.0240 |
| Random Forest (handcrafted) | 0.8836 | 0.7982 | 0.8387 | 0.9709 | 0.0244 |
| XGBoost (handcrafted) | 0.7166 | 0.8977 | 0.7970 | 0.9697 | 0.0823 |
| **DistilBERT (fine-tuned)** | **0.9401** | 0.9292 | **0.9346** | **0.9925** | **0.0137** |

### SMS classification

| Model | Precision | Recall | F1 | ROC-AUC | FPR |
|---|---|---|---|---|---|
| LogReg (TF-IDF) | 0.9783 | 0.9184 | 0.9474 | 0.9930 | 0.0029 |
| Random Forest (TF-IDF) | **1.0000** | 0.7551 | 0.8605 | 0.9866 | **0.0000** |
| XGBoost (TF-IDF) | 0.9762 | 0.8367 | 0.9011 | 0.9600 | 0.0029 |
| **DistilBERT (fine-tuned)** | **1.0000** | **0.9286** | **0.9630** | **0.9941** | **0.0000** |

The SMS test set contains only 98 spam messages, so a difference of one or two messages (for example between DistilBERT and Logistic Regression) is not a decisive win.

![Precision, recall and F1](docs/images/results_prf1.png)

![False-positive rate](docs/images/results_fpr.png)

![Confusion matrices](docs/images/confusion_matrices.png)

**Observations**

- Character-level models (n-gram Logistic Regression and DistilBERT) clearly beat models on handcrafted URL statistics, which discard character order.
- XGBoost's positive-class weighting raised its URL false-positive rate to 8.2%: it catches more phishing but blocks more legitimate sites.
- Against Logistic Regression, DistilBERT produced 758 fewer false alarms on the 73,935 legitimate test URLs (1,015 versus 1,773).
- Accuracy is deliberately not the headline metric: only about 19% of test URLs are phishing, so "always legitimate" would score above 81%.

## Explainability

- **Per prediction (API, web UI, extension):** the n-gram contributions of the Logistic Regression model (TF-IDF value times learned weight, exact for a linear model).
- **Global (SHAP):** a `TreeExplainer` on the XGBoost URL model.

![SHAP summary](docs/images/shap_summary.png)

> **Known limitation:** when the DistilBERT engine is selected, the verdict comes from the transformer but the displayed bars are still the Logistic Regression contributions, so for that engine the explanation approximates rather than explains the decision.

## Dataset bias case study

While testing the demo on real websites, a legitimate university homepage (`https://www.sjp.ac.lk`) was flagged as **phishing with 98.9% probability**, even though the benchmark scores looked excellent. SHAP showed that a path length of zero was the largest contributor: legitimate URLs in the public dataset are mostly deep pages, so the model learned that a bare domain suggests phishing.

Two changes corrected it:

1. Removing the URL scheme (`http://`, `https://`) at training and prediction time, because many dataset URLs lack one.
2. Adding the 100,000 most popular domains from the Tranco ranking as legitimate homepages.

After retraining, the same homepage is classified as legitimate (97.4% without a trailing slash, 95.6% with one), while clearly malicious URLs such as `secure-paypal-login.verify-account.xyz/signin.php` are still flagged.

![Before and after the correction](docs/images/bias_case_study.png)

Headline scores of the classical models dropped slightly after the correction, which is expected: the test set now contains harder, more realistic legitimate homepages. The two test sets differ in composition, so the comparison is indicative rather than exact.

| Model | F1 before | F1 after | FPR before | FPR after |
|---|---|---|---|---|
| LogReg | 0.9453 | 0.9228 | 0.0190 | 0.0240 |
| Random Forest | 0.8404 | 0.8387 | 0.0300 | 0.0244 |
| XGBoost | 0.8130 | 0.7970 | 0.0831 | 0.0823 |

![Before and after metrics](docs/images/bias_metrics_before_after.png)

The correction did not remove this effect from the handcrafted-feature models: path length is still the top SHAP feature of the XGBoost model after the correction.

## Demo

**Web interface** at `http://localhost:8000`:

![Web interface](docs/images/web_ui.png)

**Chrome extension** (checks the address of the active tab):

![Chrome extension](docs/images/chrome_extension.png)

**Docker:** the container running in Docker Desktop, with the server log:

![Docker](docs/images/docker_running.png)

## Project structure

```
phishguard/
├── app/
│   ├── main.py            # FastAPI service
│   ├── ml.py              # model loading, inference, explanations
│   └── static/            # web UI and favicon files
├── extension/             # Chrome extension (Manifest V3)
├── src/
│   ├── download_data.py   # fetches the datasets
│   ├── features.py        # 27 handcrafted URL features
│   ├── train_url.py       # URL classical models
│   ├── train_sms.py       # SMS classical models
│   ├── train_transformer.py  # DistilBERT fine-tuning
│   ├── explain.py         # SHAP plots
│   ├── evaluate.py        # metrics and confusion matrices
│   ├── report.py          # builds results/results.md
│   └── make_demo_data.py  # tiny synthetic data for smoke tests
├── tests/                 # unit tests
├── docs/images/           # figures used in this README
├── results/               # metrics (JSON) and plots
├── Dockerfile
├── requirements.txt
├── requirements-docker.txt
└── run_all.sh
```

## Getting started

Requires Python 3.11. Commands are shown for PowerShell on Windows; on Linux or macOS use `source .venv/bin/activate` to activate the environment.

### 1. Install

```powershell
git clone https://github.com/YOUR_USERNAME/phishguard.git
cd phishguard
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the data

```powershell
python -m src.download_data
```

The SMS dataset downloads automatically. For the URL dataset, download `phishing_site_urls.csv` from Kaggle (link above) into `data/raw/`, or install the Kaggle CLI and re-run the script. To add the Tranco homepages, download the list from https://tranco-list.eu and save it as `data/raw/tranco.csv` (two columns: rank, domain); the training script uses the first 100,000 rows.

### 3. Train and evaluate

```powershell
python -m src.train_url
python -m src.train_sms
python -m src.explain
```

Use `python -m src.train_url --sample 50000` for a quick test run. Models are written to `models/` and metrics to `results/`.

### 4. Fine-tune DistilBERT (GPU recommended)

A free Google Colab T4 is enough. Upload the project (or just `src/`, the `data/*.csv` splits created in step 3 and `requirements.txt`), enable a GPU, then run:

```bash
pip install -q transformers accelerate
python -m src.train_transformer --task sms --epochs 3
python -m src.train_transformer --task url --max_train 30000 --epochs 2
```

Download `models/distilbert_sms`, `models/distilbert_url` and the updated `results/*.json` back into your project. SMS takes about 30 seconds and URLs about 2 minutes on a T4.

### 5. Build the results table

```powershell
python -m src.report
```

### 6. Run the API and web interface

```powershell
uvicorn app.main:app --reload
```

Open http://localhost:8000. Interactive API docs are at http://localhost:8000/docs.

### 7. Run with Docker

Train the models first, because the image copies `models/`. The first build downloads PyTorch (CPU build) and needs roughly 10 GB of free disk space.

```powershell
docker build -t phishguard .
docker run --rm -p 8000:8000 phishguard
```

Then check http://localhost:8000/health.

### 8. Run the tests

```powershell
pip install pytest
python -m pytest -q
```

### 9. Chrome extension

1. Open `chrome://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select the `extension` folder (the one containing `manifest.json`).
3. Keep the API running, open a normal website and click the PhishGuard icon.

## API

### `POST /predict/url`

```json
{ "url": "http://paypa1-security-update.com/webscr?cmd=login", "engine": "classical" }
```

### `POST /predict/sms`

```json
{ "text": "WINNER!! You have been selected to receive a $1000 prize. Call 09061701461 now to claim.", "engine": "distilbert" }
```

`engine` is `classical` (default) or `distilbert`. Example response (values illustrative):

```json
{
  "label": "spam",
  "probability": 0.997,
  "engine": "classical",
  "explanation": [
    { "token": "call", "impact": 1.112 },
    { "token": "claim", "impact": 0.956 },
    { "token": "prize", "impact": 0.768 }
  ]
}
```

Positive `impact` pushes towards phishing or spam. `probability` is the phishing or spam probability, not the confidence in the label.

PowerShell example:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/predict/sms -Method Post -ContentType "application/json" -Body '{"text":"Can you send me the lecture notes?"}'
```

## Design decisions

- **De-duplicate before splitting** so identical items cannot appear in both train and test.
- **Report FPR alongside recall.** Blocking legitimate content is the error users notice and the reason tools get disabled.
- **Strip URL schemes** so the model cannot use `http` versus `https` as a dataset shortcut.
- **Keep the transformer optional.** DistilBERT is heavier and loads its weights on first use, so the lightweight Logistic Regression model is the default engine.
- **Leave domain age out.** WHOIS lookups are slow and unreliable at scale.

## Limitations

- Public phishing collections are dated and collected in a way that models can exploit; reported scores should be read as upper bounds. The Tranco correction helps with popular homepages but may not cover small legitimate sites.
- Lexical signals only: no WHOIS age, TLS certificate, page content or reputation data.
- DistilBERT saw 30,000 URLs, a fraction of the training split; training on the full set could change the comparison.
- Results come from a single stratified split without confidence intervals, and the SMS test set has only 98 spam messages.
- Linear models give extreme probabilities, so outputs such as 100% should not be read as true certainty.
- The SMS model is English-only and does not handle Sinhala or Singlish.
- The displayed explanation for the DistilBERT engine comes from Logistic Regression.

## Roadmap

- Hybrid model combining n-grams and handcrafted features
- Probability calibration
- Labelled Sinhala and Singlish SMS data
- Transformer-specific explanations for DistilBERT
- Live domain signals (WHOIS age, certificate checks)
- Cloud deployment

## Tech stack

Python, scikit-learn, XGBoost, PyTorch, Hugging Face Transformers, SHAP, FastAPI, Docker, JavaScript (Chrome Manifest V3), GitHub Actions.

## References

1. T. A. Almeida, J. M. Gómez Hidalgo and A. Yamakami, "Contributions to the study of SMS spam filtering: new collection and results," ACM DocEng, 2011.
2. V. Le Pochat et al., "Tranco: A research-oriented top sites ranking hardened against manipulation," NDSS, 2019.
3. V. Sanh et al., "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.
4. T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," KDD, 2016.
5. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," NeurIPS, 2017.

**Datasets and models used**

6. Phishing Site URLs, Kaggle dataset: https://www.kaggle.com/datasets/taruntiwarihp/phishing-site-urls
7. SMS Spam Collection, UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/228/sms-spam-collection
8. Tranco top-sites ranking: https://tranco-list.eu
9. `distilbert-base-uncased` pre-trained model, Hugging Face: https://huggingface.co/distilbert-base-uncased

## License

MIT. See [LICENSE](LICENSE).

## Author

**Vimukthi Rajapaksha**
<!-- Add your LinkedIn / email here, for example: [LinkedIn](https://www.linkedin.com/in/YOUR_PROFILE) -->
