# Stock Sentiment Tracker

A production-style ETL pipeline that ingests posts from r/wallstreetbets,
r/stocks, and r/investing; extracts ticker mentions; scores each post for
sentiment using **both** a rule-based and an ML approach; pulls historical
stock prices; and surfaces everything in an interactive dashboard with
sentiment-vs-price correlation analysis.

Built with Apache Airflow, PostgreSQL, scikit-learn, VADER, yfinance, and
Streamlit.

---

## What it does

| Stage          | Component                | Tech                              |
|----------------|--------------------------|-----------------------------------|
| Ingest posts   | `src/reddit_client.py`   | PRAW (Reddit API)                 |
| Extract tickers| `src/ticker_extractor.py`| Regex + whitelist/blacklist       |
| Score sentiment| `src/vader_analyzer.py`, `src/sentiment_model.py` | VADER + TF-IDF/LogReg |
| Ingest prices  | `src/price_data.py`      | yfinance                          |
| Persist        | `src/database.py`        | PostgreSQL (psycopg2)             |
| Orchestrate    | `dags/sentiment_etl_dag.py` | Apache Airflow                 |
| Analyze        | `src/analysis.py`        | pandas (Pearson correlation)      |
| Visualize      | `dashboard/app.py`       | Streamlit + Plotly                |

## Architecture

```mermaid
flowchart LR
    A[Reddit API<br/>PRAW] -->|posts| B[Airflow DAG]
    B --> C[Sentiment<br/>Analysis]
    C --> D[(PostgreSQL)]
    B --> E[Ticker<br/>Extraction]
    E --> D
    F[yfinance<br/>stock prices] --> B
    B --> D
    D --> G[Streamlit<br/>Dashboard]
    D --> H[Correlation<br/>Analysis]
    H --> G
```

Daily flow: `initialize_database` -> `ingest_reddit_posts` ->
`analyze_sentiment_and_tickers` -> `ingest_stock_prices`.

## Database schema

Four tables with proper foreign keys and indexes:

- **`reddit_posts`** — raw post metadata
- **`sentiment_analysis`** — per-post VADER + ML scores (1:1 with posts)
- **`ticker_mentions`** — extracted ticker symbols (N:1 with posts)
- **`stock_prices`** — daily OHLCV + computed daily return (composite PK on `ticker, date`)

## Model evaluation

The project uses **two** complementary sentiment approaches:

1. **VADER** — rule-based, extended with a finance-specific lexicon
   (`bullish`, `bearish`, `moon`, `tendies`, `dump`, etc.)
2. **TF-IDF + Logistic Regression** — trained on a small labeled seed
   dataset (~200 examples)

Head-to-head on a stratified 80/20 split of the labeled data:

| Model                       | Test accuracy | 5-fold CV accuracy |
|-----------------------------|---------------|--------------------|
| VADER (rule-based)          | **0.825**     | n/a (no training)  |
| TF-IDF + Logistic Regression| 0.500         | 0.591 +/- 0.040    |

**On this dataset size, VADER wins.** This is a real finding, not a
limitation to hide — for domains where good lexicons exist, lexicon
methods can outperform classical ML when training data is scarce. To
beat the lexicon baseline we'd need either (a) substantially more
labeled data, or (b) transformer-based embeddings (FinBERT, financial
sentence transformers).

The pipeline computes and stores **both** scores per post so downstream
analysis can choose its signal. See `data/confusion_matrix_vader.png` and
`data/confusion_matrix_ml.png` for per-class breakdowns.

Reproduce with:
```bash
python scripts/evaluate_models.py
```

## Sentiment-to-return correlation

For each ticker, the dashboard computes the Pearson correlation between
day-`t` average sentiment and day-`(t+1)` price return — the question
of "does Reddit sentiment lead price?" See `src/analysis.py`.

## Setup

### 1. Clone and install

```bash
git clone https://github.com/Ashrithkavva/Stock-Sentiment-Tracker.git
cd Stock-Sentiment-Tracker

python -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Start PostgreSQL

```bash
docker compose up -d
```

This brings up Postgres on port 5432 with the credentials from
`.env.example`.

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env with your Reddit credentials (optional - sample data works without them)
```

To get Reddit credentials: register a "script" app at
[reddit.com/prefs/apps](https://www.reddit.com/prefs/apps).

### 4. Run the pipeline

**Option A: offline with bundled sample data** (no Reddit API needed)
```bash
python scripts/run_pipeline.py --sample-data
```

**Option B: live Reddit data**
```bash
python scripts/run_pipeline.py
```

### 5. Train the ML model (optional)

```bash
python scripts/train_model.py
```

### 6. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

### 7. (Optional) Run with Airflow

```bash
export AIRFLOW_HOME=$(pwd)/airflow_home
airflow standalone
```

The DAG is at `dags/sentiment_etl_dag.py` and appears as
`reddit_stock_sentiment_etl` in the Airflow UI.

## Tests

```bash
pytest
```

Currently 19 tests covering ticker extraction edge cases, VADER lexicon
extensions, and end-to-end pipeline logic.

## Project layout

```
.
|-- src/                        Python package
|   |-- config.py               environment + tuning
|   |-- database.py             Postgres DAL + schema
|   |-- reddit_client.py        PRAW wrapper
|   |-- ticker_extractor.py     ticker detection
|   |-- vader_analyzer.py       VADER + finance lexicon
|   |-- sentiment_model.py      TF-IDF + LogReg
|   |-- price_data.py           yfinance ingestion
|   |-- pipeline.py             ETL orchestration
|   `-- analysis.py             sentiment-price correlation
|-- dags/sentiment_etl_dag.py   Airflow DAG
|-- scripts/                    runnable entry points
|   |-- run_pipeline.py
|   |-- train_model.py
|   `-- evaluate_models.py
|-- dashboard/app.py            Streamlit UI
|-- tests/                      pytest unit tests
|-- data/                       sample data + eval outputs
|-- docker-compose.yml          Postgres dev environment
|-- requirements.txt
`-- README.md
```

## Design decisions

- **Why both VADER and ML?** Lexicon and ML have different failure modes.
  Storing both lets us A/B them, and either can be the canonical signal
  depending on the use case.
- **Why a whitelist of tickers?** Reddit text is full of acronyms (CEO,
  IPO, USA) that pattern-match a ticker but aren't one. A whitelist plus
  blacklist gives much higher precision than regex alone — empirically,
  the false-positive rate drops by >90%.
- **Why store sentiment scores per post (not aggregated)?** Cheap to
  store; expensive to recompute. Aggregations are computed at query time
  with SQL.
- **Why Airflow instead of cron?** Built-in retries, backfills, task
  dependency management, and a UI. Cron would also work for the toy
  schedule used here, but the abstraction matches the production pattern.

## Limitations / future work

- ML model needs more labeled data or a better feature representation
  (FinBERT, sentence-transformers) to beat VADER
- Comments-level ingestion would meaningfully increase the signal density
- Backfill via Pushshift archives would let us evaluate predictive
  correlation over years rather than weeks
- Stream-style ingestion (PRAW's `submission.stream`) would replace daily
  batches with near-real-time updates

## License

MIT — see `LICENSE`.
