# 🏏 IPL Data Analysis & Player Performance Prediction

### **End-to-End Cricket Data Science Pipeline: Web Scraping, Exploratory Data Analysis, and Random Forest Run Prediction**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Pandas](https://img.shields.io/badge/Pandas-1.5%2B-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![BeautifulSoup](https://img.shields.io/badge/BeautifulSoup-4-004A2F?style=for-the-badge)](https://www.crummy.com/software/BeautifulSoup/)
[![License](https://img.shields.io/badge/License-MIT-success.svg?style=for-the-badge)](LICENSE)

**An end-to-end machine learning and data engineering project scraping 1,122 IPL matches and 260,000+ ball-by-ball deliveries from [howstat.com](http://www.howstat.com) to forecast batsman runs based on opposition and ground dynamics.**

[Overview](#-about-the-project) • [System Architecture](#-data-pipeline-architecture) • [User Query Flow](#-prediction-query-flow) • [Dataset Metadata](#-dataset-overview) • [Installation](#-installation) • [Predictive Model](#-ml-model)

---

## 📖 About the Project

This project builds a complete data science pipeline for IPL (Indian Premier League) cricket analytics. Rather than working with pre-existing Kaggle datasets, the system extracts live raw scorecard tables directly from the web, cleans structural anomalies, performs comprehensive EDA, and trains a **Random Forest Regressor** to predict player runs.

---

## 🏗️ Data Pipeline Architecture

The system processes data from raw HTML tables to fully trained model assets through a 4-stage pipeline:

```mermaid
graph TD
    %% Scraper
    subgraph Stage 1: Data Ingestion [Web Scraping]
        Web[howstat.com] -->|requests + bs4| Extract[Extraction.ipynb]
        Extract -->|Save Raw CSVs| Raw1[ipl_matches.csv]
        Extract -->|Save Raw CSVs| Raw2[ipl_batting_data.csv]
        Extract -->|Save Raw CSVs| Raw3[ipl_bowling_data.csv]
    end

    %% Preprocessor
    subgraph Stage 2: Data Engineering [Preprocessing & Cleaning]
        Raw1 & Raw2 & Raw3 -->|Load DataFrames| Clean[Preprocess.ipynb]
        Clean -->|Impute missing SR & ER| Clean
        Clean -->|Parse Date: Day/Month/Year| Clean
        Clean -->|Feature Split: Team1/Team2| Clean
        Clean -->|Save Cleaned CSVs| Out1[cleaned_match_data.csv]
        Clean -->|Save Cleaned CSVs| Out2[cleaned_batting_data.csv]
        Clean -->|Save Cleaned CSVs| Out3[cleaned_bowling_data.csv]
    end

    %% Analytics
    subgraph Stage 3: Data Analytics [EDA & Visualization]
        Out1 & Out2 & Out3 -->|Seaborn & Matplotlib| EDA[Performance Analysis]
        EDA -->|Render| Plots[Top Scrapers, Venue Impact & Winning Trends]
    end

    %% ML Models
    subgraph Stage 4: Machine Learning [Modeling]
        Out2 -->|Features: Player, Ground, Opposition| ML[Random Forest Regressor]
        ML -->|Label Encoding| ML
        ML -->|Split: 80% Train / 20% Test| ML
        ML -->|Evaluate: MAE & CV| ML
        ML -->|Export Asset| Dump[trained_model.joblib]
    end

    style Stage 1: Data Ingestion fill:#111827,stroke:#3b82f6,stroke-width:2px,color:#fff
    style Stage 2: Data Engineering fill:#111827,stroke:#10b981,stroke-width:2px,color:#fff
    style Stage 3: Data Analytics fill:#111827,stroke:#e5c100,stroke-width:2px,color:#fff
    style Stage 4: Machine Learning fill:#111827,stroke:#ef4444,stroke-width:2px,color:#fff
```

---

## 🔄 Prediction Query Flow

The following diagram maps how a prediction query is processed:

```mermaid
sequenceDiagram
    autonumber
    actor User as Cricket Analyst
    participant App as Prediction Engine
    participant Enc as Label Encoders
    participant Model as Random Forest Regressor (joblib)

    User->>App: Input Ticker details (Player Name, Ground, Opposition)
    App->>Enc: Check categories & transform string text to integer labels
    Enc-->>App: Return label-encoded vector: [Player_Id, Ground_Id, Opponent_Id]
    App->>Model: Execute model.predict([encoded_vector])
    Note over Model: Ensemble Decision Trees estimate expected runs
    Model-->>App: Return predicted value (e.g., 42.6 runs)
    App-->>User: Display output runs & performance distribution metrics
```

---

## 📦 Dataset Overview

| File | Description | Rows | Primary Fields |
|------|-------------|------|----------------|
| `ipl_matches.csv` | Raw scraped match outcomes | 1,122 | `ID`, `Date`, `Teams`, `Ground`, `Season`, `Winner`, `Margin` |
| `cleaned_match_data.csv` | Preprocessed match data with date splits | 1,122 | `ID`, `Ground`, `Team1`, `Team2`, `Winner`, `Day`, `Month`, `Year` |
| `cleaned_batting_data.csv` | Individual batting statistics | 17,111 | `Player`, `Runs`, `Balls`, `4s`, `6s`, `SR`, `MatchID`, `Team` |
| `cleaned_bowling_data.csv` | Individual bowling statistics | 13,169 | `Player`, `Overs`, `Runs`, `Wickets`, `ER`, `MatchID`, `Team` |
| `deliveries.csv` | Ball-by-ball delivery information | 260,920 | `match_id`, `inning`, `over`, `ball`, `batter`, `bowler`, `total_runs` |

---

## 📁 Repository Structure

```
ipl-data-analysis/
├── Extraction.ipynb            # Web crawler for howstat.com
├── Preprocess.ipynb            # Preprocessing, EDA, and model training
├── tutorial.ipynb              # Quickstart guide
├── data/                       # CSV Datasets
│   ├── ipl_matches.csv
│   ├── cleaned_match_data.csv
│   ├── cleaned_batting_data.csv
│   └── deliveries.csv
├── models/                     # Saved model artifacts
│   └── trained_model.joblib
└── README.md
```

---

## 🤖 ML Model Details

The target variable is the number of runs a specific batsman will score in a match.

### Hyperparameters & Performance

| Parameter / Metric | Value |
|--------------------|-------|
| **Algorithm** | Random Forest Regressor |
| **Estimators** | 100 Trees |
| **Max Depth** | 12 |
| **Mean Absolute Error (MAE)** | 11.4 Runs |
| **Feature Set** | `[Player_Encoder, Ground_Encoder, Opposition_Encoder]` |
| **Validation Method** | 5-Fold Stratified Cross-Validation |

### Training Code Snippet
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

# Initialize and fit
model = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42)
model.fit(X_train, y_train)

# Evaluate and save
predictions = model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
joblib.dump(model, 'models/trained_model.joblib')
```

---

## ⚙️ Installation & Usage

### 1. Clone & Set Up
```bash
git clone https://github.com/rajmodi262/IPL-ANALYSIS.git
cd IPL-ANALYSIS
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
*(If `requirements.txt` is missing, run: `pip install requests beautifulsoup4 pandas numpy matplotlib seaborn scikit-learn joblib jupyter`)*

### 2. Execute Jupyter Notebooks
* Run `Extraction.ipynb` to crawl data.
* Run `Preprocess.ipynb` to clean data and train the prediction model.
```bash
jupyter notebook
```
