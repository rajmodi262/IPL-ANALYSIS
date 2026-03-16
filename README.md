# 🏏 IPL Data Analysis & Player Performance Prediction

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-1.5%2B-150458?logo=pandas)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?logo=scikit-learn)
![BeautifulSoup](https://img.shields.io/badge/BeautifulSoup4-Web%20Scraping-green)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

An end-to-end **IPL (Indian Premier League) Cricket Data Analysis** project covering web scraping, data preprocessing, exploratory data analysis, and a **machine learning model to predict player run scores**. All data is scraped from [howstat.com](https://www.howstat.com) and covers **1,122 IPL matches** with **260,000+ ball-by-ball deliveries**.

---

## 📋 Table of Contents

- [About the Project](#about-the-project)
- [Dataset Overview](#dataset-overview)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Installation](#installation)
- [Usage](#usage)
- [ML Model](#ml-model)
- [Visualizations](#visualizations)
- [Technologies Used](#technologies-used)

---

## 📖 About the Project

This project builds a complete data science pipeline for IPL cricket analytics:

1. **Scrape** match, batting, and bowling scorecards from the web
2. **Clean & preprocess** the raw data for analysis
3. **Visualize** player and team performance trends
4. **Predict** how many runs a batsman will score based on ground and opposition using Machine Learning

---

## 📦 Dataset Overview

| File | Description | Rows |
|------|-------------|------|
| `ipl_matches.csv` | Raw scraped match data | 1,122 |
| `cleaned_match_data.csv` | Cleaned match data with derived columns | 1,122 |
| `ipl_batting_data.csv` | Raw batting scorecards | — |
| `cleaned_batting_data.csv` | Cleaned batting data | 17,111 |
| `ipl_bowling_data.csv` | Raw bowling scorecards | — |
| `cleaned_bowling_data.csv` | Cleaned bowling data | 13,169 |
| `deliveries.csv` | Ball-by-ball delivery data | 260,920 |
| `matches.csv` | Supplementary match reference data | — |

### Key Columns

**Match Data:**
`ID`, `Date`, `Teams`, `Ground`, `Season`, `Winner`, `Margin`, `Team1`, `Team2`, `Day_of_Week`, `Month`, `Year`

**Batting Data:**
`Player`, `Runs`, `Balls`, `4s`, `6s`, `SR` (Strike Rate), `Dismissal`, `Wicket_Taker`, `MatchID`, `Team`

**Bowling Data:**
`Player`, `Overs`, `Runs`, `Wickets`, `ER` (Economy Rate), `MatchID`, `Team`

**Deliveries Data:**
`match_id`, `inning`, `batting_team`, `bowling_team`, `over`, `ball`, `batter`, `bowler`, `batsman_runs`, `extra_runs`, `total_runs`, `is_wicket`, `player_dismissed`, `dismissal_kind`

---

## 📁 Project Structure

```
ipl-data-analysis/
│
├── Extraction.ipynb            # Web scraping from howstat.com
├── Preprocess.ipynb            # Data cleaning, EDA & ML model
├── tutorial.ipynb              # Quick reference/tutorial notebook
│
├── ipl_matches.csv             # Raw match data (scraped)
├── ipl_batting_data.csv        # Raw batting scorecards (scraped)
├── ipl_bowling_data.csv        # Raw bowling scorecards (scraped)
│
├── cleaned_match_data.csv      # Cleaned match data
├── cleaned_batting_data.csv    # Cleaned batting data
├── cleaned_bowling_data.csv    # Cleaned bowling data
│
├── matches.csv                 # Supplementary match data
├── deliveries.csv              # Ball-by-ball delivery data
│
└── README.md
```

---

## 🔄 Pipeline

```
Step 1: Web Scraping (Extraction.ipynb)
        ↓
  Scrape season links from howstat.com
  → Scrape match list for each IPL season
  → Scrape batting & bowling scorecards per match
  → Save: ipl_matches.csv, ipl_batting_data.csv, ipl_bowling_data.csv

Step 2: Data Cleaning & Preprocessing (Preprocess.ipynb)
        ↓
  Handle missing values (Runs, Balls, SR, Wickets, ER)
  → Parse & engineer date features (Day, Month, Year)
  → Split Teams column into Team1 / Team2
  → Extract Winner & Margin from Result column
  → Save: cleaned_match_data.csv, cleaned_batting_data.csv, cleaned_bowling_data.csv

Step 3: Exploratory Data Analysis (Preprocess.ipynb)
        ↓
  Batting: Top run scorers, strike rates, boundaries
  → Bowling: Top wicket takers, economy rates
  → Match: Team win counts, season trends, venue analysis

Step 4: ML Model — Player Runs Prediction (Preprocess.ipynb)
        ↓
  Features: Player, Ground, Opposition
  → Model: Random Forest Regressor
  → Evaluation: MAE, Cross-Validation
  → Save: trained model with joblib
```

---

## ⚙️ Installation

**1. Clone the repository**
```bash
git clone https://github.com/your-username/ipl-data-analysis.git
cd ipl-data-analysis
```

**2. Create a virtual environment (recommended)**
```bash
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

If `requirements.txt` is not present, install manually:
```bash
pip install requests beautifulsoup4 pandas numpy matplotlib seaborn scikit-learn joblib jupyter
```

---

## 🚀 Usage

### Step 1 — Scrape Data
> ⚠️ Skip this step if you already have the CSV files.

```bash
jupyter notebook Extraction.ipynb
```
Run all cells to scrape match, batting, and bowling data from howstat.com.
This may take several minutes due to network requests.

### Step 2 — Preprocess, Visualize & Model
```bash
jupyter notebook Preprocess.ipynb
```
Run all cells to:
- Clean the scraped data
- Generate EDA visualizations
- Train and evaluate the runs prediction model

---

## 🤖 ML Model

### Goal
Predict the number of runs a batsman will score based on:
- **Player** (encoded)
- **Ground** (venue)
- **Opposition** (opposing team)

### Approach

| Step | Detail |
|------|--------|
| Algorithm | Random Forest Regressor |
| Encoding | Label Encoding for Player, Ground, Opposition |
| Split | Train / Test split |
| Evaluation | Mean Absolute Error (MAE) + Cross-Validation |
| Export | Saved with `joblib` |

### Training Snippet
```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, predictions):.2f}")
```

---

## 📊 Visualizations

The following charts are generated in `Preprocess.ipynb`:

**Batting Analysis**
- Top 10 Run Scorers (all time)
- Strike Rate distribution
- Boundary (4s & 6s) frequency

**Bowling Analysis**
- Top Wicket Takers
- Economy Rate comparison
- Runs conceded distribution

**Match Analysis**
- Matches won by each team (bar chart)
- Wins per season trend
- Venue-wise match distribution
- Win margin analysis (runs vs wickets)

---

## 🛠️ Technologies Used

| Library | Purpose |
|---------|---------|
| `requests` | HTTP requests for web scraping |
| `BeautifulSoup4` | HTML parsing & scraping |
| `pandas` | Data loading, cleaning & manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Static data visualization |
| `seaborn` | Statistical plots & styling |
| `scikit-learn` | ML model, label encoding, evaluation |
| `joblib` | Model serialization |
| `jupyter` | Interactive notebook environment |

---

## 🔮 Future Improvements

- Add more features to the ML model (player historical averages, recent form, toss result)
- Build a wicket prediction model for bowlers
- Deploy as a web app using Streamlit or Flask
- Extend analysis to IPL 2024 / 2025 seasons

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- Data Source: [HowStat Cricket Statistics](https://www.howstat.com/Cricket/Statistics/Series/SeriesListMenu.asp#IPLs)
- Ball-by-ball delivery data: [Cricsheet](https://cricsheet.org/)
- IPL — Indian Premier League, organized by BCCI
