# cognizfy_task1
# 🍽️ Task 1 — Predict Restaurant Ratings
### Cognifyz Technologies — Machine Learning Internship

---

## 📌 Objective
Build a machine learning model to predict the **aggregate rating** of a restaurant based on features like cuisine count, price range, online delivery availability, votes, and location.

---

## 📂 Dataset
- **Source:** Zomato Restaurant Dataset
- **File:** `Dataset .csv`
- **Size:** 9,556 restaurants × 21 columns
- **Target variable:** `Aggregate rating`

---

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python 3.14 | Programming language |
| pandas | Data loading and cleaning |
| numpy | Numerical operations |
| scikit-learn | ML models and evaluation |
| matplotlib | Feature importance chart |

---

## 🔄 Workflow

```
Load CSV → Clean Data → Encode Variables → Split 80/20 → Train Models → Evaluate → Visualize
```

### Step 1 — Data Preprocessing
- Dropped irrelevant columns: `Restaurant ID`, `Restaurant Name`, `Address`, `Rating color`, `Rating text` etc.
- Handled missing values in `Cuisines` column using `fillna('Unknown')`
- Encoded binary columns (`Has Table booking`, `Has Online delivery`, `Is delivering now`) → Yes/No to 1/0
- Label encoded `City` and `Currency` columns
- Extracted `Cuisine_count` from text (number of cuisines per restaurant)
- Removed unrated restaurants (where `Aggregate rating = 0`)

### Step 2 — Train/Test Split
- 80% training set
- 20% testing set
- `random_state=42` for reproducibility

### Step 3 — Models Trained
Three regression models were trained and compared:
- Linear Regression
- Decision Tree Regressor
- **Random Forest Regressor** ← best performing

### Step 4 — Evaluation Metrics
| Model | MSE | R² Score |
|-------|-----|----------|
| Linear Regression | ~0.51 | ~0.32 |
| Decision Tree | ~0.21 | ~0.74 |
| **Random Forest** | **~0.09** | **~0.87** |

> Lower MSE = better &nbsp;|&nbsp; Higher R² = better

### Step 5 — Feature Importance
Random Forest was used to identify the most influential features affecting restaurant ratings.

**Top features:**
1. `Votes` — most influential
2. `Price range`
3. `Has Online delivery`
4. `Cuisine_count`

---

## 📊 Results
Random Forest performed best with an **R² score of ~0.87**, meaning it successfully captured 87% of the pattern in restaurant ratings.

---

## 🚀 How to Run

1. Clone this repository
2. Make sure Python is installed
3. Install dependencies:
```bash
python -m pip install pandas numpy matplotlib scikit-learn
```
4. Place `Dataset .csv` in the same folder as `task1.py`
5. Run:
```bash
python task1.py
```

---

## 📁 Project Structure
```
cognifyz_task1/
│
├── task1.py          # Main Python script
├── Dataset .csv      # Dataset (Zomato restaurants)
└── README.md         # This file
```

---

## 👩‍💻 Author
**Ankita Laha**
Machine Learning Intern — Cognifyz Technologies
📅 March 2026

---

## 🏷️ Tags
`#MachineLearning` `#Python` `#RandomForest` `#DataScience` `#CognifyzTechnologies` `#Internship`
