# PDS_MAIDS2026_Adi_c7736003

Repository for **Programming for Data Science (PDS)** — Masters in Artificial Intelligence and Data Science (2026–2027), Leeds Beckett University.

## Author & About Me

* **Name:** Aditya Bhise
* **Student ID:** c7736003 / 77736003
* **Course:** Masters in Artificial Intelligence and Data Science (2026–2027)
* **University:** Leeds Beckett University

I'm a Masters student in Artificial Intelligence and Data Science at Leeds Beckett University. I'm mostly interested in neural networks, deep learning, machine learning, and natural language processing (NLP). This repository holds my university assessments and the projects I've built.

---

## Final AI Project

* **Project Title:** Financial Fraud Detection Using Machine Learning and Gradio
* **Outcome:** Cleaned the PaySim financial transactions dataset (`24,192 rows`), compared Logistic Regression, Decision Tree, and a tuned Random Forest classifier, and deployed the best model (Random Forest, `98.26%` accuracy, `0.9745` F1-score) in a Gradio web app for single and batch fraud predictions.

---

## Repository Structure

```text
PDS_MAIDS2026_Adi_c7736003/
├── week_01/
│   ├── code_quality.py              # PEP 8 code quality & Python foundations
│   └── week1_partB_builtin_data.py  # Built-in dataset exploration (iris)
├── week_02/
│   ├── week_2_part_1.py             # NumPy arrays, vectorisation, indexing & slicing
│   └── week_2_part_2.py             # Student performance analytics case study
├── week_03/
│   ├── week_3_part_1.py             # Pandas selection, filtering & groupby (tips)
│   └── week_3_part_2.py             # Titanic passenger survival analysis
├── week_04/
│   ├── week_4_part_1.py             # Mean, median, mode, std, skewness, normal dist & correlation
│   └── week_4_part_2.py             # Outliers, exam score simulation & analyst summary
├── week_05/
│   └── week_5_recap.py              # Reading week terminology recap (Weeks 1–4)
├── week_06/
│   ├── week_6_part_1.py             # Data preprocessing & cleaning
│   └── week_6_part_2.py             # Data visualisation (matplotlib & seaborn)
├── week_07/
│   ├── week_7_part_1.py             # Pandas DataFrames & dirty data handling
│   └── week_7_part_2.py             # Data preprocessing & cleaning case study
├── week_08/
│   ├── week_8_part_1.py             # Simple linear regression (weight-height & salary)
│   └── week_8_part_2.py             # Student exam score prediction case study
├── week_09/
│   ├── week_9_part_1.py             # Model serialization with pickle (diabetes)
│   └── week_9_part_2.py             # Air quality linear regression & pickle
├── week_10/
│   └── week_10_part_1.py            # Gradio GUI deployment (MLPClassifier)
├── project/
│   ├── preprocess.py                # Data cleaning, negative balance fix & feature encoding
│   ├── eda.py                       # Statistical summary (MCT) & EDA visualisations
│   ├── train_model.py               # Model comparison, GridSearchCV tuning & pickle export
│   └── app.py                       # Gradio GUI (Single & Batch CSV fraud prediction)
└── README.md
```

---

## Week-by-Week Breakdown (Weeks 1–10)

* **Week 1:** PEP 8 code quality standards ([`code_quality.py`](TUTORIAL/code_quality.py)) and built-in dataset exploration ([`week1_partB_builtin_data.py`](TUTORIAL/week1_partB_builtin_data.py)).
* **Week 2:** NumPy arrays, indexing, slicing, vectorisation ([`week_2_part_1.py`](TUTORIAL/week_2_part_1.py)), and student performance analytics ([`week_2_part_2.py`](TUTORIAL/week_2_part_2.py)).
* **Week 3:** Pandas DataFrame selection, filtering, `groupby()` ([`week_3_part_1.py`](TUTORIAL/week_3_part_1.py)), and Titanic survival analysis ([`week_3_part_2.py`](TUTORIAL/week_3_part_2.py)).
* **Week 4:** Exploratory Data Analysis, measures of central tendency, skewness, normal distribution, outliers, and correlation ([`week_4_part_1.py`](TUTORIAL/week_4_part_1.py), [`week_4_part_2.py`](TUTORIAL/week_4_part_2.py)).
* **Week 5:** Mid-module consolidation recap covering Weeks 1–4 ([`week_5_recap.py`](TUTORIAL/week_5_recap.py)).
* **Week 6:** Data preprocessing, cleaning, and visualisation with `matplotlib`/`seaborn` ([`week_6_part_1.py`](TUTORIAL/week_6_part_1.py), [`week_6_part_2.py`](TUTORIAL/week_6_part_2.py)).
* **Week 7:** Modular DataFrame operations and dirty data handling (`dirtydata.csv`) ([`week_7_part_1.py`](TUTORIAL/week_7_part_1.py), [`week_7_part_2.py`](TUTORIAL/week_7_part_2.py)).
* **Week 8:** Linear Regression (`weight-height.csv`, `Salary_Data.csv`), train/test splitting, and evaluation metrics like MSE and $R^2$ ([`week_8_part_1.py`](TUTORIAL/week_8_part_1.py), [`week_8_part_2.py`](TUTORIAL/week_8_part_2.py)).
* **Week 9:** Model serialization with `pickle` on `diabetes.csv` and `AirQualityUCI.csv` ([`week_9_part_1.py`](TUTORIAL/week_9_part_1.py), [`week_9_part_2.py`](TUTORIAL/week_9_part_2.py)).
* **Week 10:** Neural network (`MLPClassifier`) classification on `diabetes.csv` with a `gradio` GUI ([`week_10_part_1.py`](TUTORIAL/week_10_part_1.py)).

---

## How to Run

### 1. Install Dependencies

```bash
pip install pandas numpy seaborn matplotlib scikit-learn gradio
```

### 2. Run the Final Project (`project/`)

```bash
cd project
python preprocess.py
python eda.py
python train_model.py
python app.py
```
