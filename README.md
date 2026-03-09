# Applied Machine Learning: Regression, Classification and Model Selection

**AIMS Ghana — 2025**
*Ounimborbitibou Djabon*
[![GitHub](https://img.shields.io/badge/GitHub-djabelo712-blue?logo=github)](https://github.com/djabelo712)

---

## Overview

This repository contains two hands-on machine learning projects completed as part of the MSc in Mathematical Sciences at the African Institute for Mathematical Sciences (AIMS Ghana) in 2025. Together, they cover the two fundamental pillars of supervised learning: **regression** (fitting continuous data) and **classification** (predicting discrete categories).

All implementations are done in Python using NumPy, Matplotlib, and Scikit-learn, with a strong emphasis on understanding what happens mathematically under the hood before reaching for high-level library calls.

---

## Repository Structure

```
ml-supervised-learning/
│
├── notebooks/
│   ├── 01_regression_model_selection.ipynb   # Polynomial regression, basis functions, regularization, cross-validation
│   └── 02_classification.ipynb               # Logistic regression, SVM, KNN, Decision Tree
│
├── data/
│   ├── gabor_data.out        # 1D dataset used for regression experiments
│   ├── data.out              # Secondary regression dataset
│   └── ex2data1.txt          # University admissions dataset for classification
│
├── images/                   # Figures exported from notebooks (optional)
│
├── .gitignore
└── README.md
```

---

## Project 1 — Regression and Model Selection

**Notebook:** `notebooks/01_regression_model_selection.ipynb`

### Problem

Given a noisy 1D dataset (`gabor_data.out`), the goal is to find the model that best explains the data — without overfitting or underfitting. This is a classic problem at the heart of statistical learning theory.

### Methods Implemented

#### 1. Polynomial Regression
- Built the Vandermonde design matrix from scratch using NumPy
- Solved the normal equations analytically: $\hat{\theta} = (X^T X)^{-1} X^T y$
- Compared polynomial degrees from 2 to 22 and observed overfitting behaviour

#### 2. Train/Validation Split
- Split the dataset into 80% training and 20% validation
- Plotted training error and test error as a function of polynomial degree
- Identified the bias-variance tradeoff: training error decreases monotonically with degree while test error has a minimum

#### 3. K-Fold Cross Validation
- Implemented K-fold cross-validation from scratch (without Scikit-learn)
- Used 5 folds to estimate generalisation error for each polynomial degree
- Selected the optimal degree based on mean validation MSE

#### 4. Ridge Regularization (L2)
- Extended the normal equations to include an L2 penalty: $\hat{\theta} = (X^T X + \lambda I)^{-1} X^T y$
- Studied the effect of varying $\lambda$ from $10^{-5}$ to $10^2$
- Showed that large $\lambda$ pushes all weights toward zero (underfitting), while $\lambda \approx 0$ recovers the unregularized solution

#### 5. Gaussian Basis Functions
- Replaced the polynomial basis with Gaussian radial basis functions: $h_k(x) = \exp\{-(x - \mu_k)^2 / 2\sigma^2\}$
- Fixed centers $\mu_k$ and varied the bandwidth $\sigma$
- Identified optimal $\sigma$ by comparing MSE values

#### 6. Radial Basis Functions (RBF)
- Implemented a fully data-driven RBF model: $\hat{f}(x) = \sum_i \theta_i \exp\{-(s \|x - x_i\|)^2\}$
- The design matrix uses all training points as centers
- Fitted and visualised the resulting interpolation

### Key Results

| Model | Optimal Parameters | Training MSE |
|---|---|---|
| Polynomial | Degree ≈ 6 (cross-validated) | Low |
| Ridge Regularized | $\lambda \in [10^{-5},\ 1]$ | Stable |
| Gaussian Basis | $\sigma \approx 1$ to 2 | Low |
| RBF | $s = 0.5$ | Very low (interpolation) |

**Main takeaway:** A degree-6 polynomial with cross-validation or a regularized high-degree polynomial both generalise well. Without regularization or cross-validation, high-degree polynomial models overfit severely despite having near-zero training error.

---

## Project 2 — Binary Classification

**Notebook:** `notebooks/02_classification.ipynb`

### Problem

Given a dataset of student exam scores (`ex2data1.txt`), predict whether a student was admitted to university (binary label: 0 or 1). This is a classic two-class classification benchmark.

### Dataset

- 100 samples, 2 features (Exam 1 score, Exam 2 score), 1 binary label
- Classes are roughly linearly separable — ideal for studying linear vs non-linear decision boundaries

### Methods Implemented

#### 1. Logistic Regression (from scratch)
- Implemented gradient descent manually: $w \leftarrow w - \alpha \nabla \mathcal{L}(w)$
- Used the sigmoid activation: $\sigma(z) = \frac{1}{1 + e^{-z}}$
- Computed and reported: accuracy, precision, recall, F1-score, and confusion matrix

#### 2. Logistic Regression (Scikit-learn)
- Used `sklearn.linear_model.LogisticRegression` with L-BFGS solver
- Visualised the decision boundary using `DecisionBoundaryDisplay`
- Tested a new point (Exam 1 = 45, Exam 2 = 85) with probability output

#### 3. Support Vector Machine (SVM)
- Used a linear kernel SVM (`sklearn.svm.SVC`, `kernel='linear'`, `C=1.0`)
- Plotted the decision boundary and support vectors
- Compared performance metrics against logistic regression

#### 4. K-Nearest Neighbours (KNN)
- Used `sklearn.neighbors.KNeighborsClassifier` with $k = 5$
- Visualised the non-linear decision boundary
- Discussed the effect of $k$ on model complexity

#### 5. Decision Tree
- Used `sklearn.tree.DecisionTreeClassifier` with `max_depth=3`
- Visualised the piecewise-constant decision boundary
- Discussed the effect of tree depth on overfitting

#### 6. Manual Evaluation Metrics
- Implemented accuracy, precision, recall, and F1-score from scratch using TP/TN/FP/FN counts
- Verified results against Scikit-learn's `metrics` module

### Results Summary

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression (sklearn) | ~89% | ~90% | ~92% |
| SVM (linear kernel) | ~89% | ~88% | ~92% |
| KNN ($k=5$) | ~91% | ~90% | ~93% |
| Decision Tree (depth=3) | ~88% | ~87% | ~90% |

**Main takeaway:** All four classifiers achieve similar performance on this linearly separable dataset. Logistic regression and SVM produce clean linear boundaries, while KNN and Decision Tree learn slightly non-linear boundaries. The manual gradient descent implementation of logistic regression produces results consistent with the Scikit-learn implementation, validating the correctness of the from-scratch code.

---

## How to Run

### Requirements

```bash
pip install numpy matplotlib scikit-learn jupyter
```

### Launch

```bash
git clone https://github.com/djabelo712/ml-supervised-learning.git
cd ml-supervised-learning
jupyter notebook
```

Open the notebooks in the `notebooks/` folder in order. Make sure the data files in `data/` are present before running the regression notebook.

---

## Concepts Covered

- Supervised learning fundamentals
- Design matrices and the normal equations
- Bias-variance tradeoff
- Cross-validation (K-fold, from scratch)
- L2 regularization (Ridge regression)
- Polynomial and Gaussian basis function regression
- Logistic regression with gradient descent (from scratch)
- SVM, KNN, Decision Trees (Scikit-learn)
- Classification metrics: accuracy, precision, recall, F1-score, confusion matrix

---

## Author

**Ounimborbitibou Djabon**
MSc Mathematical Sciences, AIMS Ghana (Mastercard Foundation Scholar)
Master's in Theoretical Physics, University of Lomé, Togo

📧 djabon@aims.edu.gh
🔗 [github.com/djabelo712](https://github.com/djabelo712)

---

*These projects were completed as part of the AIMS Ghana MSc curriculum in 2025. The datasets used are standard academic benchmarks.*
