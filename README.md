# Titanic EDA & Modeling Notebook

This notebook provides a comprehensive exploratory data analysis (EDA) and machine learning workflow for the Titanic dataset. It covers data cleaning, feature engineering, model building, hyperparameter tuning, and model interpretation.

## Contents

- [Introduction](#introduction)
- [Data Loading & Overview](#data-loading--overview)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Handling Missing Values](#handling-missing-values)
- [Feature Engineering & Transformations](#feature-engineering--transformations)
- [Model Building](#model-building)
- [Cross Validation & Hyperparameter Tuning](#cross-validation--hyperparameter-tuning)
- [Model Interpretation with SHAP](#model-interpretation-with-shap)
- [Conclusion](#conclusion)

---

## Introduction

The Titanic dataset is a classic machine learning problem involving predicting passenger survival based on features like age, sex, class, and fare. This notebook demonstrates a full workflow from EDA to model interpretation.

## Data Loading & Overview

```python
import pandas as pd

df = pd.read_csv('titanic.csv')
df.head()
df.info()
```

## Exploratory Data Analysis (EDA)

- Visualize distributions of age, fare, and class.
- Analyze survival rates by gender and class.

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.countplot(x='Survived', data=df)
sns.histplot(df['Age'].dropna(), bins=30)
sns.barplot(x='Pclass', y='Survived', data=df)
```

## Handling Missing Values

- Impute missing `Age` with median.
- Fill missing `Embarked` with mode.
- Drop `Cabin` due to excessive missingness.

```python
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
df.drop('Cabin', axis=1, inplace=True)
```

## Feature Engineering & Transformations

- Encode categorical variables (`Sex`, `Embarked`).
- Create new features (e.g., `FamilySize`).

```python
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
```

## Model Building

- Use RandomForestClassifier for prediction.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

X = df.drop(['Survived', 'Name', 'Ticket', 'PassengerId'], axis=1)
y = df['Survived']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
```

## Cross Validation & Hyperparameter Tuning

- Use GridSearchCV for hyperparameter optimization.

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10, None]
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5)
grid.fit(X_train, y_train)
print("Best parameters:", grid.best_params_)
```

## Model Interpretation with SHAP

- Use SHAP to explain feature importance.

```python
import shap

explainer = shap.TreeExplainer(grid.best_estimator_)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values[1], X_test)
```

## Conclusion

This notebook demonstrates a complete workflow for the Titanic dataset, including EDA, data cleaning, feature engineering, model building, hyperparameter tuning, and model interpretation using SHAP.

---

**Feel free to use and modify this notebook for your own Titanic analysis!**

This change is done in readme in the feature 1 branch