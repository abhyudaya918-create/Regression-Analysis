# Regression Analysis: Iris Species Classification

This project performs exploratory data analysis (EDA) and multi-class classification on the classic **Iris dataset** using **Logistic Regression**.

## Dataset
The dataset contains 150 samples across three species (`Iris-setosa`, `Iris-versicolor`, and `Iris-virginica`) with four features measured in centimeters:
* Sepal Length
* Sepal Width
* Petal Length
* Petal Width

## Features & Workflow
1. **Data Loading & Inspection:** Loads the dataset using `pandas` and displays summary statistics.
2. **Visualization:** Generates a scatter plot of Sepal Length vs. Sepal Width using `matplotlib`.
3. **Model Training:** Splits the data (80% training, 20% testing) and trains a `LogisticRegression` model (`max_iter=200`).
4. **Evaluation:** Outputs the accuracy score, classification report, and confusion matrix.
5. **Inference:** Predicts the species of a new sample (`[5.1, 3.5, 1.4, 0.2]`).

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com<your-username>/regression-analysis.git
   cd regression-analysis
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the script:**
   ```bash
   python src/iris_regression.py
   ```
