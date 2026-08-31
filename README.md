# 🏠 End-to-End House Price Prediction System

An end-to-end Machine Learning system for predicting house prices using the **Ames Housing Dataset**.

This project goes beyond simply training a regression model. It implements a structured ML workflow covering **data ingestion, data cleaning, exploratory data analysis, feature engineering, outlier handling, model training, evaluation, experiment tracking, pipeline orchestration, and an interactive Streamlit prediction interface**.

---

## 📌 Project Overview

House price prediction is a regression problem where the goal is to estimate the selling price of a property based on its characteristics.

In this project, the **Ames Housing Dataset** is used to build a complete machine learning workflow that takes raw housing data and transforms it into a trained prediction system.

The project includes:

- 📊 Exploratory Data Analysis
- 🧹 Missing-value handling
- 🔍 Outlier detection
- ⚙️ Feature engineering
- 🔄 Train/test data splitting
- 🤖 Linear Regression model
- 📈 Model evaluation
- 🧪 MLflow experiment tracking
- 🔧 ZenML pipeline orchestration
- 🚀 Deployment pipeline
- 🖥️ Interactive Streamlit application

---

## 🎯 Project Objectives

The main objectives of this project are to:

1. Understand and analyze the Ames Housing dataset.
2. Build a clean and reusable data preprocessing workflow.
3. Engineer useful features for house price prediction.
4. Detect and handle outliers.
5. Train a regression model.
6. Evaluate model performance using regression metrics.
7. Track ML experiments using MLflow.
8. Organize the workflow using ZenML pipelines.
9. Provide an interactive interface for making house price predictions.
10. Structure the project in a way that can be extended toward production deployment.

---

## 🧠 Machine Learning Workflow

The overall workflow follows this structure:

```text
Raw Housing Data
       │
       ▼
Data Ingestion
       │
       ▼
Missing Value Handling
       │
       ▼
Feature Engineering
       │
       ▼
Outlier Detection
       │
       ▼
Train / Test Split
       │
       ▼
Model Training
       │
       ▼
Model Evaluation
       │
       ▼
MLflow Experiment Tracking
       │
       ▼
Prediction Pipeline
       │
       ▼
Streamlit Application
       │
       ▼
Predicted House Price
```

---

## 📊 Dataset

This project uses the **Ames Housing Dataset**, which contains information about residential properties and their sale prices.

The target variable is:

```text
SalePrice
```

The dataset contains numerical features describing different aspects of a property, including:

- Overall quality
- Living area
- Lot area
- Garage area
- Basement area
- Number of bathrooms
- Number of bedrooms
- Year built
- Year remodeled
- Number of rooms
- Fireplaces
- And other property characteristics

The dataset is available in:

```text
extracted_data/AmesHousing.csv
```

The original compressed dataset is also included in:

```text
data/archive.zip
```

---

## 🔎 Exploratory Data Analysis

The project includes a dedicated EDA notebook:

```text
analysis/EDA.ipynb
```

The analysis explores:

- Dataset structure
- Data types
- Missing values
- Feature distributions
- Univariate analysis
- Bivariate analysis
- Multivariate relationships
- Relationships between features and house prices
- Potential outliers

Additional analysis utilities are available under:

```text
analysis/analyze_src/
```

---

## 🧹 Data Preprocessing

The preprocessing workflow includes several steps.

### Missing Value Handling

Missing values are handled before model training to ensure the model receives usable numerical data.

The project includes:

```text
src/handle_missing_values.py
steps/handle_missing_values_step.py
```

### Feature Engineering

Log transformation is applied to selected features to reduce skewness and improve the modeling process.

For example:

```text
Gr Liv Area
SalePrice
```

are transformed using a logarithmic transformation.

Implementation:

```text
src/feature_engineering.py
steps/feature_engineering_step.py
```

### Outlier Detection

The project includes an outlier detection stage based on statistical analysis of numerical features.

Implementation:

```text
src/outlier_detection.py
steps/outlier_detection_step.py
```

---

## 🤖 Machine Learning Model

The current implementation uses:

**Linear Regression**

Linear Regression is used as the primary regression algorithm for predicting house prices.

The model-building logic is located in:

```text
src/model_building.py
steps/model_building_step.py
```

The model is integrated with a Scikit-learn preprocessing pipeline so that preprocessing and prediction can be handled consistently.

---

## 📈 Model Evaluation

The project evaluates the trained model using regression metrics including:

### R² Score

Measures how well the model explains the variance in the target variable.

### Mean Squared Error (MSE)

Measures the average squared difference between predicted and actual values.

The evaluation logic is implemented in:

```text
src/model_evaluator.py
steps/model_evaluator_step.py
```

The evaluation workflow is integrated into the training pipeline.

> Model performance can vary depending on the preprocessing configuration, dataset version, and execution environment. Run the training pipeline to reproduce the current results.

---

## 🧪 Experiment Tracking with MLflow

**MLflow** is integrated into the project for experiment tracking.

It can be used to monitor:

- Model parameters
- Evaluation metrics
- Training runs
- Model information
- Experiment history

The project contains MLflow tracking information under:

```text
mlruns/
```

After running the training pipeline, the MLflow UI can be started using the command provided by the pipeline.

For example:

```bash
mlflow ui
```

or using the tracking URI generated by the project.

---

## 🔧 ZenML Pipelines

The project uses **ZenML** to organize the machine learning workflow into reusable pipeline steps.

### Training Pipeline

Located at:

```text
pipelines/training_pipeline.py
```

The training pipeline contains stages for:

```text
Data Ingestion
      ↓
Missing Value Handling
      ↓
Feature Engineering
      ↓
Outlier Detection
      ↓
Data Splitting
      ↓
Model Building
      ↓
Model Evaluation
```

### Deployment Pipeline

Located at:

```text
pipelines/deployment_pipeline.py
```

The deployment workflow integrates model deployment and inference through MLflow.

---

## 🖥️ Streamlit Web Application

The project also includes an interactive **Streamlit** interface.

The application allows users to enter property information and receive an estimated house price.

The interface includes inputs for features such as:

- Overall Quality
- Living Area
- Garage Cars
- Garage Area
- Total Basement Area
- First Floor Area
- Second Floor Area
- Year Built
- Year Remodeled
- Full Bathrooms
- Half Bathrooms
- Bedrooms
- Total Rooms
- Fireplaces
- Lot Area
- And additional numerical features

The application automatically processes the input and generates a predicted house price.

The Streamlit application is located at:

```text
app.py
```

### Run the Streamlit App

First, install the dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 🗂️ Project Structure

```text
prices-predictor-system/
│
├── analysis/
│   ├── analyze_src/
│   │   ├── basic_data_inspection.py
│   │   ├── bivariate_analysis.py
│   │   ├── missing_values_analysis.py
│   │   ├── multivariate_analysis.py
│   │   └── univariate_analysis.py
│   │
│   └── EDA.ipynb
│
├── data/
│   └── archive.zip
│
├── extracted_data/
│   └── AmesHousing.csv
│
├── explanations/
│   ├── factory_design_patter.py
│   ├── strategy_design_pattern.py
│   └── template_design_pattern.py
│
├── pipelines/
│   ├── training_pipeline.py
│   └── deployment_pipeline.py
│
├── src/
│   ├── data_splitter.py
│   ├── feature_engineering.py
│   ├── handle_missing_values.py
│   ├── ingest_data.py
│   ├── model_building.py
│   ├── model_evaluator.py
│   └── outlier_detection.py
│
├── steps/
│   ├── data_ingestion_step.py
│   ├── data_splitter_step.py
│   ├── dynamic_importer.py
│   ├── feature_engineering_step.py
│   ├── handle_missing_values_step.py
│   ├── model_building_step.py
│   ├── model_evaluator_step.py
│   ├── model_loader.py
│   ├── outlier_detection_step.py
│   ├── prediction_service_loader.py
│   └── predictor.py
│
├── tests/
│
├── mlruns/
│
├── app.py
├── config.yaml
├── requirements.txt
├── run_pipeline.py
├── run_deployment.py
├── sample_predict.py
└── README.md
```

---

## 🛠️ Tech Stack

| Technology       | Purpose                          |
| ---------------- | -------------------------------- |
| **Python**       | Core programming language        |
| **Pandas**       | Data manipulation                |
| **NumPy**        | Numerical computation            |
| **Scikit-learn** | Machine learning & preprocessing |
| **Matplotlib**   | Data visualization               |
| **Seaborn**      | Statistical visualization        |
| **MLflow**       | Experiment tracking              |
| **ZenML**        | ML pipeline orchestration        |
| **Streamlit**    | Interactive web application      |
| **Click**        | Command-line interfaces          |

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction-system.git
```

Move into the project directory:

```bash
cd house-price-prediction-system
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Run the Streamlit Application

```bash
streamlit run app.py
```

### Run the Training Pipeline

```bash
python run_pipeline.py
```

### Run the Deployment Pipeline

```bash
python run_deployment.py
```

To stop the local prediction service:

```bash
python run_deployment.py --stop-service
```

---

## 🔮 Making a Prediction

There are two main ways to interact with the system.

### Streamlit Interface

Launch the application:

```bash
streamlit run app.py
```

Enter the property information and click:

```text
Predict House Price
```

The application will return an estimated selling price.

### Prediction Script

The project also includes:

```text
sample_predict.py
```

which can be used for testing prediction functionality from Python.

---

## 🧩 Design Patterns

The project also contains examples of software design patterns used to demonstrate how machine learning systems can be structured using reusable software engineering concepts.

Examples include:

- Factory Pattern
- Strategy Pattern
- Template Pattern

These examples can be found in:

```text
explanations/
```

---

## 🧪 Testing

The project contains a dedicated testing directory:

```text
tests/
```

Testing can be expanded as additional pipeline components and prediction functionality are introduced.

---

## 🚀 Future Improvements

Possible future improvements include:

- [ ] Add additional regression algorithms
- [ ] Hyperparameter optimization
- [ ] Compare multiple models automatically
- [ ] Improve feature selection
- [ ] Add automated model promotion
- [ ] Add prediction confidence/uncertainty information
- [ ] Add more comprehensive automated tests
- [ ] Containerize the application with Docker
- [ ] Deploy the Streamlit application to a cloud platform
- [ ] Add CI/CD automation
- [ ] Add model monitoring
- [ ] Add automated data validation

---

## 💡 Key Learning Outcomes

Through this project, I worked with concepts beyond basic model training, including:

- Building an end-to-end ML workflow
- Data preprocessing and feature engineering
- Statistical outlier detection
- Regression model evaluation
- ML experiment tracking
- Pipeline orchestration
- Model deployment concepts
- Interactive ML applications
- Structuring ML projects into reusable components

The main goal was to understand how individual machine learning steps can be connected into a complete system.

---

## 👨‍💻 Author

**Muhammad Ahsan Aftab**

Computer Science | Data Science | Machine Learning | AI

---

## ⭐ Feedback

If you find this project useful or have suggestions for improving the pipeline, feel free to open an issue or submit a pull request.

If you like the project, consider giving the repository a ⭐.
