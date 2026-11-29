# Customer Churn Prediction Using ANN

A complete end-to-end machine learning project that predicts whether a bank customer is likely to leave the bank. The project uses an Artificial Neural Network built with TensorFlow and Keras, preprocessing objects saved using Pickle, and an interactive Streamlit web application.

## Project Overview

Customer churn prediction helps banks identify customers who may close their accounts or stop using banking services. This project trains an Artificial Neural Network using customer demographic, financial, and account information.

The trained model is used to estimate the probability of customer churn. A Streamlit interface allows users to enter customer information and receive an immediate prediction.

## Features

- Binary classification using an Artificial Neural Network
- Customer demographic and account data preprocessing
- Label encoding for gender
- One-hot encoding for geography
- Feature scaling using `StandardScaler`
- Training and validation using TensorFlow/Keras
- Early stopping to reduce overfitting
- Hyperparameter tuning using GridSearchCV and SciKeras
- TensorBoard experiment logging
- Interactive Streamlit prediction interface
- Saved model and preprocessing artifacts

## Dataset

The project uses the `Churn_Modelling.csv` dataset.

### Dataset Columns

| Column | Description |
|---|---|
| RowNumber | Row identifier |
| CustomerId | Unique customer identifier |
| Surname | Customer surname |
| CreditScore | Customer credit score |
| Geography | Customer location |
| Gender | Customer gender |
| Age | Customer age |
| Tenure | Number of years as a customer |
| Balance | Account balance |
| NumOfProducts | Number of bank products used |
| HasCrCard | Whether the customer has a credit card |
| IsActiveMember | Whether the customer is an active member |
| EstimatedSalary | Customer estimated salary |
| Exited | Target variable: 1 for churn and 0 for retained |

Columns such as `RowNumber`, `CustomerId`, and `Surname` are excluded during model training because they do not represent useful predictive features.

## Technologies Used

- Python
- NumPy
- Pandas
- TensorFlow
- Keras
- Scikit-learn
- SciKeras
- Streamlit
- TensorBoard
- Matplotlib
- Pickle

## Project Structure

```text
customer-churn-prediction-ann/
│
├── app.py
├── model.h5
├── scaler.pkl
├── label_encoder_gender.pkl
├── onehot_encoder_geo.pkl
├── Churn_Modelling.csv
├── requirements.txt
├── 1_experiments.ipynb
├── 2_prediction.ipynb
├── hyperparametertuningann.ipynb
└── logs/
```

## Model Architecture

The main Artificial Neural Network has the following structure:

- Input layer based on the processed customer features
- Dense hidden layer with 64 neurons and ReLU activation
- Dense hidden layer with 32 neurons and ReLU activation
- Single-neuron output layer with sigmoid activation
- Binary cross-entropy loss function
- Adam optimizer
- Accuracy as the evaluation metric

The sigmoid output returns a value between 0 and 1, representing the probability of customer churn.

A customer is classified as:

- **Likely to churn** when the predicted probability is greater than `0.5`
- **Likely to remain** when the predicted probability is `0.5` or lower

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/customer-churn-prediction-ann.git
cd customer-churn-prediction-ann
```

### 2. Create a Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### macOS or Linux

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

## Application Workflow

1. The user selects a geography and gender.
2. The user enters age, credit score, balance, tenure, salary, and account information.
3. Gender is transformed using the saved label encoder.
4. Geography is transformed using the saved one-hot encoder.
5. The combined input features are standardized using the saved scaler.
6. The trained ANN model predicts the probability of churn.
7. Streamlit displays the probability and prediction result.

## Running the Notebooks

Start Jupyter Notebook or JupyterLab:

```bash
jupyter notebook
```

Open and run:

- `1_experiments.ipynb` for the initial ANN experiment
- `2_prediction.ipynb` for prediction experiments
- `hyperparametertuningann.ipynb` for hyperparameter tuning

## TensorBoard

TensorBoard logs are stored inside the `logs` directory. To visualize training metrics, run:

```bash
tensorboard --logdir logs
```

## Training Details

The experiments use:

- Train-test data splitting
- Feature scaling
- Binary cross-entropy loss
- Adam optimization
- ReLU activation in hidden layers
- Sigmoid activation in the output layer
- Early stopping based on validation loss
- Saved best model weights
- TensorBoard callbacks

## Input Features

The Streamlit application collects:

- Geography
- Gender
- Age
- Credit score
- Account balance
- Estimated salary
- Tenure
- Number of products
- Credit card ownership
- Active member status

## Saved Artifacts

- `model.h5` — trained Keras ANN model
- `scaler.pkl` — fitted `StandardScaler`
- `label_encoder_gender.pkl` — fitted gender label encoder
- `onehot_encoder_geo.pkl` — fitted geography one-hot encoder

## Example Prediction

The application displays output in the following format:

```text
Churn Probability: 0.72
The customer is likely to churn.
```

The probability threshold can be adjusted if the model needs to prioritize recall or precision for a specific business objective.

## Model Limitations

- The model is trained on a specific historical banking dataset.
- Predictions may not generalize to customers from other regions or banks.
- The default threshold is `0.5`.
- Model performance should be revalidated with recent customer data.
- Non-technical factors and future account behavior are not included.

## Requirements

The dependencies are listed in `requirements.txt`:

```text
tensorflow
pandas
numpy
scikit-learn
tensorboard
matplotlib
streamlit
scikeras
```

## Author

**Paresh Patil**

Machine Learning and Deep Learning Enthusiast
