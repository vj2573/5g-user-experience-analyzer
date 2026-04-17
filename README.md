# AI-Powered 5G User Experience Analyzer

This project analyzes 5G network data to classify user experience states and provides a Streamlit web app for interactive prediction.

## Project Overview

The AI-Powered 5G User Experience Analyzer uses network metrics such as signal strength, download/upload speeds, latency, jitter, battery level, temperature, connection duration, handover count, data usage, and ping measurements to predict user experience slice states.

The repository includes an exploratory notebook for analysis and model training, plus a web app for interactive inference and network experience simulation.

## Repository Structure

- `app.py` - Streamlit application for interactive user experience prediction.
- `ai-5g-analyser (1).ipynb` - Jupyter notebook containing exploratory data analysis, feature engineering, model training, and federated learning experimentation.
- `model/` - Saved model artifacts.
  - `5g_federated_slice_analyzer.pkl` - Federated slice state analyzer model and preprocessing objects used by `app.py`.

## Features

- Clean and preprocess 5G network data
- Train and evaluate models directly in the notebook
- Interactive Streamlit UI for simulating network conditions and inferring user experience
- Exploratory notebook for data visualization and federated learning experiments

## Installation

1. Clone the repository:

```bash
git clone https://github.com/vj2573/5g-user-experience-analyzer.git
cd AIIN5G
```

2. Install required Python packages:

```bash
pip install streamlit scikit-learn pandas numpy matplotlib seaborn joblib
```

> If you want to use the notebook, also install:
>
> ```bash
> pip install jupyterlab
> ```

## Usage

### Run the Streamlit app

```bash
streamlit run app.py
```

Open the local URL shown in the terminal to use the interactive analyzer.

### Model training and notebook workflow

Model training is performed inside `ai-5g-analyser (1).ipynb`, which includes data preparation, feature engineering, and federated learning experiments.

The Streamlit app uses the saved model package from `model/5g_federated_slice_analyzer.pkl` for simulation and prediction.

## Notes

- The current app loads a saved federated model artifact from `model/5g_federated_slice_analyzer.pkl`.
- The prediction logic in `app.py` currently maps the trained numeric label back to a slice state using the saved LabelEncoder.
- Update the slider defaults and label mapping in `app.py` if your dataset labels or feature ranges differ.


