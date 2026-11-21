I’m inspecting the application entry point and dependencies now so the setup instructions match the actual code.I have enough repository context to draft it. I’ll now create the README directly in `main`, preserving the repository’s existing structure and setup commands.# Farmer Guider AI 🌾

An interactive Streamlit application that uses **K-Means clustering** to group farming conditions by soil nutrients and environmental factors. It provides cluster-based crop suggestions, irrigation advice, fertilizer guidance, and soil-management recommendations.

> **Educational decision-support only:** Recommendations should not replace soil testing or professional agricultural advice.

## Features

- Seven-cluster K-Means model
- Interactive farmer condition analysis
- Nutrient and climate profile comparison
- Representative crop exploration
- Irrigation, fertilizer, and soil-management guidance
- PCA cluster visualization
- Elbow and silhouette analysis
- Downloadable farmer recommendation reports

## Input Parameters

| Parameter | Description |
|---|---|
| N | Nitrogen level |
| P | Phosphorus level |
| K | Potassium level |
| Temperature | Temperature in °C |
| Humidity | Relative humidity in percent |
| pH | Soil pH |
| Rainfall | Rainfall in millimeters |

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib

## Project Structure

```text
farmer-guider-ai/
├── app.py                        # Streamlit application
├── requirements.txt              # Python dependencies
├── data/
│   └── Crop_recommendation.csv   # Training dataset
├── models/
│   ├── kmeans_model.pkl          # Trained K-Means model
│   └── scaler.pkl                # Feature scaler
├── outputs/
│   ├── cluster_analysis.csv
│   ├── cluster_plot.png
│   ├── clustered_data.csv
│   ├── crop_composition.csv
│   ├── elbow_plot.png
│   ├── silhouette_plot.png
│   └── model_metrics.txt
└── src/
    ├── analyze_clusters.py
    ├── create_bonus_chart.py
    ├── explore_data.py
    ├── recommendations.py
    └── train_model.py
```

## Requirements

- Python 3.11 or newer
- `pip`
- Internet access for package installation

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/anupamlohar22/farmer-guider-ai.git
cd farmer-guider-ai
```

### 2. Create a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Application

From the repository root:

```bash
streamlit run app.py
```

Then open the local URL displayed in the terminal, normally:

```text
http://localhost:8501
```

## Application Pages

- **Farmer Advisor:** Enter soil and climate values and receive cluster-based advice.
- **Cluster Explorer:** Inspect each of the seven discovered clusters.
- **Model Insights:** View model metrics and cluster visualizations.
- **About Project:** Review the machine-learning workflow and project scope.

## Model Workflow

1. Load the crop recommendation dataset.
2. Use nitrogen, phosphorus, potassium, temperature, humidity, pH, and rainfall as inputs.
3. Exclude the crop label from clustering.
4. Standardize input features.
5. Evaluate K-Means configurations.
6. Select seven clusters.
7. Save the trained model and scaler.
8. Analyze and visualize cluster characteristics.
9. Generate recommendations through the Streamlit interface.

## Rebuild the Model

If the dataset or training parameters are changed, regenerate the model assets:

```bash
python src/train_model.py
python src/analyze_clusters.py
```

This recreates:

- `models/scaler.pkl`
- `models/kmeans_model.pkl`
- K-means plots and CSV outputs
- `outputs/model_metrics.txt`

## Explore the Dataset

To inspect the dataset shape, columns, types, missing values, duplicates, and crop distribution:

```bash
python src/explore_data.py
```

## Troubleshooting

### Module not found

Ensure the virtual environment is active and dependencies are installed:

```bash
python -m pip install -r requirements.txt
```

### Required model files are missing

Run the training and analysis scripts:

```bash
python src/train_model.py
python src/analyze_clusters.py
```

### Streamlit does not open

Start it explicitly:

```bash
python -m streamlit run app.py
```

If port `8501` is unavailable, specify another port:

```bash
streamlit run app.py --server.port 8502
```

## Important Notes

- The model performs unsupervised clustering rather than direct crop classification.
- The similarity indicator is a distance-based heuristic, not a probability or confidence score.
- Crop labels are used for interpreting clusters, not for training the K-Means model.
- PCA plots show an approximate two-dimensional representation of seven-dimensional data.

## License

No license is currently specified. All rights belong to the repository owner unless a license is added.
