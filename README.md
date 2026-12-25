# Medicare AI
## AI-Powered Medical Assistant Chatbot with Disease Prediction and Overdose Detection

Developed by Sahil Kamble

## Project Overview

Medicare AI is an educational healthcare AI research prototype that integrates machine learning, natural language processing, retrieval-augmented generation, and a locally hosted large language model.

The project explores disease prediction using synthetic clinical data, medical knowledge retrieval, medication safety screening, and interactive research visualization.

## Key Features

- AI-powered medical education chatbot
- Synthetic disease prediction across 49 diseases
- Medication overdose risk screening
- Medication label lookup using DailyMed API
- Llama 3.2-assisted medical knowledge retrieval
- Interactive Streamlit dashboard
- Machine learning performance visualization

## System Architecture

```mermaid
flowchart TD
    A[Streamlit Interface] --> B[Medical Chatbot]
    A --> C[Disease Prediction]
    A --> D[Medication Safety]
    A --> E[Medication Lookup]
    A --> F[Model Performance]
    B --> G[Safety Checks]
    G --> H[TF-IDF Retrieval]
    H --> I[Llama 3.2 Reference Selection]
    C --> J[Robust Logistic Regression]
    D --> K[Rule-Based Safety Engine]
    E --> L[DailyMed API]
    F --> M[Evaluation Reports]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.13 |
| IDE | PyCharm |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy, SciPy |
| Large Language Model | Llama 3.2 |
| Local LLM Platform | Ollama |
| Information Retrieval | TF-IDF, Cosine Similarity |
| Frontend | Streamlit |
| Visualization | Matplotlib, Seaborn, Plotly |
| Medication Information | DailyMed API |

## Dataset

The project uses DDXPlus, a research dataset presented at NeurIPS 2022 containing approximately 1.3 million synthetic patient records across 49 diseases.

Dataset sources:

- https://github.com/mila-iqia/ddxplus
- https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585

The dataset is distributed under its original CC-BY license.

## Data Processing

| Dataset | Records |
|---|---:|
| Training | 51,280 |
| Validation | 13,245 |
| Initial Testing | 13,453 |
| Additional Independent Testing | 12,068 |
| Augmented Training Examples | 256,400 |

The augmented examples are derived from the original 51,280 training records rather than representing additional unique patients.

The preprocessing pipeline generates 505 numerical features.

## Machine Learning Methodology

1. Dataset collection and sampling
2. Data cleaning
3. Exploratory data analysis
4. Feature engineering
5. Comparative model training
6. Data augmentation
7. Model optimization
8. Independent synthetic test evaluation
9. Application integration

## Model Comparison

| Algorithm | Validation Accuracy | Macro F1 |
|---|---:|---:|
| Logistic Regression | 99.72% | 99.63% |
| Random Forest | 99.62% | 99.51% |
| Naive Bayes | 99.68% | 98.36% |
| Decision Tree | 97.83% | 97.97% |

Logistic Regression was selected based on its validation macro F1 score.

## Model Optimization

The original model demonstrated limitations when provided with incomplete clinical evidence.

Data augmentation was introduced by training the model on complete records and randomly selected evidence subsets.

| Evidence Count | Original Accuracy | Robust Accuracy |
|---|---:|---:|
| 3 | 35.95% | 80.32% |
| 5 | 64.03% | 92.96% |
| 10 | 92.80% | 97.97% |
| 15 | 97.69% | 98.93% |
| Complete | 99.72% | 99.71% |

Accuracy with three clinical evidence tokens improved by 44.37 percentage points.

## Final Model Evaluation

The robust model was evaluated on 12,068 previously unused synthetic test records.

| Evidence Count | Accuracy | Macro F1 | Top-3 Accuracy |
|---|---:|---:|---:|
| 3 | 80.60% | 80.08% | 96.31% |
| 5 | 92.62% | 93.01% | 99.75% |
| 10 | 97.85% | 97.71% | 99.99% |
| 15 | 98.96% | 98.82% | 100% |
| Complete | 99.68% | 99.63% | 100% |

These results represent synthetic benchmark performance, not real-world clinical diagnostic accuracy.

## Research Reports

- [Exploratory Data Analysis](reports/eda_dashboard.png)
- [Baseline Model Comparison](reports/model_comparison.csv)
- [Baseline Confusion Matrix](reports/confusion_matrix.png)
- [Baseline Classification Report](reports/classification_report.csv)
- [Robust Model Comparison](reports/robust_model_comparison.csv)
- [Final Evaluation Results](reports/final_test_results.csv)

## Project Structure

```text
AI_Medical_Assistant/
├── app.py
├── inspect_data.py
├── preprocess_data.py
├── eda.py
├── feature_engineering.py
├── train_model.py
├── evaluate_model.py
├── train_robust_model.py
├── evaluate_robust_model.py
├── modules/
│   ├── disease_prediction.py
│   ├── medical_chatbot.py
│   ├── overdose_detection.py
│   ├── medicine_lookup.py
│   └── rag_engine.py
├── dataset/
├── models/
├── knowledge_base/
├── reports/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Prepare dataset directories

```powershell
New-Item -ItemType Directory -Force -Path dataset, models, reports
```

Download the following English DDXPlus files into the
dataset directory:

- release_train_patients.zip
- release_validate_patients.zip
- release_test_patients.zip
- release_conditions.json
- release_evidences.json

Leave the ZIP files compressed.

### 4. Rebuild the machine learning models

```powershell
python inspect_data.py
python preprocess_data.py
python eda.py
python feature_engineering.py
python train_model.py
python evaluate_model.py
python train_robust_model.py
python evaluate_robust_model.py
```

Dataset and trained model files are excluded from Git
and must be downloaded or generated locally.

### 5. Install Ollama and Llama 3.2

Download Ollama:

https://ollama.com/download

Download the local model:

```powershell
ollama pull llama3.2:3b
```

### 6. Launch the application

Keep the Ollama service running.

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Open:

http://localhost:8501

## Medical Information Sources

- MedlinePlus
- Centers for Disease Control and Prevention (CDC)
- DailyMed
- AIIMS National Poisons Information Centre
- Poison Control

## Project Testing

A separate technical review included:

- Python syntax verification: 14/14 files passed
- Data and ML smoke testing: 8/8 scripts passed
- Targeted functional and edge-case checks: 30/34 passed
- Manual Streamlit functionality testing

The review used an artificial test fixture and simulated
external API responses. It did not independently reproduce
the exact DDXPlus results or establish clinical validity.

## Limitations

- The model is trained on synthetic patient records.
- Clinical evidence removal is simulated rather than based
  on real medical consultations.
- The medical knowledge base has limited coverage.
- Llama assists source selection rather than generating
  unrestricted medical advice.
- Keyword-based emergency checks can miss alternative wording.
- Unexpected medication API responses require stronger handling.
- Medication screening does not establish safe or toxic doses.
- The application has not been clinically validated.

## Future Enhancements

- Expanded medical knowledge base
- Improved emergency and overdose alert recognition
- Automated regression testing
- Per-disease evaluation of the robust model
- Improved API error handling
- Advanced duplicate detection

## Disclaimer

Medicare AI is designed exclusively for educational and
research purposes.

It must not be used for real-world medical diagnosis,
medication dosing, treatment decisions, or emergency triage.

Do not enter personal medical information.

## Author

**Sahil Kamble**

B.Tech in Artificial Intelligence

G. H. Raisoni College of Engineering, Nagpur