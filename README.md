# MLOps Experiment 3 — Git and DVC

## Objective

Demonstrate version control of machine-learning data, models, pipeline configuration, parameters, and evaluation metrics using Git and DVC.

## Tools Used

- Python
- Git
- GitHub
- DVC
- scikit-learn
- pandas
- Joblib
- PyYAML
- Iris dataset
- Random Forest Classifier

## Experiment Workflow

1. Initialize Git and DVC in the project.
2. Prepare the Iris dataset.
3. Track the dataset with DVC.
4. Train and store machine-learning model artifacts.
5. Define the ML pipeline using `dvc.yaml`.
6. Manage experiment parameters using `params.yaml`.
7. Record pipeline state in `dvc.lock`.
8. Generate evaluation metrics for different model versions.
9. Version experiment configuration and DVC metadata with Git.
10. Inspect data, pipeline, and metric state using DVC commands.

## Project Structure

```text
MLOps_Exp3/
├── .dvc/
├── data/
│   └── iris.csv
├── pipeline_models/
├── dvc_train.py
├── dvc.yaml
├── dvc.lock
├── params.yaml
├── metrics_v1.json
├── metrics_v2.json
├── .dvcignore
├── .gitignore
└── README.md
```

## Versioning

Git tracks the project source files, configuration, and DVC metadata. DVC tracks the machine-learning data and manages reproducibility of the pipeline and artifacts.

## Repository

GitHub: https://github.com/srinu-4870/Git-DVC-Exp3

## Result

The experiment demonstrates a basic Git + DVC workflow for managing machine-learning data, pipeline configuration, model artifacts, parameters, and evaluation metrics.
