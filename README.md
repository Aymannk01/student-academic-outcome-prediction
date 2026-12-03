# Early Prediction of Student Dropout and Academic Success

## A Comparative Machine Learning Investigation

## Project Overview

This investigation examines the application of supervised machine learning to the prediction of student academic outcomes within higher education.

The intended audience includes higher education learning analytics managers, researchers and technical stakeholders interested in student retention and academic support.

This project is a retrospective research investigation rather than a deployment-ready student early-warning system.

&nbsp;

&nbsp;

## Research Questions

1. How are academic, demographic and socioeconomic characteristics associated with student academic outcomes, and which characteristics demonstrate substantial associations with dropout?

2. How do different supervised machine learning algorithms compare in predicting student academic outcomes, and to what extent does class-weighted learning improve performance across imbalanced outcome classes?

3. To what extent does progressive inclusion of first- and second-semester academic performance improve student outcome predictions, and what implications does this have for the trade-off between prediction timing and predictive performance?

## Dataset

- Dataset: Predict Students' Dropout and Academic Success  
- Source: UCI Machine Learning Repository  
- Authors: Realinho, Vieira Martins, Machado and Baptista (2021)  
- DOI: [https\://doi.org/10.24432/C5MC89](https://doi.org/10.24432/C5MC89)  
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)  
- Observations: 4,424  
- Original predictors: 36  
- Outcome classes: Graduate, Dropout and Enrolled  
- Development observations: 3,539  
- Independent test observations: 885

The dataset originates from a Portuguese higher education institutional context.

The notebook writes the original dataset fingerprint and experimental partition memberships to the reproducibility directory.&nbsp;

## Experimental Methodology

The investigation includes:

- Dataset validation and preparation  
- Statistical exploratory data analysis  
- Non-parametric hypothesis testing  
- Effect-size estimation  
- Multiple-comparison correction  
- Spearman correlation analysis  
- Reusable preprocessing pipelines  
- Stratified five-fold cross-validation  
- Majority-class baseline comparison  
- Logistic Regression  
- Decision Tree classification  
- Random Forest classification  
- Balanced class weighting  
- Hyperparameter optimisation  
- Deterministic semester approval-rate feature engineering  
- Correlation-based feature selection  
- Cross-validation permutation importance  
- Prediction timing experiments  
- Retrospective financial predictor sensitivity analysis  
- Independent held-out evaluation  
- Class-specific classification error analysis  
- Exploratory demographic subgroup assessment  
- Model serialisation and restoration validation

Macro F1 was used as the primary model selection metric.

Additional evaluation measures included accuracy, balanced accuracy, macro precision, dropout recall, dropout precision and Enrolled recall.

## Principal Findings

The selected primary classifier was Logistic Regression using the F3 reduced feature configuration.

The primary classifier was selected using development evidence before independent test evaluation.

### Independent Test Performance

| Classifier | Configuration | Macro F1 | Accuracy | Dropout recall |
| :---- | :---- | ----: | ----: | ----: |
| Logistic Regression | F3 | 0.6931 | 0.7311 | 0.6761 |
| Random Forest | F1 | 0.6791 | 0.7345 | 0.6655 |
| Decision Tree | F3 | 0.6447 | 0.6655 | 0.5986 |

The primary Logistic Regression classifier demonstrated a favourable balance between macro F1, class-specific performance, generalisation and computational practicality.

First-semester academic information represented a promising compromise between predictive performance and potential intervention timing.

However, predictor availability could not be fully verified using individual observation timestamps.

Demographic subgroup evaluation identified differences in dropout classification errors across age and gender categories.

These findings are descriptive and do not independently establish discriminatory treatment or comprehensive fairness.

## Repository Structure

```
AI_ML_Assignment_clean/
├── Student_Academic_Outcome_Prediction.ipynb
├── data/
│   └── data.csv
├── requirements.txt
└── README.md 
```

Directory Descriptions

- data/: Original research dataset.  
- notebooks/: Complete experimental investigation.  
- figures/: Exported research visualisations.  
- results/: Experimental results and supporting evidence.  
- models/: Eleven preserved fitted classifier pipelines.  
- reproducibility/: Environment metadata, partition manifests, model schemas and validation records.  
- src/: Standalone deterministic feature engineering module.

## Computational Environment

The investigation was implemented using Python and Google Colab.

The principal software dependencies and their installed versions are documented in requirements.txt.

The Python version, operating system and experimental settings are recorded in:

reproducibility/computational\_environment.json

The investigation used random state 42 and consistent stratified five-fold cross-validation partitions.

## Reproducing the Investigation

1. Obtain the repository files and original dataset.

2. Confirm that the dataset is available at data/data.csv.

3. Consult the documented computational environment.

4. Install the required principal dependencies using:

```
pip install -r requirements.txt
```

5. Open the experimental notebook.

6. Configure the notebook's dataset and output paths to match the local or Google Drive project location.

7. Execute the notebook sequentially from the beginning.

8. Compare generated experimental outputs with the preserved research results and validation records.

The notebook was developed using Google Colab and Google Drive. Path configuration may therefore require modification when executing it in another environment.

The dependency specification records principal packages rather than a complete transitive dependency lock.

Full execution in a separate computational environment has not yet been independently verified.

## Preserved Classifier Pipelines

Running the notebook generates eleven fitted classifier pipelines saved using Joblib.

The principal preserved classifiers are:

- M01: Logistic Regression, F3 reduced configuration.  
- M05: Random Forest, F1 original configuration.  
- M08: Decision Tree, F3 reduced configuration.

Complete model identifiers and configuration descriptions are provided in:

reproducibility/model\_serialisation\_manifest.csv

Model input requirements are documented in:

reproducibility/model\_input\_schemas.json

## Using the Preserved Primary Classifier

Run the full notebook before trying this example. It requires the generated files in models/, src/ and reproducibility/ and assumes execution from the project root.&nbsp;

It demonstrates model restoration and prediction using the original dataset. These predictions are illustrative and do not constitute an additional independent evaluation.

Only load trusted, verified Joblib artefacts.

```
from pathlib import Path
import json
import hashlib
import joblib
import pandas as pd

from src.feature_engineering import add_approval_rate_features

root = Path.cwd()

data = pd.read_csv(
    root / 'data' / 'data.csv',
    sep=';'
)

data.columns = data.columns.str.strip()

data = data.rename(
    columns={'Nacionality': 'Nationality'}
)

X = data.drop(columns=['Target'])

X_engineered = add_approval_rate_features(X)

with open(
    root / 'reproducibility' / 'model_input_schemas.json',
    encoding='utf-8'
) as file:
    schemas = json.load(file)

schema = schemas['M01']

X_model = X_engineered.loc[
    :,
    schema['required_features']
]

manifest = pd.read_csv(
    root / 'reproducibility' /
    'model_serialisation_manifest.csv'
)

model_file = root / schema['model_file']

expected_hash = manifest.loc[
    manifest['Evaluation ID'] == 'M01',
    'SHA-256'
].iloc[0]

actual_hash = hashlib.sha256(
    model_file.read_bytes()
).hexdigest()

if actual_hash != expected_hash:
    raise ValueError('Model fingerprint mismatch')

model = joblib.load(model_file)

predictions = model.predict(X_model)

probabilities = pd.DataFrame(
    model.predict_proba(X_model),
    columns=model.classes_,
    index=X_model.index
)

print(predictions[:5])
print(probabilities.head())
```

The saved pipeline includes fitted preprocessing and classifier parameters.

Deterministic approval-rate feature engineering remains outside the saved pipeline.

Predicted class probabilities have not been independently established as calibrated individual outcome risks.

## Reproducibility and Validation

The investigation incorporates:

- Dataset SHA-256 fingerprinting  
- Exact development and test partition documentation  
- Cross-validation membership documentation  
- Software environment recording  
- Locked experimental configurations  
- Model input schema documentation  
- Model artefact fingerprint verification  
- Model restoration validation  
- Standalone feature engineering validation  
- Primary prediction workflow integration validation  
- Automated research artefact integrity checks

All eleven preserved classifier pipelines successfully reproduced 9,735 previously recorded predicted labels and 29,205 class probability values within the original computational environment.

The maximum absolute probability difference was zero.

The standalone feature engineering implementation reproduced the engineered predictor datasets for all 4,424 observations.

The primary prediction workflow reproduced all 885 independent predicted labels and 2,655 probability values.

The research artefact audit verified the integrity of the exported research artefacts with no detected failures. The complete inventory and category-level counts are available in the reproducibility directory.

These results demonstrate preservation and restoration consistency within the documented computational environment.

## Limitations and Responsible Use

Important limitations include:

- Single institutional dataset  
- Absence of external institutional validation  
- Absence of future-cohort validation  
- Unverified temporal availability of some predictors  
- Potential confounding in exploratory associations  
- Persistent minority-class classification difficulties  
- Limited demographic subgroup assessment  
- Unverified probability calibration  
- Absence of prospective intervention evaluation

The models should not be used to make punitive, exclusionary or consequential decisions concerning individual students.

Any future operational implementation would require appropriate data governance, prospective validation, fairness assessment and human oversight.&nbsp;

## Academic Attribution

The original dataset is attributed to Realinho et al. (2021) and distributed under CC BY 4.0.

Methodological and technical references are documented throughout the experimental notebook and accompanying academic report.

## Dataset Reference

Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021) Predict Students' Dropout and Academic Success \[Dataset\]. UCI Machine Learning Repository.

[https\://doi.org/10.24432/C5MC89](https://doi.org/10.24432/C5MC89)

**Early Prediction of Student Dropout and Academic Success**

A Comparative Machine Learning Investigation

Project Overview

This investigation examines the application of supervised machine learning to the prediction of student academic outcomes within higher education.

The intended audience includes higher education learning analytics managers, researchers and technical stakeholders interested in student retention and academic support.

This project is a retrospective research investigation rather than a deployment-ready student early-warning system.

Research Questions

How are academic, demographic and socioeconomic characteristics associated with student academic outcomes, and which characteristics demonstrate substantial associations with dropout?

How do different supervised machine learning algorithms compare in predicting student academic outcomes, and to what extent does class-weighted learning improve performance across imbalanced outcome classes?

To what extent does progressive inclusion of first- and second-semester academic performance improve student outcome predictions, and what implications does this have for the trade-off between prediction timing and predictive performance?

Dataset

Dataset: Predict Students’ Dropout and Academic Success

Source: UCI Machine Learning Repository

Authors: Realinho, Vieira Martins, Machado and Baptista (2021)

DOI: [https\://doi.org/10.24432/C5MC89](https://doi.org/10.24432/C5MC89)

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)

Observations: 4,424

Original predictors: 36

Outcome classes: Graduate, Dropout and Enrolled

Development observations: 3,539

Independent test observations: 885

The dataset originates from a Portuguese higher education institutional context.

The notebook writes the original dataset fingerprint and experimental partition memberships to the reproducibility directory.

Experimental Methodology

The investigation includes:

Dataset validation and preparation

Statistical exploratory data analysis

Non-parametric hypothesis testing

Effect-size estimation

Multiple-comparison correction

Spearman correlation analysis

Reusable preprocessing pipelines

Stratified five-fold cross-validation

Majority-class baseline comparison

Logistic Regression

Decision Tree classification

Random Forest classification

Balanced class weighting

Hyperparameter optimisation

Deterministic semester approval-rate feature engineering

Correlation-based feature selection

Cross-validation permutation importance

Prediction timing experiments

Retrospective financial predictor sensitivity analysis

Independent held-out evaluation

Class-specific classification error analysis

Exploratory demographic subgroup assessment

Model serialisation and restoration validation

Macro F1 was used as the primary model selection metric.

Additional evaluation measures included accuracy, balanced accuracy, macro precision, dropout recall, dropout precision and Enrolled recall.

Principal Findings

The selected primary classifier was Logistic Regression using the F3 reduced feature configuration.

The primary classifier was selected using development evidence before independent test evaluation.

Independent Test Performance

| Classifier | Configuration | Macro F1 | Accuracy | Dropout recall |
| :---- | :---- | ----: | ----: | ----: |
| Logistic Regression | F3 | 0.6931 | 0.7311 | 0.6761 |
| Random Forest | F1 | 0.6791 | 0.7345 | 0.6655 |
| Decision Tree | F3 | 0.6447 | 0.6655 | 0.5986 |

The primary Logistic Regression classifier demonstrated a favourable balance between macro F1, class-specific performance, generalisation and computational practicality.

First-semester academic information represented a promising compromise between predictive performance and potential intervention timing.

However, predictor availability could not be fully verified using individual observation timestamps.

Demographic subgroup evaluation identified differences in dropout classification errors across age and gender categories.

These findings are descriptive and do not independently establish discriminatory treatment or comprehensive fairness.

Repository Structure

AI\_ML\_Assignment\_clean/  
├── Student\_Academic\_Outcome\_Prediction.ipynb  
├── data/  
│   └── data.csv  
├── requirements.txt  
└── README.md

Running the notebook generates figures/, results/, models/, reproducibility/ and src/.

Computational Environment

The investigation was implemented using Python and Google Colab.

The principal software dependencies and their installed versions are documented in requirements.txt.

The Python version, operating system and experimental settings are recorded in:

reproducibility/computational\_environment.json

The investigation used random state 42 and consistent stratified five-fold cross-validation partitions.

Reproducing the Investigation in Google Colab

> > Copy the repository files into a folder named AI\_ML\_Assignment\_clean directly inside My Drive.

> > Confirm the original CSV is at My Drive/AI\_ML\_Assignment\_clean/data/data.csv.

> > Open Student\_Academic\_Outcome\_Prediction.ipynb in Google Colab.

> > Run the Drive mount cell and authorise access to the account holding the project folder.

> > Select **Runtime → Run all** to execute the notebook from the beginning.

> > Confirm that the final output says FINAL PROJECT VALIDATION PASSED with 25 successful checks and zero failures.

The notebook ran successfully in a fresh Google Drive project folder using Google Colab. The dependency file records the principal packages used in the run.

Preserved Classifier Pipelines

Running the notebook generates eleven fitted classifier pipelines saved using Joblib.

The principal preserved classifiers are:

M01: Logistic Regression, F3 reduced configuration.

M05: Random Forest, F1 original configuration.

M08: Decision Tree, F3 reduced configuration.

Complete model identifiers and configuration descriptions are provided in:

reproducibility/model\_serialisation\_manifest.csv

Model input requirements are documented in:

reproducibility/model\_input\_schemas.json

Using the Preserved Primary Classifier

Run the full notebook before trying this example. It requires the generated files in models/, src/ and reproducibility/ and assumes execution from the project root.

It demonstrates model restoration and prediction using the original dataset. These predictions are illustrative and do not constitute an additional independent evaluation.

Only load trusted, verified Joblib artefacts.

from pathlib import Path  
import json  
import hashlib  
import joblib  
import pandas as pd

from src.feature\_engineering import add\_approval\_rate\_features

root \= Path.cwd()

data \= pd.read\_csv(  
&nbsp;&nbsp;&nbsp;&nbsp;root / 'data' / 'data.csv',  
&nbsp;&nbsp;&nbsp;&nbsp;sep=';'  
)

data.columns \= data.columns.str.strip()

data \= data.rename(  
&nbsp;&nbsp;&nbsp;&nbsp;columns={'Nacionality': 'Nationality'}  
)

X \= data.drop(columns=\['Target'\])

X\_engineered \= add\_approval\_rate\_features(X)

with open(  
&nbsp;&nbsp;&nbsp;&nbsp;root / 'reproducibility' / 'model\_input\_schemas.json',  
&nbsp;&nbsp;&nbsp;&nbsp;encoding='utf-8'  
) as file:  
&nbsp;&nbsp;&nbsp;&nbsp;schemas \= json.load(file)

schema \= schemas\['M01'\]

X\_model \= X\_engineered.loc\[  
&nbsp;&nbsp;&nbsp;&nbsp;:,  
&nbsp;&nbsp;&nbsp;&nbsp;schema\['required\_features'\]  
\]

manifest \= pd.read\_csv(  
&nbsp;&nbsp;&nbsp;&nbsp;root / 'reproducibility' /  
&nbsp;&nbsp;&nbsp;&nbsp;'model\_serialisation\_manifest.csv'  
)

model\_file \= root / schema\['model\_file'\]

expected\_hash \= manifest.loc\[  
&nbsp;&nbsp;&nbsp;&nbsp;manifest\['Evaluation ID'\] \== 'M01',  
&nbsp;&nbsp;&nbsp;&nbsp;'SHA-256'  
\].iloc\[0\]

actual\_hash \= hashlib.sha256(  
&nbsp;&nbsp;&nbsp;&nbsp;model\_file.read\_bytes()  
).hexdigest()

if actual\_hash \!= expected\_hash:  
&nbsp;&nbsp;&nbsp;&nbsp;raise ValueError('Model fingerprint mismatch')

model \= joblib.load(model\_file)

predictions \= model.predict(X\_model)

probabilities \= pd.DataFrame(  
&nbsp;&nbsp;&nbsp;&nbsp;model.predict\_proba(X\_model),  
&nbsp;&nbsp;&nbsp;&nbsp;columns=model.classes\_,  
&nbsp;&nbsp;&nbsp;&nbsp;index=X\_model.index  
)

print(predictions\[:5\])  
print(probabilities.head())

The saved pipeline includes fitted preprocessing and classifier parameters.

Deterministic approval-rate feature engineering remains outside the saved pipeline.

Predicted class probabilities have not been independently established as calibrated individual outcome risks.

Reproducibility and Validation

The investigation incorporates:

Dataset SHA-256 fingerprinting

Exact development and test partition documentation

Cross-validation membership documentation

Software environment recording

Locked experimental configurations

Model input schema documentation

Model artefact fingerprint verification

Model restoration validation

Standalone feature engineering validation

Primary prediction workflow integration validation

Automated research artefact integrity checks

All eleven preserved classifier pipelines successfully reproduced 9,735 previously recorded predicted labels and 29,205 class probability values within the original computational environment.

The maximum absolute probability difference was zero.

The standalone feature engineering implementation reproduced the engineered predictor datasets for all 4,424 observations.

The primary prediction workflow reproduced all 885 independent predicted labels and 2,655 probability values.

The research artefact audit verified the integrity of the exported research artefacts with no detected failures. The complete inventory and category-level counts are available in the reproducibility directory.

These results demonstrate preservation and restoration consistency within the documented computational environment.

Limitations and Responsible Use

Important limitations include:

> > Single institutional dataset

> > Absence of external institutional validation

> > Absence of future-cohort validation

> > Unverified temporal availability of some predictors

> > Potential confounding in exploratory associations

> > Persistent minority-class classification difficulties

> > Limited demographic subgroup assessment

> > Unverified probability calibration

> > Absence of prospective intervention evaluation

The models should not be used to make punitive, exclusionary or consequential decisions concerning individual students.

Any future operational implementation would require appropriate data governance, prospective validation, fairness assessment and human oversight.

Academic Attribution

The original dataset is attributed to Realinho et al. (2021) and distributed under CC BY 4.0.

Methodological and technical references are documented throughout the experimental notebook and accompanying academic report.

Dataset Reference

Realinho, V., Vieira Martins, M., Machado, J. and Baptista, L. (2021) Predict Students’ Dropout and Academic Success [Dataset](https://chatgpt.com/c/6b1147f3-dad0-83eb-b361-9c00e1b5defc#dataset). UCI Machine Learning Repository.

[https\://doi.org/10.24432/C5MC89](https://doi.org/10.24432/C5MC89)

&nbsp;