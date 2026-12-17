# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details

This model is a Random Forest Classifier trained using scikit-learn (`RandomForestClassifier` with `n_estimators=100` and `random_state=42`). It was developed as part of a scalable ML pipeline deployed with FastAPI. The model predicts whether an individual's annual income exceeds $50,000 based on demographic and employment features from the Census Income dataset.

## Intended Use

The model is intended for binary income classification as a demonstration of an end-to-end ML pipeline. It is designed for educational and research purposes. It should not be used as the sole basis for financial, employment, or policy decisions.

## Training Data

The model was trained on the UCI Census Income dataset (also known as the "Adult" dataset), available at https://archive.ics.uci.edu/dataset/20/census+income. The dataset contains 32,561 records with 14 features including age, workclass, education, marital status, occupation, relationship, race, sex, capital gain/loss, hours per week, and native country. The data was split 80/20 into training and test sets using `train_test_split` with `random_state=42`. Categorical features were encoded using `OneHotEncoder` and the binary label (`<=50K` / `>50K`) was encoded using `LabelBinarizer`.

## Evaluation Data

The model was evaluated on the held-out 20% test split (approximately 6,513 records), processed using the same encoder and label binarizer fitted on the training data to prevent data leakage.

## Metrics

The model is evaluated using Precision, Recall, and F1 score (fbeta with beta=1).

Overall performance on the test set:
- **Precision: 0.7419**
- **Recall: 0.6384**
- **F1: 0.6863**

Performance varies across categorical slices. A sample of results by `workclass`:
- Federal-gov: Precision 0.7971 | Recall 0.7857 | F1 0.7914
- Private: Precision 0.7376 | Recall 0.6404 | F1 0.6856
- Self-emp-not-inc: Precision 0.7064 | Recall 0.4904 | F1 0.5789

Full slice performance across all categorical features is available in `slice_output.txt`.

## Ethical Considerations

The dataset contains sensitive demographic attributes such as race, sex, and native country. The model may reflect historical biases present in the census data. Performance varies across demographic slices, which means the model may be less accurate for certain groups. This model should not be used in any context where biased predictions could cause harm, such as hiring, lending, or benefits eligibility decisions.

## Caveats and Recommendations

The dataset reflects U.S. Census data from 1994 and may not generalize to current income distributions or other countries. The model has not been tuned for fairness across demographic groups. Users are encouraged to review `slice_output.txt` to understand performance disparities before any deployment. Hyperparameter tuning and fairness-aware training techniques are recommended for any production use.
