# Bank Customer Churn Prediction — ANN
 
This project builds an Artificial Neural Network (ANN) using TensorFlow/Keras
to predict whether a bank customer will churn (leave the bank) based on the
`bank_customer.csv` dataset (10,000 customers, 12 columns).
 
## Pipeline Summary
 
1. **Load dataset** — loaded with `pandas.read_csv`.
2. **Explore data** — checked shape, dtypes, missing values, summary
   statistics, and class balance (see `data_exploration.txt`, `eda_overview.png`).
3. **Preprocess data**
   - Dropped `customer_id` (not predictive, purely an identifier).
   - One-hot encoded `country` and `gender` (drop-first to avoid redundancy).
   - Split into train/test sets (80/20, stratified on `churn`).
   - Standardized numerical features with `StandardScaler` (fit on train only).
4. **Build ANN model** — Keras `Sequential` model:
   - Input layer: 11 features (after encoding)
   - Dense(16, relu) → Dropout(0.2) → Dense(8, relu) → Dense(1, sigmoid)
5. **Compile & train** — Adam optimizer, binary cross-entropy loss, accuracy
   metric, early stopping on validation loss (patience=10), up to 100 epochs.
6. **Evaluate model** — accuracy, precision, recall, F1, ROC-AUC, confusion
   matrix, classification report (see `evaluation_results.txt`).
7. **Save results** — trained model, plots, predictions, and metrics saved to
   the `outputs/` folder.
## Output Files
 
| File | Description |
|---|---|
| `churn_ann_model.keras` | Saved trained ANN model |
| `data_exploration.txt` | Dataset summary stats, dtypes, missing values, class balances |
| `eda_overview.png` | Bar charts: churn distribution & churn rate by country |
| `training_history.png` | Training/validation loss & accuracy curves |
| `confusion_matrix.png` | Confusion matrix heatmap on test set |
| `roc_curve.png` | ROC curve with AUC |
| `evaluation_results.txt` | All evaluation metrics & classification report |
| `test_predictions.csv` | Test-set features with actual vs. predicted churn & probabilities |
 
## Key Observations
 
**Data quality**
- No missing values across any of the 10,000 records.
- The dataset is moderately **imbalanced**: ~79.6% of customers stayed
  (`churn=0`) and ~20.4% churned (`churn=1`).
**Exploratory findings**
- Customers in **Germany** churn at a notably higher rate (~32.4%) than
  customers in France (~16.2%) or Spain (~16.7%) — Germany is roughly twice
  as likely to lose customers.
- **Female** customers churn more often (~25.1%) than **male** customers
  (~16.5%).
- **Inactive members** churn at almost double the rate (~26.9%) of
  **active members** (~14.3%) — engagement is a strong retention signal.
**Model performance** (on the held-out 20% test set, 2,000 customers)
- Test Accuracy: **~86.4%**
- Test Loss (binary cross-entropy): **~0.34**
- ROC-AUC: **~0.86**
- Precision (churn class): **~0.78** — when the model predicts churn, it's
  right about 78% of the time.
- Recall (churn class): **~0.46** — the model only catches ~46% of
  actual churners.
- F1-score (churn class): **~0.58**
**Interpretation**
- The model performs well overall (high accuracy, strong AUC) but the
  **recall on the churn class is the weak point**, a direct consequence of
  class imbalance: the network is biased toward predicting the majority
  "stayed" class because that minimizes overall loss.
- The "Stayed" class is predicted very reliably (precision 0.88, recall 0.97),
  while the "Churned" class is harder, especially recall.
**Suggestions for improvement**
- Address class imbalance via class weighting (`class_weight={0:1, 1:~4}`),
  oversampling (SMOTE), or undersampling the majority class.
- Lower the classification threshold below 0.5 to trade some precision for
  better recall, if catching churners is the business priority.
- Add engineered features (e.g., balance-to-salary ratio, age groups,
  tenure buckets) and try a slightly deeper/wider network or hyperparameter
  tuning (units, dropout rate, learning rate).
- Try alternative architectures or ensemble with tree-based models
  (e.g., XGBoost/Random Forest) for comparison, since tabular data with
  mixed feature types often performs comparably or better with these.
