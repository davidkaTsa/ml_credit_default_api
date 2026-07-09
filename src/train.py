import preprocess
import download_data
import pandas as pd
import numpy as np
import model
import joblib
from sklearn.model_selection import train_test_split
import lightgbm as lgbm
from sklearn.metrics import roc_auc_score

download_data.get_data()

data = pd.read_csv("../data/row/row_data.csv")

feature_clmns = data.columns.to_list()
feature_clmns.remove("Status")
X_data = data.loc[:, feature_clmns]
y_data = data["Status"]

preprocess.data_preprocessing(X_data, False)

X_data = pd.read_csv("..\data\processed\data_processed.csv", index_col="index")
y_data = y_data.loc[X_data.index]

X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.3, random_state=42)
best_estimators_score = pd.DataFrame(np.array([0.0] * 7).reshape(-1, 1),
                                     index=["SVM", "Logistic regression", "KNN", "Decision Tree", "Random Forest",
                                            "Gradient Boosting", "LGBM"], columns=["score"])

for i, est in enumerate(model.skl_estimators):
    est.fit(X_data, y_data)

    best_estimators_score.iloc[i, 0] = est.best_score_

train_lgbm = lgbm.Dataset(X_train.to_numpy(), label=y_train.to_numpy())

param = {'objective': 'binary', "metric": ["auc"], "learning_rate": 0.05, "feature_fraction": 0.8, }
model_lgbm = lgbm.train(params=param, train_set=train_lgbm)
pred_lgbm = model_lgbm.predict(X_test)
y_pred_lgbm = (pred_lgbm > 0.5).astype(int)

roc_auc_lgbm = roc_auc_score(y_test, y_pred_lgbm)

best_estimators_score.iloc[6, 0] = roc_auc_lgbm

num_best_model = np.argmax(best_estimators_score.values)
if num_best_model != 6:
    joblib.dump(model.skl_estimators[num_best_model].best_estimator_, "..\models\model.pkl")
else:
    joblib.dump(model_lgbm, "..\models\model.pkl")
