from fastapi import FastAPI
import numpy as np
import lightgbm
import pandas as pd
from src import preprocess

from app.model_loader import load_model
from app.schema import ClientData

app = FastAPI(title="ML Credit Risk API")

model = load_model()

data = pd.read_csv("./data/row/row_data.csv")

feature_clmns = data.columns.to_list()
feature_clmns.remove("Status")

X_data = data.loc[:, feature_clmns]

clean_data = preprocess.Clean_data()

extract_feature = preprocess.Feature_extraction()

clean_data.fit(X_data)

X_data_cleaned = clean_data.transform(X_data)
extract_feature.fit(X_data_cleaned)


@app.get("/")
def home():
    return {"message": "ML API is running"}


@app.post("/predict")
def predict(data: ClientData):
    features = np.array([list(data.model_dump().values())
                         ])
    features = pd.DataFrame(features, columns=feature_clmns)
    features_cleaned = clean_data.transform(features)
    prep_features = extract_feature.transform(features_cleaned)
    if isinstance(model, lightgbm.basic.Booster):
        pred_lgbm = model.predict(prep_features)
        prediction = (pred_lgbm > 0.5).astype(int)[0]
    else:
        prediction = model.predict(prep_features)[0]

    return {"prediction": float(prediction)}
