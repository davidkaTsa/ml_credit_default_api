import pandas as pd
from sklearn import preprocessing
import numpy as np
from sklearn.decomposition import PCA
import warnings
from sklearn.base import TransformerMixin

warnings.filterwarnings("ignore")


class Clean_data(TransformerMixin):
    def __init__(self):
        self.clmns_to_drop = None
        self.mean_numeric_features = []
        self.mode_categ_features = []
        self.lower_fence_income = None
        self.upper_fence_income = None
        self.numeric_clmns = None
        self.category_clmns = None
        self.one_hot_encoder = preprocessing.OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)

    def fit(self, X_data):
        self.clmns_to_drop = ["ID", "year"]

        null_sum = X_data.isnull().sum()
        for clm, amount_null in zip(null_sum.index, null_sum.values):
            if amount_null >= 10000:
                self.clmns_to_drop.append(clm)

        self.numeric_clmns = X_data.select_dtypes(include="number").columns.tolist()
        self.numeric_clmns.remove("term")
        self.numeric_clmns = [item for item in self.numeric_clmns if item not in self.clmns_to_drop]
        self.category_clmns = X_data.select_dtypes(include="object").columns.tolist()
        self.category_clmns.append("term")
        self.category_clmns = [item for item in self.category_clmns if item not in self.clmns_to_drop]

        for i in self.numeric_clmns:
            self.mean_numeric_features.append(np.nanmean(X_data[i]))
        for i in self.category_clmns:
            self.mode_categ_features.append(X_data[i].mode(1)[0])

        q1 = X_data["income"].quantile(0.25)
        q3 = X_data["income"].quantile(0.75)
        iqr = q3 - q1

        self.lower_fence_income = q1 - (1.5 * iqr)
        self.upper_fence_income = q3 + (1.5 * iqr)

        categ_for_encoding = [X_data[clm].dropna().unique() for clm in self.category_clmns]
        self.one_hot_encoder.set_params(categories=categ_for_encoding)
        categ_for_encoding[-1] = sorted(categ_for_encoding[-1])
        self.one_hot_encoder.fit(X_data.loc[:, self.category_clmns])

    def transform(self, X_data):
        X_data.drop_duplicates(inplace=True)
        X_data.drop(self.clmns_to_drop, axis=1, inplace=True)

        for i, clm_name in enumerate(self.numeric_clmns):
            X_data[clm_name].fillna(self.mean_numeric_features[i], inplace=True)

        for i, clm_name in enumerate(self.category_clmns):
            X_data[clm_name].fillna(self.mode_categ_features[i], inplace=True)

        if len(X_data) == 1:
            cleaned_data = X_data
        else:
            cleaned_data = X_data[
                (X_data["income"] >= self.lower_fence_income) & (X_data["income"] <= self.upper_fence_income)]

        # cleaned_data.reset_index(inplace=True, drop=True)
        encoded_arr = self.one_hot_encoder.transform(cleaned_data.loc[:, self.category_clmns])
        encoded_df = pd.DataFrame(encoded_arr, columns=self.one_hot_encoder.get_feature_names_out(),
                                  index=cleaned_data.index)
        # encoded_data = pd.get_dummies(cleaned_data, columns=self.category_clmns, drop_first=True, dtype=int)
        encoded_data = pd.concat([cleaned_data.drop(columns=self.category_clmns), encoded_df], axis=1)

        return encoded_data


class Feature_extraction(TransformerMixin):
    def __init__(self):
        self.scaler = preprocessing.StandardScaler()
        self.clmns_for_pca = None
        self.pca = PCA(n_components=0.9)

    def fit(self, X_data):
        self.clmns_for_pca = X_data.columns.to_list()
        self.scaler.fit(X_data.iloc[:, :3])
        X_data = X_data.astype("float64")
        X_data.iloc[:, :3] = self.scaler.transform(X_data.iloc[:, :3])
        self.pca.fit(X_data)

    def transform(self, X_data):
        X_data = X_data.astype("float64")

        X_data.iloc[:, :3] = self.scaler.transform(X_data.iloc[:, :3])

        data_pca = self.pca.transform(X_data[self.clmns_for_pca])
        pca_result = pd.DataFrame(data_pca, index=X_data.index)
        return pca_result


def data_preprocessing(data, api):
    clean_data = Clean_data()

    extract_feature = Feature_extraction()

    clean_data.fit(data)

    X_data_cleaned = clean_data.transform(data)
    extract_feature.fit(X_data_cleaned)

    prep_data = extract_feature.transform(X_data_cleaned)

    if api:
        return prep_data
    else:
        prep_data.to_csv("..\data\processed\data_processed.csv", index_label="index")
