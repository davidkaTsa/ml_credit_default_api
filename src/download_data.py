import pandas as pd
import kagglehub


def get_data():
    path = kagglehub.dataset_download("yasserh/loan-default-dataset")
    df = pd.read_csv(path + "/Loan_Default.csv")
    df.to_csv("../data/row/row_data.csv", index=False)
