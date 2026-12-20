import os
import requests
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
CSV_PATH = "data/hillstrom.csv"


def get_raw_data():
    if not os.path.exists(CSV_PATH):
        os.makedirs("data", exist_ok=True)
        resp = requests.get(URL, timeout=30)
        resp.raise_for_status()
        with open(CSV_PATH, "wb") as f:
            f.write(resp.content)
    return pd.read_csv(CSV_PATH)


def load_hillstrom(target="visit", test_size=0.3, seed=42):
    df = get_raw_data()
    df["treatment"] = (df["segment"] != "No E-Mail").astype(int)

    num_cols = ["recency", "history", "mens", "womens", "newbie"]
    cat_cols = ["zip_code", "channel"]

    X = pd.get_dummies(df[num_cols + cat_cols], columns=cat_cols, drop_first=True).astype(float)
    t = df["treatment"].to_numpy()
    y = df[target].to_numpy()
    spend = df["spend"].to_numpy()

    strat = df["treatment"].astype(str) + "_" + df[target].astype(str)
    X_tr, X_te, t_tr, t_te, y_tr, y_te, sp_tr, sp_te = train_test_split(
        X, t, y, spend, test_size=test_size, random_state=seed, stratify=strat
    )

    return {
        "X_train": X_tr.reset_index(drop=True),
        "X_test": X_te.reset_index(drop=True),
        "t_train": t_tr,
        "t_test": t_te,
        "y_train": y_tr,
        "y_test": y_te,
        "spend_train": sp_tr,
        "spend_test": sp_te,
        "feature_names": list(X.columns),
    }


if __name__ == "__main__":
    d = load_hillstrom()
    print("Train:", d["X_train"].shape, "Test:", d["X_test"].shape)
    print("Treated visit rate:", round(d["y_train"][d["t_train"] == 1].mean(), 4))
    print("Control visit rate:", round(d["y_train"][d["t_train"] == 0].mean(), 4))