import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression


def make_clf(seed=42):
    return lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )


def make_reg(seed=42):
    return lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    )


class PropensityModel:
    def __init__(self, seed=42):
        self.model = make_clf(seed)

    def fit(self, X, t, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]


class SLearner:
    def __init__(self, seed=42):
        self.model = make_clf(seed)

    def fit(self, X, t, y):
        Xt = X.copy()
        Xt["treatment"] = t
        self.model.fit(Xt, y)
        return self

    def predict(self, X):
        X1 = X.copy()
        X1["treatment"] = 1
        X0 = X.copy()
        X0["treatment"] = 0
        return self.model.predict_proba(X1)[:, 1] - self.model.predict_proba(X0)[:, 1]


class TLearner:
    def __init__(self, seed=42):
        self.m0 = make_clf(seed)
        self.m1 = make_clf(seed)

    def fit(self, X, t, y):
        self.m0.fit(X[t == 0], y[t == 0])
        self.m1.fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X):
        return self.m1.predict_proba(X)[:, 1] - self.m0.predict_proba(X)[:, 1]

    def predict_control_prob(self, X):
        return self.m0.predict_proba(X)[:, 1]


class XLearner:
    def __init__(self, seed=42):
        self.m0 = make_clf(seed)
        self.m1 = make_clf(seed)
        self.tau0 = make_reg(seed)
        self.tau1 = make_reg(seed)
        self.prop = LogisticRegression(max_iter=500)

    def fit(self, X, t, y):
        X0, y0 = X[t == 0], y[t == 0]
        X1, y1 = X[t == 1], y[t == 1]

        self.m0.fit(X0, y0)
        self.m1.fit(X1, y1)

        d1 = y1 - self.m0.predict_proba(X1)[:, 1]
        d0 = self.m1.predict_proba(X0)[:, 1] - y0

        self.tau1.fit(X1, d1)
        self.tau0.fit(X0, d0)
        self.prop.fit(X, t)
        return self

    def predict(self, X):
        g = self.prop.predict_proba(X)[:, 1]
        return g * self.tau0.predict(X) + (1 - g) * self.tau1.predict(X)


def segment_users(uplift, p_ctrl, uplift_hi=0.05, uplift_lo=0.0, ctrl_hi=0.15):
    labels = []
    for u, p in zip(uplift, p_ctrl):
        if u < uplift_lo:
            labels.append("Sleeping Dogs")
        elif u >= uplift_hi:
            labels.append("Persuadables")
        elif p >= ctrl_hi:
            labels.append("Sure Things")
        else:
            labels.append("Lost Causes")
    return np.array(labels)


if __name__ == "__main__":
    from data.load_data import load_hillstrom

    d = load_hillstrom()
    models = {
        "Propensity": PropensityModel(),
        "S-Learner": SLearner(),
        "T-Learner": TLearner(),
        "X-Learner": XLearner(),
    }

    for name, m in models.items():
        m.fit(d["X_train"], d["t_train"], d["y_train"])
        preds = m.predict(d["X_test"])
        print(f"{name:12s} | mean: {preds.mean():.4f} | min: {preds.min():.4f} | max: {preds.max():.4f}")