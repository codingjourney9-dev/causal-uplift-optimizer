import numpy as np
import pandas as pd


def qini_curve(y, t, scores):
    idx = np.argsort(-scores)
    y_s = y[idx]
    t_s = t[idx]

    ct = np.cumsum(t_s)
    cc = np.cumsum(1 - t_s)
    yt = np.cumsum(y_s * t_s)
    yc = np.cumsum(y_s * (1 - t_s))

    gain = np.zeros(len(y_s))
    mask = cc > 0
    gain[mask] = yt[mask] - yc[mask] * (ct[mask] / cc[mask])

    frac = np.arange(1, len(y_s) + 1) / len(y_s)
    return np.insert(frac, 0, 0.0), np.insert(gain, 0, 0.0)


def qini_coefficient(y, t, scores):
    frac, gain = qini_curve(y, t, scores)
    area_model = np.trapezoid(gain, frac)
    area_rand = 0.5 * gain[-1]

    perf_scores = np.where((t == 1) & (y == 1), 2, np.where((t == 0) & (y == 0), 1, 0))
    pf, pg = qini_curve(y, t, perf_scores)
    area_perf = np.trapezoid(pg, pf)

    if area_perf == area_rand:
        return 0.0
    return (area_model - area_rand) / (area_perf - area_rand)


def auuc_score(y, t, scores):
    frac, gain = qini_curve(y, t, scores)
    return np.trapezoid(gain / len(y), frac)


def uplift_by_decile(y, t, scores, bins=10):
    df = pd.DataFrame({"y": y, "t": t, "s": scores})
    df["decile"] = pd.qcut(df["s"].rank(method="first"), bins, labels=range(bins, 0, -1))
    out = []
    for d in range(1, bins + 1):
        sub = df[df["decile"] == d]
        tr = sub[sub["t"] == 1]["y"].mean()
        cr = sub[sub["t"] == 0]["y"].mean()
        out.append({"decile": d, "treated_rate": tr, "control_rate": cr, "uplift": tr - cr})
    return pd.DataFrame(out)


def simulate_budget(y, t, scores, top_pct=0.2, value_per_conv=25.0, promo_cost=1.0):
    k = max(1, int(len(y) * top_pct))
    idx = np.argsort(-scores)[:k]
    ys, ts = y[idx], t[idx]

    if (ts == 1).sum() == 0 or (ts == 0).sum() == 0:
        return {"targeted": k, "lift": 0.0, "inc_conversions": 0.0, "net_profit": 0.0, "roi_pct": 0.0}

    lift = ys[ts == 1].mean() - ys[ts == 0].mean()
    inc_conv = lift * k
    cost = k * promo_cost
    profit = inc_conv * value_per_conv - cost

    return {
        "targeted": k,
        "lift": round(lift, 4),
        "inc_conversions": round(inc_conv, 1),
        "net_profit": round(profit, 2),
        "roi_pct": round((profit / cost) * 100, 1),
    }


if __name__ == "__main__":
    from data.load_data import load_hillstrom
    from models.uplift_models import PropensityModel, SLearner, TLearner, XLearner

    d = load_hillstrom()
    models = {
        "Propensity": PropensityModel(),
        "S-Learner": SLearner(),
        "T-Learner": TLearner(),
        "X-Learner": XLearner(),
    }

    for name, m in models.items():
        m.fit(d["X_train"], d["t_train"], d["y_train"])
        s = m.predict(d["X_test"])
        q = qini_coefficient(d["y_test"], d["t_test"], s)
        a = auuc_score(d["y_test"], d["t_test"], s)
        sim = simulate_budget(d["y_test"], d["t_test"], s, top_pct=0.2)
        print(name, "| Qini:", round(q, 4), "| AUUC:", round(a, 4), "| Profit: $", sim["net_profit"], "| ROI:", sim["roi_pct"], "%")