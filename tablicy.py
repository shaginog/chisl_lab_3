import numpy as np
import pandas as pd


def svodka(tablica):
    itog = pd.DataFrame(index=tablica.columns)
    itog["n"] = tablica.count()
    itog["min"] = tablica.min()
    itog["max"] = tablica.max()
    itog["mean"] = tablica.mean()
    itog["median"] = tablica.median()
    itog["std"] = tablica.std()
    itog["Q0.25"] = tablica.quantile(0.25)
    itog["Q0.75"] = tablica.quantile(0.75)
    itog["R"] = itog["max"] - itog["min"]
    itog["IQR"] = itog["Q0.75"] - itog["Q0.25"]
    return itog


def petal_po_vidam(iris):
    gruppy = iris.groupby("species")["petal_length"]
    itog = gruppy.agg(["count", "mean", "median", "std"])
    itog["IQR"] = gruppy.quantile(0.75) - gruppy.quantile(0.25)
    return itog


def variacionnyi_ryad(vyborka):
    ryad = np.sort(vyborka)
    return ryad[:5], ryad[-5:]


def dolya_do_chetyreh(iris):
    return iris.groupby("species")["petal_length"].apply(lambda x: (x <= 4).mean())


def ecdf(vyborka, granicy):
    x, chastoty = np.unique(vyborka, return_counts=True)
    y = chastoty.cumsum() / len(vyborka)
    return np.r_[granicy[0], x, granicy[1]], np.r_[0, y, 1]


def bootstrap(vyborka, sid, chislo=1000):
    gen = np.random.default_rng(sid)
    vyborka = np.asarray(vyborka)
    sredn = []
    medi = []
    for _ in range(chislo):
        novaya = gen.choice(vyborka, size=len(vyborka), replace=True)
        sredn.append(novaya.mean())
        medi.append(np.median(novaya))
    return pd.DataFrame({"mean": sredn, "median": medi})
