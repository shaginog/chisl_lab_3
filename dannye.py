import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

SID = 67
PRIZNAKI = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
VIDY = ["setosa", "versicolor", "virginica"]


def sozdat_vyborki():
    gen = np.random.default_rng(SID)
    a = gen.normal(0, 1, 1000)
    b = gen.uniform(-3, 3, 1000)
    c = np.concatenate([gen.normal(-2, 0.5, 500), gen.normal(2, 0.5, 500)])
    gen.shuffle(c)
    return pd.DataFrame({"A": a, "B": b, "C": c})


def zagruzit_iris():
    iris = load_iris(as_frame=True)
    tablica = iris.data.copy()
    tablica.columns = PRIZNAKI
    tablica["species"] = iris.target.map(dict(enumerate(iris.target_names)))
    return tablica


def opisanie_iris(iris):
    print("В каждой строке один ирис. Длина и ширина чашелистика (sepal) и лепестка (petal) измерены в см.")
    print("length означает длину, width означает ширину, species указывает вид.")
    print(iris.head(5))
    print("Размер:", iris.shape)
    print(iris.dtypes)
    print("Пропуски:")
    print(iris.isna().sum())
    print(iris["species"].value_counts())


def obshchie_granicy(vyborki, otstup=0):
    vse = vyborki.to_numpy().ravel()
    zapas = otstup * np.ptp(vse)
    return vse.min() - zapas, vse.max() + zapas
