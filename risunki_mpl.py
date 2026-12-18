import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dannye import VIDY, obshchie_granicy
from tablicy import ecdf

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 14})

CVETA_VIDOV = {"setosa": "tab:blue", "versicolor": "tab:orange", "virginica": "tab:green"}


def sohranit(figura, put):
    figura.savefig(put, dpi=150, bbox_inches="tight")
    plt.close(figura)


def gistogrammy_abc(vyborki, put):
    nizhnyaya, verhnyaya = obshchie_granicy(vyborki)
    granicy = np.linspace(nizhnyaya, verhnyaya, 21)
    figura, osi = plt.subplots(3, 1, figsize=(10, 12))
    for os_, imya in zip(osi, vyborki.columns):
        x = vyborki[imya]
        os_.hist(x, bins=granicy, color="lightsteelblue", edgecolor="black")
        os_.axvline(x.mean(), color="red", linestyle="--", label="среднее = %.2f" % x.mean())
        os_.axvline(x.median(), color="green", linestyle="-", label="медиана = %.2f" % x.median())
        os_.set_title("Выборка " + imya)
        os_.set_xlabel("значение")
        os_.set_ylabel("число наблюдений")
        os_.set_ylim(top=os_.get_ylim()[1] * 1.3)
        os_.legend(loc="upper left")
    figura.suptitle("Гистограммы выборок A, B, C (20 интервалов на общем диапазоне)")
    figura.tight_layout()
    sohranit(figura, put)


def gistogramma_c_raznye_biny(vyborki, put):
    x = vyborki["C"]
    nizhnyaya, verhnyaya = obshchie_granicy(vyborki)
    figura, osi = plt.subplots(1, 3, figsize=(14, 4))
    for os_, chislo in zip(osi, [5, 15, 40]):
        os_.hist(x, bins=np.linspace(nizhnyaya, verhnyaya, chislo + 1), color="lightsteelblue", edgecolor="black")
        os_.set_title("Интервалов: %d" % chislo)
        os_.set_xlabel("значение")
        os_.set_ylabel("число наблюдений")
    figura.suptitle("Выборка C: влияние числа интервалов на гистограмму")
    figura.tight_layout()
    sohranit(figura, put)


def stolbchataya_vidy(iris, put):
    chisla = iris["species"].value_counts().reindex(VIDY)
    doli = chisla / chisla.sum()
    figura, os_ = plt.subplots(figsize=(8, 5))
    stolbiki = os_.bar(chisla.index, chisla.values, color=[CVETA_VIDOV[v] for v in chisla.index])
    for stolbik, chislo, dolya in zip(stolbiki, chisla.values, doli.values):
        os_.text(stolbik.get_x() + stolbik.get_width() / 2, chislo + 1, "%d (%.1f%%)" % (chislo, dolya * 100), ha="center")
    os_.set_ylim(0, chisla.max() + 10)
    os_.set_title("Количество растений каждого вида Iris")
    os_.set_xlabel("вид ириса")
    os_.set_ylabel("число растений")
    sohranit(figura, put)


def yashchik_petal(iris, put):
    dannye = [iris.loc[iris["species"] == v, "petal_length"] for v in VIDY]
    figura, os_ = plt.subplots(figsize=(8, 5))
    os_.boxplot(dannye, tick_labels=VIDY, whis=1.5)
    os_.set_title("Длина лепестка по видам Iris (усы: 1.5·IQR)")
    os_.set_xlabel("вид ириса")
    os_.set_ylabel("petal_length, см")
    os_.grid(axis="y", alpha=0.3)
    sohranit(figura, put)


def rasseyanie(iris, imya_x, imya_y, put):
    figura, os_ = plt.subplots(figsize=(8, 5))
    for vid in VIDY:
        chast = iris[iris["species"] == vid]
        os_.scatter(chast[imya_x], chast[imya_y], color=CVETA_VIDOV[vid], label=vid, alpha=0.8)
    os_.set_title("Диаграмма рассеяния: %s и %s" % (imya_x, imya_y))
    os_.set_xlabel(imya_x + ", см")
    os_.set_ylabel(imya_y + ", см")
    os_.legend(title="вид")
    os_.grid(alpha=0.3)
    sohranit(figura, put)


def ecdf_abc(vyborki, put):
    figura, os_ = plt.subplots(figsize=(10, 5))
    granicy = obshchie_granicy(vyborki, 0.04)
    for imya in vyborki.columns:
        x, y = ecdf(vyborki[imya], granicy)
        os_.step(x, y, where="post", clip_on=False, label="Выборка " + imya)
        os_.plot([vyborki[imya].median()], [0.5], "o", color="black", markersize=4)
    os_.axhline(0.5, color="gray", linestyle=":")
    os_.set_title("Эмпирические функции распределения выборок A, B, C (медианы отмечены точками)")
    os_.set_xlabel("значение")
    os_.set_ylabel("накопленная доля наблюдений")
    os_.set_ylim(0, 1)
    os_.legend(loc="upper left", bbox_to_anchor=(1, 1))
    os_.grid(alpha=0.3)
    sohranit(figura, put)


def ecdf_iris(iris, put):
    figura, os_ = plt.subplots(figsize=(10, 5))
    granicy = obshchie_granicy(iris["petal_length"], 0.04)
    for vid in VIDY:
        dlina = iris.loc[iris["species"] == vid, "petal_length"]
        x, y = ecdf(dlina, granicy)
        os_.step(x, y, where="post", clip_on=False, color=CVETA_VIDOV[vid], label=vid)
        os_.plot([dlina.median()], [0.5], "o", color="black", markersize=4)
    os_.axhline(0.5, color="gray", linestyle=":")
    os_.axvline(4, color="red", linestyle="--", label="4 см")
    os_.set_title("ЭФР длины лепестка по видам Iris (медианы отмечены точками)")
    os_.set_xlabel("petal_length, см")
    os_.set_ylabel("накопленная доля наблюдений")
    os_.set_ylim(0, 1)
    os_.legend(loc="upper left", bbox_to_anchor=(1, 1))
    os_.grid(alpha=0.3)
    sohranit(figura, put)


def bootstrap_gistogrammy(tablica, sredn_ish, median_ish, vid, put):
    figura, osi = plt.subplots(1, 2, figsize=(12, 4.5))
    osi[0].hist(tablica["mean"], bins=30, color="lightsteelblue", edgecolor="black")
    osi[0].axvline(sredn_ish, color="red", linestyle="--", label="среднее исходной = %.3f" % sredn_ish)
    osi[0].set_title("Бутстреп-средние")
    osi[1].hist(tablica["median"], bins=30, color="moccasin", edgecolor="black")
    osi[1].axvline(median_ish, color="red", linestyle="--", label="медиана исходной = %.3f" % median_ish)
    osi[1].set_title("Бутстреп-медианы")
    for os_ in osi:
        os_.set_xlabel("petal_length, см")
        os_.set_ylabel("число выборок")
        os_.legend(fontsize=11)
    figura.suptitle("Бутстреп (1000 выборок), вид " + vid)
    figura.tight_layout()
    sohranit(figura, put)
