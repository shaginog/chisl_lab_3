import os
import numpy as np
import pandas as pd

import dannye
import tablicy
import risunki_mpl as mpl
import risunki_plotly as pl

PAPKA = "rezultaty"
PNG = os.path.join(PAPKA, "png")
HTML = os.path.join(PAPKA, "html")
CSV = os.path.join(PAPKA, "tablicy")
for papka in [PNG, HTML, CSV]:
    os.makedirs(papka, exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


vyborki = dannye.sozdat_vyborki()
vyborki.to_csv(os.path.join(CSV, "vyborki_ABC.csv"), index=False)
iris = dannye.zagruzit_iris()

print("=== IRIS ===")
dannye.opisanie_iris(iris)

print("=== СВОДКА A, B, C ===")
svodka_abc = tablicy.svodka(vyborki)
print(svodka_abc.round(3))
svodka_abc.round(3).to_csv(os.path.join(CSV, "svodka_ABC.csv"))

print("=== СВОДКА IRIS ===")
svodka_iris = tablicy.svodka(iris[dannye.PRIZNAKI])
print(svodka_iris.round(3))
svodka_iris.round(3).to_csv(os.path.join(CSV, "svodka_iris.csv"))

print("=== ДЛИНА ЛЕПЕСТКА ПО ВИДАМ ===")
po_vidam = tablicy.petal_po_vidam(iris)
print(po_vidam.round(3))
po_vidam.round(3).to_csv(os.path.join(CSV, "petal_po_vidam.csv"))

первые, последние = tablicy.variacionnyi_ryad(vyborki["A"])
print("A первые 5:", np.round(первые, 3))
print("A последние 5:", np.round(последние, 3))
print("Максимальное стандартное отклонение у выборки:", svodka_abc["std"].idxmax())
print("Максимальный IQR у признака:", svodka_iris["IQR"].idxmax())

mpl.gistogrammy_abc(vyborki, os.path.join(PNG, "p1_gistogrammy_abc_mpl.png"))
pl.gistogrammy_abc(vyborki, os.path.join(HTML, "p1_gistogrammy_abc_plotly.html"))

mpl.gistogramma_c_raznye_biny(vyborki, os.path.join(PNG, "p2_biny_c_mpl.png"))
mpl.stolbchataya_vidy(iris, os.path.join(PNG, "p3_vidy_mpl.png"))
mpl.yashchik_petal(iris, os.path.join(PNG, "p4_yashchik_mpl.png"))

mpl.rasseyanie(iris, "petal_length", "petal_width", os.path.join(PNG, "p5_rasseyanie_mpl.png"))
pl.rasseyanie(iris, "petal_length", "petal_width", os.path.join(HTML, "p5_rasseyanie_plotly.html"))

korrelyaciya = iris[dannye.PRIZNAKI].corr(method="pearson")
print("=== КОРРЕЛЯЦИЯ ===")
print(korrelyaciya.round(2))
korrelyaciya.round(2).to_csv(os.path.join(CSV, "korrelyaciya.csv"))
pl.teplovaya_karta(korrelyaciya, os.path.join(HTML, "p6_teplovaya_karta_plotly.html"))

luchshaya = None
maksimum = 0
for i in range(4):
    for j in range(i + 1, 4):
        znachenie = abs(korrelyaciya.iloc[i, j])
        if znachenie > maksimum:
            maksimum = znachenie
            luchshaya = (korrelyaciya.index[i], korrelyaciya.columns[j])
print("Max |r|:", luchshaya, round(korrelyaciya.loc[luchshaya[0], luchshaya[1]], 3))
if set(luchshaya) != {"petal_length", "petal_width"}:
    mpl.rasseyanie(iris, luchshaya[0], luchshaya[1], os.path.join(PNG, "p7_luchshaya_para_mpl.png"))

mpl.ecdf_abc(vyborki, os.path.join(PNG, "p8a_ecdf_abc_mpl.png"))
pl.ecdf_abc(vyborki, os.path.join(HTML, "p8a_ecdf_abc_plotly.html"))
mpl.ecdf_iris(iris, os.path.join(PNG, "p8b_ecdf_iris_mpl.png"))
pl.ecdf_iris(iris, os.path.join(HTML, "p8b_ecdf_iris_plotly.html"))

doli = tablicy.dolya_do_chetyreh(iris)
print("=== ДОЛЯ petal_length <= 4 ===")
print(doli.round(3))

VID = "versicolor"
dlina = iris.loc[iris["species"] == VID, "petal_length"]
tablica_bootstrap = tablicy.bootstrap(dlina, dannye.SID)
tablica_bootstrap.to_csv(os.path.join(CSV, "bootstrap.csv"), index=False)
print("=== БУТСТРЕП ===", VID, "n =", len(dlina))
print("Исходные значения: mean %.4f median %.4f" % (dlina.mean(), dlina.median()))
razbros = tablica_bootstrap.std()
print(razbros.round(4))
print("Сильнее меняется", "медиана" if razbros["median"] > razbros["mean"] else "среднее")
mpl.bootstrap_gistogrammy(tablica_bootstrap, dlina.mean(), dlina.median(), VID, os.path.join(PNG, "p9_bootstrap_mpl.png"))
