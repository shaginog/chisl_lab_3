import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dannye import VIDY, obshchie_granicy
from tablicy import ecdf

CVETA_VIDOV = {"setosa": "#1f77b4", "versicolor": "#ff7f0e", "virginica": "#2ca02c"}


def sohranit(figura, put_html):
    figura.update_layout(font=dict(family="Times New Roman", size=14))
    figura.write_html(put_html, include_plotlyjs=True)


def gistogrammy_abc(vyborki, put_html):
    nizhnyaya, verhnyaya = obshchie_granicy(vyborki)
    granicy = np.linspace(nizhnyaya, verhnyaya, 21)
    centry = (granicy[:-1] + granicy[1:]) / 2
    figura = make_subplots(rows=3, cols=1, subplot_titles=["Выборка " + i for i in vyborki.columns])
    for nomer, imya in enumerate(vyborki.columns, start=1):
        x = vyborki[imya]
        # Последний интервал включает максимум, как в Matplotlib.
        chastoty, _ = np.histogram(x, bins=granicy)
        figura.add_trace(
            go.Bar(x=centry, y=chastoty, width=np.diff(granicy), marker_color="lightsteelblue",
                         marker_line_color="black", marker_line_width=1, name=imya, showlegend=False),
            row=nomer, col=1)
        figura.add_vline(x=x.mean(), line_dash="dash", line_color="red", row=nomer, col=1,
                         annotation_text="среднее %.2f" % x.mean(), annotation_position="top right", annotation_bgcolor="white")
        figura.add_vline(x=x.median(), line_color="green", row=nomer, col=1,
                         annotation_text="медиана %.2f" % x.median(), annotation_position="top left", annotation_yshift=-28, annotation_bgcolor="white")
        figura.update_xaxes(title_text="значение", row=nomer, col=1)
        figura.update_yaxes(title_text="число наблюдений", row=nomer, col=1)
    figura.update_layout(title="Гистограммы выборок A, B, C (20 интервалов на общем диапазоне)", height=1050, width=800)
    sohranit(figura, put_html)


def rasseyanie(iris, imya_x, imya_y, put_html):
    figura = go.Figure()
    for vid in VIDY:
        chast = iris[iris["species"] == vid]
        figura.add_trace(go.Scatter(x=chast[imya_x], y=chast[imya_y], mode="markers", name=vid,
                                    marker=dict(color=CVETA_VIDOV[vid], opacity=0.8, size=8)))
    figura.update_layout(title="Диаграмма рассеяния: %s и %s" % (imya_x, imya_y),
                         xaxis_title=imya_x + ", см", yaxis_title=imya_y + ", см",
                         legend_title="вид", width=750, height=550)
    sohranit(figura, put_html)


def ecdf_abc(vyborki, put_html):
    figura = go.Figure()
    granicy = obshchie_granicy(vyborki, 0.04)
    for imya in vyborki.columns:
        x, y = ecdf(vyborki[imya], granicy)
        figura.add_trace(go.Scatter(x=x, y=y, mode="lines", line_shape="hv", name="Выборка " + imya))
        figura.add_trace(go.Scatter(x=[vyborki[imya].median()], y=[0.5], mode="markers",
                                    marker=dict(color="black", size=7), name="медиана " + imya))
    figura.add_hline(y=0.5, line_dash="dot", line_color="gray")
    figura.update_layout(title="Эмпирические функции распределения выборок A, B, C",
                         xaxis_title="значение", yaxis_title="накопленная доля наблюдений",
                         yaxis_range=[0, 1], width=850, height=550)
    sohranit(figura, put_html)


def ecdf_iris(iris, put_html):
    figura = go.Figure()
    granicy = obshchie_granicy(iris["petal_length"], 0.04)
    for vid in VIDY:
        dlina = iris.loc[iris["species"] == vid, "petal_length"]
        x, y = ecdf(dlina, granicy)
        figura.add_trace(go.Scatter(x=x, y=y, mode="lines", line_shape="hv", name=vid,
                                    line=dict(color=CVETA_VIDOV[vid])))
        figura.add_trace(go.Scatter(x=[dlina.median()], y=[0.5], mode="markers",
                                    marker=dict(color="black", size=7), name="медиана " + vid))
    figura.add_hline(y=0.5, line_dash="dot", line_color="gray")
    figura.add_vline(x=4, line_dash="dash", line_color="red", annotation_text="4 см")
    figura.update_layout(title="ЭФР длины лепестка по видам Iris",
                         xaxis_title="petal_length, см", yaxis_title="накопленная доля наблюдений",
                         yaxis_range=[0, 1], width=850, height=550)
    sohranit(figura, put_html)


def teplovaya_karta(korrelyaciya, put_html):
    figura = go.Figure(go.Heatmap(z=korrelyaciya.values, x=list(korrelyaciya.columns), y=list(korrelyaciya.index),
                                  zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                                  texttemplate="%{z:.2f}",
                                  colorbar=dict(title="r")))
    figura.update_layout(title="Корреляционная матрица Пирсона признаков Iris",
                         yaxis_autorange="reversed", width=650, height=600)
    sohranit(figura, put_html)
