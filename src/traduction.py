"""Version anglaise des tableaux et graphiques du rapport.

Les calculs et les libellés restent en français. Après choisir_langue("en"), les tableaux
pandas et les graphiques sont traduits au moment de leur affichage, sans changer les données :
report_en.ipynb est ainsi le même notebook que rapport.ipynb, avec les sorties en anglais.
"""

import re
import textwrap

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.text import Text

LANGUE = "fr"

# Libellés exacts : noms de colonnes et de lignes des tableaux, textes des graphiques
EN = {
    # Colonnes du panel et des fichiers bruts
    "ls_top_comptes": "ls_top_accounts",
    "n_releves": "n_snapshots",
    "funding_intervalle_h": "funding_interval_h",
    "funding_horaire": "hourly_funding",
    # Contrôles du Fear & Greed
    "jours": "days",
    "premier_jour": "first_day",
    "dernier_jour": "last_day",
    "jours_manquants": "missing_days",
    "jours_manquants_periode": "missing_days_in_period",
    "valeurs_hors_0_100": "values_outside_0_100",
    "dates_en_double": "duplicate_dates",
    # Contrôles du panel
    "Heures": "Hours",
    "Heures attendues": "Expected hours",
    "Heures en double": "Duplicate hours",
    "Heures sans bougie": "Hours without a candle",
    "Heures sans relevé": "Hours without a snapshot",
    "Heures avec 1 à 11 relevés": "Hours with 1 to 11 snapshots",
    # Ratio taker : bougies et relevés
    "Médiane bougies": "Median, candles",
    "Médiane relevés": "Median, snapshots",
    "Médiane relevés / bougies": "Median snapshots / candles",
    "Corrélation des log": "Correlation of logs",
    "Même côté de 1 (%)": "Same side of 1 (%)",
    # Les cryptos
    "Volume quotidien moyen (Md USDT)": "Average daily volume (bn USDT)",
    "Open interest moyen (Md USDT)": "Average open interest (bn USDT)",
    "Volatilité annualisée (%)": "Annualized volatility (%)",
    "Rendement total (%)": "Total return (%)",
    "Funding moyen annualisé (%)": "Average annualized funding (%)",
    "Heures à funding négatif (%)": "Hours with negative funding (%)",
    "Volume perpétuel / volume spot": "Perpetual volume / spot volume",
    "Loi normale": "Normal distribution",
    "Asymétrie": "Skewness",
    "Kurtosis (excès)": "Excess kurtosis",
    "Au-delà de 4 σ (%)": "Beyond 4 σ (%)",
    # Variables de positionnement
    "Basis (%)": "Basis (%)",
    "Funding (% par 8 h)": "Funding (% per 8 h)",
    "L/S gros traders, comptes": "L/S top traders, accounts",
    "L/S gros traders, positions": "L/S top traders, positions",
    "L/S tous comptes": "L/S all accounts",
    "Ratio taker": "Taker ratio",
    "Ratio taker sur 24 h": "Taker ratio over 24 h",
    "Ratio taker de l'heure": "Taker ratio of the hour",
    "Variation OI 24 h (%)": "OI change over 24 h (%)",
    "Variation OI 7 jours (%)": "OI change over 7 days (%)",
    "Rendement 7 jours (%)": "7-day return (%)",
    "Volatilité quotidienne 30 jours (%)": "30-day daily volatility (%)",
    "Écart au plus haut de 30 jours (%)": "Distance from 30-day high (%)",
    "Min": "Min",
    "Médiane": "Median",
    "Max": "Max",
    "année": "year",
    "En dessous": "Below",
    "Au taux par défaut": "At the default rate",
    "Au-dessus": "Above",
    "Variable": "Variable",
    "1 h": "1 h",
    "24 h": "24 h",
    "7 jours": "7 days",
    # Cible et épisodes
    "debut": "start",
    "fin": "end",
    "heures_positives": "positive_hours",
    "date_pic": "peak_date",
    "delai_pic_h": "hours_to_peak",
    "hausse_pic_pct": "rise_to_peak_pct",
    "variation_oi_pct": "oi_change_pct",
    "ratio_achats_ventes": "buy_sell_ratio",
    "Total": "Total",
    "heures": "hours",
    "episodes": "episodes",
    "part_positive_pct": "positive_share_pct",
    "C1 : forte hausse": "C1: strong rise",
    "C1 et open interest en hausse": "C1 and rising open interest",
    "C1 + C2 : baisse de l'open interest": "C1 + C2: falling open interest",
    "C1 + C2 + C3 : short squeeze": "C1 + C2 + C3: short squeeze",
    "Au moins une autre": "At least one other",
    "Base": "Baseline",
    "k = 2,5": "k = 2.5",
    "k = 4": "k = 4",
    "Plancher 3 %": "Floor 3%",
    "Plancher 8 %": "Floor 8%",
    "δ = 5 %": "δ = 5%",
    "δ = 15 %": "δ = 15%",
    "δ = 1,2 σ": "δ = 1.2 σ",
    "δ = 1,5 σ": "δ = 1.5 σ",
    "Horizon 12 h": "Horizon 12 h",
    "Horizon 48 h": "Horizon 48 h",
    "Heures positives (%)": "Positive hours (%)",
    "Épisodes": "Episodes",
    "Sous −1,5 σ (%)": "Below −1.5 σ (%)",
    "Sous −3 σ (%)": "Below −3 σ (%)",
    "Baisse au pic ≥ 5 % (%)": "Fall at peak ≥ 5% (%)",
    "Baisse au pic ≥ 1,5 σ (%)": "Fall at peak ≥ 1.5 σ (%)",
    "Cryptos touchées": "Cryptos affected",
    "Événements": "Events",
    "premier_pic": "first_peak",
    "cryptos": "cryptos",
    "liste": "list",
    # Bybit
    "Corrélation des rendements horaires": "Correlation of hourly returns",
    "Corrélation des variations d'OI sur 24 h": "Correlation of 24 h OI changes",
    "Corrélation du funding": "Funding correlation",
    "Écart de prix moyen (%)": "Average price gap (%)",
    "Heures sans OI Bybit (%)": "Hours without Bybit OI (%)",
    "variation_oi_binance_mediane_pct": "median_binance_oi_change_pct",
    "variation_oi_bybit_mediane_pct": "median_bybit_oi_change_pct",
    "baisse_aussi_sur_bybit_pct": "also_falls_on_bybit_pct",
    "episodes_binance": "binance_episodes",
    "episodes_bybit": "bybit_episodes",
    "binance_retrouves_sur_bybit_pct": "binance_found_on_bybit_pct",
    "bybit_retrouves_sur_binance_pct": "bybit_found_on_binance_pct",
    "Ensemble": "All",
    # Déciles et signaux
    "decile": "decile",
    "Funding négatif": "Negative funding",
    "Funding positif ou nul": "Positive or zero funding",
    "taux_pct": "rate_pct",
    "OI en baisse sur 24 h": "OI down over 24 h",
    "OI en hausse sur 24 h": "OI up over 24 h",
    "Les deux signaux contre aucun": "Both signals vs neither",
    "Funding négatif contre positif, OI en hausse": "Negative vs positive funding, OI up",
    "Funding négatif contre positif, OI en baisse": "Negative vs positive funding, OI down",
    "OI en hausse contre en baisse, funding négatif": "OI up vs down, negative funding",
    "OI en hausse contre en baisse, funding positif": "OI up vs down, positive funding",
    "Rapport des taux": "Rate ratio",
    "IC à 95 %": "95% CI",
    "Forte hausse de l'open interest (sur 24 h, déciles 9-10)":
        "Sharp rise in open interest (over 24 h, deciles 9-10)",
    "Gros traders placés à la baisse (ratio en positions, déciles 1-2)":
        "Top traders positioned short (position ratio, deciles 1-2)",
    "groupe": "group",
    "signal": "signal",
    "rapport": "ratio",
    "ic_bas": "ci_low",
    "ic_haut": "ci_high",
    "episodes_du_groupe": "episodes_in_group",
    "taux_avec_pct": "rate_with_pct",
    "taux_sans_pct": "rate_without_pct",
    "Heures avec le signal, déciles de 2023-2026 (%)": "Hours with the signal, 2023-2026 deciles (%)",
    "Rapport, déciles de 2023-2026": "Ratio, 2023-2026 deciles",
    "IC à 95 %, déciles de 2023-2026": "95% CI, 2023-2026 deciles",
    "Rapport, déciles de la période": "Ratio, deciles of the period",
    "IC à 95 %, déciles de la période": "95% CI, deciles of the period",
    "BTC, ETH, SOL": "BTC, ETH, SOL",
    "7 autres cryptos": "7 other cryptos",
    # Fear & Greed
    "Peur extrême\n(0-25)": "Extreme fear\n(0-25)",
    "Peur\n(26-46)": "Fear\n(26-46)",
    "Neutre\n(47-54)": "Neutral\n(47-54)",
    "Avidité\n(55-75)": "Greed\n(55-75)",
    "Avidité extrême\n(76-100)": "Extreme greed\n(76-100)",
    "heures_pct": "hours_pct",
    "taux_squeeze_pct": "squeeze_rate_pct",
    "episodes_pct": "episodes_pct",
    "Corrélation avec le Fear & Greed": "Correlation with Fear & Greed",
    # Graphiques
    "ETF bitcoin au comptant": "Spot bitcoin ETF",
    "Élection américaine": "US election",
    "Krach du 10 octobre": "October 10 crash",
    "Prix (base 100, échelle log)": "Price (base 100, log scale)",
    "Open interest en USDT (base 100, échelle log)": "Open interest in USDT (base 100, log scale)",
    "Funding (% par 8 h, axe coupé à −0,06 %)": "Funding (% per 8 h, axis cut at −0.06%)",
    "Long/short, tous les comptes": "Long/short, all accounts",
    "Long/short, gros traders en positions": "Long/short, top traders by position",
    "Corrélation de Spearman": "Spearman correlation",
    "Quantiles d'une loi normale": "Quantiles of a normal distribution",
    "rendements horaires": "hourly returns",
    "variations d'open interest sur 24 h": "24 h open interest changes",
    "Prix (USDT)": "Price (USDT)",
    "Open interest (en crypto)": "Open interest (in crypto)",
    "Deux squeezes de janvier 2023 : début de l'épisode (tirets rouges) et pic (tirets noirs)":
        "Two squeezes in January 2023: start of the episode (red dashes) and peak (black dashes)",
    "Nombre d'épisodes": "Number of episodes",
    "Part des heures C1 (%)": "Share of C1 hours (%)",
    "Parmi les fortes hausses, combien sont des rachats de shorts ? (nombre d'heures au-dessus des barres)":
        "Among strong rises, how many are short buybacks? (number of hours above the bars)",
    "Prix (% depuis −72 h)": "Price (% since −72 h)",
    "Heures ordinaires (1 000, tirées au hasard)": "Ordinary hours (1,000, drawn at random)",
    "Open interest (% depuis −72 h)": "Open interest (% since −72 h)",
    "Heures avant (−) et après (+) le pic": "Hours before (−) and after (+) the peak",
    "L/S tous comptes (% depuis −72 h)": "L/S all accounts (% since −72 h)",
    "L/S gros traders, positions (% depuis −72 h)": "L/S top traders, positions (% since −72 h)",
    "Moyenne des variables autour du pic (tirets : pic ; pour les heures ordinaires, une heure au hasard)\n"
    "Zones colorées : intervalle de confiance à 95 % (bootstrap par semaines)":
        "Average of the variables around the peak (dashes: peak; for ordinary hours, a random hour)\n"
        "Shaded areas: 95% confidence interval (bootstrap by weeks)",
    "Part (%)": "Share (%)",
    "Heures (aucun lien)": "Hours (no link)",
    "Décile (1 = valeurs les plus basses)": "Decile (1 = lowest values)",
    "Dans quel décile tombe la première heure de chaque épisode ? (10 cryptos ensemble)":
        "Which decile does the first hour of each episode fall in? (10 cryptos together)",
    "Rendement à 24 h (%)": "24 h return (%)",
    "ratio L/S": "L/S ratio",
    "Gros traders placés à la baisse\n(ratio en positions, déciles 1-2)":
        "Top traders positioned short\n(position ratio, deciles 1-2)",
    "Forte hausse de l'open interest\n(sur 24 h, déciles 9-10)":
        "Sharp rise in open interest\n(over 24 h, deciles 9-10)",
    "Taux de squeeze avec le signal / sans le signal\n(échelle logarithmique)":
        "Squeeze rate with the signal / without the signal\n(log scale)",
    "Les signaux de H2 tiennent-ils pour toutes les cryptos et toutes les périodes ?\n"
    "Points : rapport des taux ; traits : intervalle de confiance à 95 % ; tirets : aucun effet":
        "Do the H2 signals hold for all cryptos and all periods?\n"
        "Dots: rate ratio; bars: 95% confidence interval; dashes: no effect",
    "Les squeezes se concentrent-ils dans les phases de peur ? (10 cryptos, indice de la veille)":
        "Are squeezes concentrated in fear phases? (10 cryptos, previous day's index)",
    "Heures (ce qu'on attendrait sans lien)": "Hours (what we would expect with no link)",
    "Épisodes de squeeze": "Squeeze episodes",
    "Le même mécanisme sur Binance et sur Bybit ? Squeezes définis par C1 + C2, chaque plateforme avec ses données":
        "The same mechanism on Binance and Bybit? Squeezes defined by C1 + C2, each exchange with its own data",
}

# Libellés construits avec un nombre ou un autre libellé
MOTIFS = [
    (r"(\d+) épisode", lambda m: f"{m[1]} episode"),
    (r"(\d+) épisodes", lambda m: f"{m[1]} episodes"),
    (r"(.+) \((\d+) épisodes\)", lambda m: f"{traduire(m[1])} ({m[2]} episodes)"),
    (r"Squeezes \((\d+)\)", lambda m: f"Squeezes ({m[1]})"),
    (r"Fortes hausses sans rachat, C1 sans C2 \((\d+)\)",
     lambda m: f"Strong rises without buyback, C1 without C2 ({m[1]})"),
    (r"(\d+) épisodes de squeeze, très inégalement répartis dans le temps \(2026 : jusqu'en septembre\)",
     lambda m: f"{m[1]} squeeze episodes, very unevenly spread over time (2026: through September)"),
    (r"([A-Z]+) : (.+)", lambda m: f"{m[1]}: {traduire(m[2])}"),
    (r"Quantiles des (.+) \(en écarts-types\)",
     lambda m: f"Quantiles of {traduire(m[1])} (in standard deviations)"),
    (r"QQ-plot des (.+)", lambda m: f"QQ plot of {traduire(m[1])}"),
    (r"Décile de (.+)", lambda m: f"Decile of {traduire(m[1])}"),
    (r"Rendement des 24 h suivantes selon (.+)", lambda m: f"Return over the next 24 h by {traduire(m[1])}"),
    (r"\[(.+) ; (.+)\]", lambda m: f"[{m[1]}, {m[2]}]"),
    (r"\d{1,3}( \d{3})+", lambda m: m[0].replace(" ", ",")),
]


def _nombres_a_l_anglaise(texte: str) -> str:
    """Virgule décimale -> point, et pas d'espace avant %."""
    texte = re.sub(r"(\d),(\d)", r"\1.\2", texte)
    return re.sub(r"(\d) %", r"\1%", texte)


def traduire(texte):
    """Traduction anglaise d'un libellé ; tout ce qui n'est pas du texte est renvoyé tel quel."""
    if LANGUE != "en" or not isinstance(texte, str):
        return texte
    if texte in EN:
        return EN[texte]
    # Libellé coupé sur plusieurs lignes (textwrap) : on traduit la phrase entière, puis on la recoupe
    if "\n" in texte and texte.replace("\n", " ") in EN:
        largeur = max(len(ligne) for ligne in texte.split("\n"))
        return textwrap.fill(EN[texte.replace("\n", " ")], largeur)
    for motif, remplacement in MOTIFS:
        correspondance = re.fullmatch(motif, texte, flags=re.DOTALL)
        if correspondance:
            return remplacement(correspondance)
    return _nombres_a_l_anglaise(texte)


def _traduire_index(index: pd.Index) -> pd.Index:
    if isinstance(index, pd.MultiIndex):
        index = index.set_levels([niveau.map(traduire) for niveau in index.levels])
    else:
        index = index.map(traduire)
    return index.set_names([traduire(nom) for nom in index.names])


def traduire_tableau(objet):
    """Copie d'un DataFrame ou d'une Series avec ses libellés et ses cellules de texte traduits."""
    objet = objet.copy()
    objet.index = _traduire_index(objet.index)
    if isinstance(objet, pd.DataFrame):
        objet.columns = _traduire_index(objet.columns)
        for i in range(objet.shape[1]):
            colonne = objet.iloc[:, i]
            if colonne.dtype == object or pd.api.types.is_string_dtype(colonne.dtype):
                objet.isetitem(i, colonne.map(traduire))
    else:
        objet.name = traduire(objet.name)
        if objet.dtype == object or pd.api.types.is_string_dtype(objet.dtype):
            objet = objet.map(traduire)
    return objet


def traduire_figure(fig) -> None:
    """Traduit en place tous les textes d'une figure : titres, axes, graduations, légendes, annotations."""
    fig.canvas.draw()  # pour que les graduations aient leur texte
    for ax in fig.axes:
        for axe, poser in ((ax.xaxis, ax.set_xticks), (ax.yaxis, ax.set_yticks)):
            libelles = [t.get_text() for t in axe.get_ticklabels()]
            traduits = [traduire(t) for t in libelles]
            if traduits != libelles:
                poser(axe.get_ticklocs(), traduits)
    for texte in fig.findobj(Text):
        texte.set_text(traduire(texte.get_text()))


def afficher(fig, ajuster: bool = True, **mise_en_page) -> None:
    """Affiche une figure du rapport, traduite si la langue est l'anglais, puis ajuste sa mise en page."""
    if LANGUE == "en":
        traduire_figure(fig)
    if ajuster:
        fig.tight_layout(**mise_en_page)
    plt.show()


def choisir_langue(langue: str) -> None:
    """« fr » (par défaut) ou « en ». En anglais, les tableaux pandas sont traduits à leur affichage dans Jupyter."""
    global LANGUE
    LANGUE = langue
    from IPython import get_ipython
    ipython = get_ipython()
    if langue != "en" or ipython is None:
        return
    formats = ipython.display_formatter.formatters
    formats["text/html"].for_type(pd.DataFrame, lambda df: traduire_tableau(df)._repr_html_())
    for type_ in (pd.DataFrame, pd.Series):
        formats["text/plain"].for_type(type_, lambda objet, p, cycle: p.text(repr(traduire_tableau(objet))))
