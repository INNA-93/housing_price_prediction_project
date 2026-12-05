
import streamlit as st

from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
from sklearn.feature_extraction.text import CountVectorizer

# ----------------------------------
# 1. CHARGEMENT DES DONNEES
# ----------------------------------

database_path = Path("database")

df_listings = pd.read_csv(database_path / "listings_enriched.csv")
df_reviews = pd.read_csv(database_path / "reviews_sample.csv")
df_review_month = pd.read_csv(database_path / "reviews_monthly.csv")
df_densite = pd.read_csv(database_path / "densite_df.csv")
primes_equipements = pd.read_csv(database_path / "compared_indicators.csv")

# ----------------------------------
# 2. CONFIGURATION DE LA PAGE
# ----------------------------------

st.set_page_config(
    page_title="Airbnb Invest - Paris",
    page_icon="🏠",
    layout="wide"
)

# ----------------------------------
# 3. FILTRES
# ----------------------------------

neighbourhood_options = (
    ["all"]
    + sorted(df_listings["neighbourhood_cleansed"].dropna().unique().tolist())
)

room_type_options = (
    ["all"]
    + sorted(df_listings["room_type"].dropna().unique().tolist())
)

capacity_min = int(df_listings["accommodates"].min())
capacity_max = int(df_listings["accommodates"].max())

with st.sidebar:

    st.header("Filtres", divider=True)

    neighbourhood = st.selectbox(
        "Quartier",
        neighbourhood_options,
        index=0
    )

    room_type = st.selectbox(
        "Type de logement",
        room_type_options,
        index=0
    )

    capacity = st.slider(
        "Capacité du logement",
        min_value=capacity_min,
        max_value=capacity_max,
        value=(capacity_min, capacity_max)
    )

    allow_multihost_listing_only = st.checkbox(
        "Hôtes possédant plusieurs annonces uniquement"
    )

# ----------------------------------
# 4. APPLICATION DES FILTRES
# ----------------------------------

mask = pd.Series(True, index=df_listings.index)
mask_densite = mask.copy()

if neighbourhood != "all":
    mask &= df_listings["neighbourhood_cleansed"] == neighbourhood
    mask_densite &= df_listings["neighbourhood_cleansed"] == neighbourhood

if room_type != "all":
    mask &= df_listings["room_type"] == room_type

mask &= df_listings["accommodates"].between(
    capacity[0],
    capacity[1]
)

if allow_multihost_listing_only:
    mask &= df_listings["hote_multi_annonces"] == True

app_df = df_listings.loc[mask].copy()
densite_filtered = df_densite.loc[mask_densite].copy()

# ----------------------------------
# 5. ETAT DU MARCHE
# ----------------------------------

st.header("État du marché")

total_annonces = len(app_df)

annonces_actives = app_df["annonce_active"].sum()

part_annonces_actives = (
    annonces_actives / total_annonces * 100
    if total_annonces > 0
    else 0
)

date_snapshot = (
    pd.to_datetime(app_df["last_scraped"]).max().strftime("%d/%m/%Y")
    if total_annonces > 0
    else "N/A"
)

metrics = [
    ("Nombre d'annonces", f"{total_annonces:,}"),
    ("Annonces actives", f"{annonces_actives:,}"),
    ("Part des annonces actives", f"{part_annonces_actives:.1f} %"),
    ("Dernier snapshot", date_snapshot)
]

cols = st.columns(4)

for col, (label, value) in zip(cols, metrics):
    col.metric(label, value, border=True)



# Chargement des agrégats mensuels
df_reviews_monthly = pd.read_csv(
    database_path / "reviews_monthly.csv",
    parse_dates=["date"]
)

# Préparation des variables temporelles
df_reviews_monthly["annee"] = df_reviews_monthly["date"].dt.year
df_reviews_monthly["mois"] = df_reviews_monthly["date"].dt.month

# Noms des mois
noms_mois = {
    1: "Jan", 2: "Fév", 3: "Mar", 4: "Avr",
    5: "Mai", 6: "Juin", 7: "Juil", 8: "Août",
    9: "Sep", 10: "Oct", 11: "Nov", 12: "Déc"
}

df_reviews_monthly["mois_nom"] = (
    df_reviews_monthly["mois"].map(noms_mois)
)

st.header("Airbnb à Lyon : un marché en expansion, rythmé par la saisonnalité")

# Deux colonnes
col1, col2 = st.columns(2)

# 1. Évolution globale
with col1:
    st.subheader("Évolution de l'activité")

    fig_evolution = px.line(
        df_reviews_monthly,
        x="date",
        y="nombre_avis",
        labels={
            "date": "Date",
            "nombre_avis": "Nombre d'avis"
        },
        markers=False
    )

    fig_evolution.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        height=350
    )

    st.plotly_chart(fig_evolution, use_container_width=True)

df_reviews_completed = df_reviews_monthly[
    df_reviews_monthly["annee"] < 2026
]

# 2. Saisonnalité comparée par année
with col2:
    st.subheader("Saisonnalité de l'activité")

    fig_saisonnalite = px.line(
        df_reviews_completed,
        x="mois_nom",
        y="nombre_avis",
        color="annee",
        markers=True,
        category_orders={
            "mois_nom": list(noms_mois.values())
        },
        labels={
            "mois_nom": "Mois",
            "nombre_avis": "Nombre d'avis",
            "annee": "Année"
        }
    )

    fig_saisonnalite.update_layout(
        margin=dict(l=10, r=10, t=20, b=10),
        height=350,
        legend_title_text="Année"
    )

    st.plotly_chart(fig_saisonnalite, use_container_width=True)

st.markdown("""
Le marché lyonnais se caractérise par une **offre en hausse** et une part importante d'annonces présentant une activité récente.
L'activité varie selon les périodes de l'année, avec des pics d'avis en **juin et octobre**.
Pour un investisseur, cette croissance et cette saisonnalité sont à prendre en compte pour anticiper les périodes potentiellement plus dynamiques, sachant que les avis restent un indicateur indirect des réservations et des revenus.
""")

st.header("Un marché concentré : une minorité d'hôtes capte une part importante des revenus")

host_summary = (
    app_df
    .groupby("host_id")
    .agg(
        nombre_annonces=("id", "count"),
        revenu_estime=(
            "estimated_revenue_l365d",
            lambda x: x.sum(min_count=1)
        ),
        annonces_actives=("annonce_active", "sum")
    )
)

top_10_hosts = host_summary.nlargest(
    max(1, int(len(host_summary) * 0.10)),
    "nombre_annonces"
)

nb_annonces_top10 = top_10_hosts["nombre_annonces"].sum()

revenu_top10 = top_10_hosts["revenu_estime"].sum()

total_annonces_actives = app_df["annonce_active"].sum()

part_annonces_actives_top10 = (
    top_10_hosts["annonces_actives"].sum()
    / total_annonces_actives * 100
    if total_annonces_actives > 0 else 0
)

revenus = np.sort(
    host_summary["revenu_estime"].dropna().values
)

part_hotes = np.concatenate([
    [0],
    np.arange(1, len(revenus) + 1) / len(revenus)
])

part_revenu = np.concatenate([
    [0],
    np.cumsum(revenus) / revenus.sum()
])

gini = 1 - 2 * np.trapezoid(part_revenu, part_hotes)

col1, col2 = st.columns([1, 1.3])

with col1:
    st.subheader("Poids des 10 % d'hôtes les plus actifs")

    row1 = st.columns(2)
    row2 = st.columns(2)

    row1[0].metric(
        "Nombre d'annonces",
        f"{nb_annonces_top10:,.0f}"
    )

    row1[1].metric(
        "Revenu estimé",
        f"{revenu_top10:,.0f} €"
    )

    row2[0].metric(
        "Part des annonces actives",
        f"{part_annonces_actives_top10:.1f} %"
    )

    row2[1].metric(
        "Indice de Gini",
        f"{gini:.2f}"
    )

with col2:
    st.subheader("Concentration des revenus par hôte")

    df_lorenz = pd.DataFrame({
        "part_hotes": part_hotes,
        "part_revenu": part_revenu
    })

    fig_lorenz = px.line(
        df_lorenz,
        x="part_hotes",
        y="part_revenu",
        labels={
            "part_hotes": "Part cumulée des hôtes",
            "part_revenu": "Part cumulée des revenus"
        }
    )

    fig_lorenz.add_scatter(
        x=[0, 1],
        y=[0, 1],
        mode="lines",
        name="Égalité parfaite",
        line=dict(dash="dash", color="grey")
    )

    fig_lorenz.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(tickformat=".0%", range=[0, 1]),
        yaxis=dict(tickformat=".0%", range=[0, 1]),
        showlegend=True
    )

    st.plotly_chart(fig_lorenz, use_container_width=True)

st.markdown("""
À Lyon, une minorité d'hôtes capte une part importante des revenus : les opérateurs multi-annonces génèrent **56,96 % des revenus**, alors qu'ils ne représentent que 35,87 % du parc. La concentration est encore plus marquée chez les 10 % d'hôtes les plus actifs, avec un indice de Gini de **0,75**. Pour un nouvel investisseur, le défi sera de se démarquer face à ces opérateurs déjà bien implantés.
""")

st.header("Le 5e et le 6e : des secteurs à privilégier, le 2e pour miser sur le haut de gamme")

st.markdown("""
Le **5e arrondissement** ressort comme le meilleur compromis, avec les revenus médians estimés les plus élevés et une concurrence modérée. Le **6e** offre également un profil intéressant, tandis que le **2e** permet des tarifs plus élevés malgré une concurrence importante.
Pour l'investisseur, ces trois secteurs constituent les principales pistes à étudier, en tenant compte du prix d'acquisition, des charges et de la rentabilité nette avant tout engagement.
""")

pivot_quartiers = pd.pivot_table(
    app_df,
    index='neighbourhood_cleansed',
    columns='room_type',
    values=[
        'id',
        'price_cleansed',
        'estimated_occupancy_l365d',
        'estimated_revenue_l365d'
    ],
    aggfunc={
        'id': 'count',
        'price_cleansed': 'median',
        'estimated_occupancy_l365d': 'median',
        'estimated_revenue_l365d': 'median'
    }
)

with st.expander("Voir le détail par quartier et type de logement"):
    st.dataframe(pivot_quartiers, use_container_width=True)


# Trier les données
densite_filtered = densite_filtered.sort_values(
    "annonces_actives_pour_1000_habitants",
    ascending=True
)

fig_concurrence = px.bar(
    densite_filtered,
    x="annonces_actives_pour_1000_habitants",
    y="arrondissement",
    orientation="h",
    text="annonces_actives_pour_1000_habitants",
    labels={
        "annonces_actives_pour_1000_habitants": "Annonces actives pour 1 000 habitants",
        "arrondissement": "Arrondissement"
    }
)

fig_concurrence.update_traces(
    texttemplate="%{text:.1f}",
    textposition="outside"
)

fig_concurrence.update_layout(
    height=max(400, len(densite_filtered) * 35),
    margin=dict(l=10, r=50, t=20, b=10),
    yaxis=dict(
        categoryorder="array",
        categoryarray=densite_filtered["arrondissement"],
        tickmode="linear",
        automargin=True
    ),
    xaxis=dict(
        automargin=True
    )
)

st.plotly_chart(fig_concurrence, use_container_width=True)

st.header("La réglementation : un critère décisif avant l'investissement")

st.markdown("""
Toutes les annonces présentes sur Airbnb ne disposent pas nécessairement des autorisations requises pour poursuivre leur activité. Pour un investisseur, cela signifie que **la concurrence visible n'est pas forcément une concurrence durable**. Un bien dont l'exploitation est correctement autorisée peut ainsi bénéficier d'un avantage face aux annonces contraintes de cesser leur activité.
""")

st.header("Bain à remous, piscine, cheminée : les équipements qui font grimper les prix")

# Préparation des données
df_primes = primes_equipements.melt(
    id_vars="equipement",
    value_vars=[
        "prime_naive",
        "prime_comparable",
        "prime_regression"
    ],
    var_name="methode",
    value_name="prime"
)

# Graphique
fig_primes = px.bar(
    df_primes,
    x="equipement",
    y="prime",
    color="methode",
    barmode="group",
    text="prime",
    labels={
        "equipement": "Équipement",
        "prime": "Prime estimée (%)",
        "methode": "Méthode"
    },
    color_discrete_sequence=px.colors.qualitative.Set2
)

fig_primes.update_traces(
    texttemplate="%{text:.1f}%",
    textposition="outside",
    cliponaxis=False
)

fig_primes.update_layout(
    height=650,
    xaxis_tickangle=-45,
    yaxis_title="Prime estimée (%)",
    xaxis_title="",
    yaxis=dict(zeroline=True),
    margin=dict(l=20, r=30, t=30, b=150),
    legend_title="Méthode",
    uniformtext_minsize=8,
    uniformtext_mode="hide"
)

st.plotly_chart(fig_primes, use_container_width=True)

st.markdown("""
Le **bain à remous** (+42,83 %) et la **piscine** (+27,92 %) sont associés aux prix les plus élevés et peuvent différencier un logement haut de gamme. La **cheminée** (+19,68 %) constitue également un atout distinctif. Pour un logement classique, la **borne d'arrivée autonome** (+15,81 %) et la **climatisation** (+14,08 %) sont des équipements intéressants à privilégier, car ils sont associés à des prix plus élevés dans notre analyse.
""")

st.header("Des avis globalement positifs, centrés sur la qualité du séjour")
reviews_aggregated = (
    df_reviews.groupby('listing_id')
    .agg(
        comments=('cleaned_comments', lambda x: ' '.join(x.dropna())),
        sentiment_score = ('sentiment_score','mean')
    )
    .reset_index()
)

df_merged = app_df.merge(
    reviews_aggregated,
    left_on='id',
    right_on='listing_id'
).dropna()

#=============================================================
# WordCloud des mots presents dans les reviews
#=============================================================

# Combiner les commentaires nettoyés
all_text = " ".join(df_merged["comments"].dropna())

# Générer le nuage de mots
wc = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    max_words=100
).generate(all_text)

fig, ax = plt.subplots(figsize=(14, 7))

ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
ax.set_title(
    "Les mots les plus fréquents dans les commentaires",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

#=============================================================
# Diagramme en barres montrant les mots , brigrams et trigrams les plus populaires
#=============================================================

text = df_merged["comments"].dropna()

def frequences_ngrams(text, ngram_range, top_n=10):
    vectorizer = CountVectorizer(
        ngram_range=ngram_range,
        stop_words=None
    )

    matrix = vectorizer.fit_transform(text)
    frequencies = matrix.sum(axis=0).A1

    result = pd.DataFrame({
        "expression": vectorizer.get_feature_names_out(),
        "frequence": frequencies
    })

    return result.sort_values("frequence", ascending=False).head(top_n)

mots = frequences_ngrams(text, (1, 1))
bigrammes = frequences_ngrams(text, (2, 2))
trigrammes = frequences_ngrams(text, (3, 3))

col1, col2, col3 = st.columns(3)

for col, data, titre in [
    (col1, mots, "Mots"),
    (col2, bigrammes, "Bigrammes"),
    (col3, trigrammes, "Trigrammes")
]:
    with col:
        st.markdown(f"**{titre}**")
        fig = px.bar(
            data.sort_values("frequence"),
            x="frequence",
            y="expression",
            orientation="h",
            text="frequence"
        )
        fig.update_layout(
            height=380,
            margin=dict(l=0, r=0, t=10, b=10),
            showlegend=False,
            xaxis_title=None,
            yaxis_title=None
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)


#=============================================================
# Scatter plot between sentiment score and reviews rating
#=============================================================

fig = px.scatter(
    df_merged.dropna(subset=["sentiment_score", "review_scores_rating"]),
    x="review_scores_rating",
    y="sentiment_score",
    opacity=0.4,
    labels={
        "review_scores_rating": "Note moyenne des voyageurs",
        "sentiment_score": "Score lexical"
    },
    title="Les commentaires confirment-ils les notes des voyageurs ?"
)

fig.add_hline(y=0, line_dash="dash", line_color="gray")

fig.update_layout(
    height=450,
    margin=dict(l=20, r=20, t=60, b=20)
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("""
Les commentaires confirment globalement les bonnes notes : les voyageurs valorisent surtout l’emplacement, la propreté, le confort et la qualité de l’accueil. Pour vous démarquer, misez sur un logement bien équipé, propre et bien situé, avec un accueil réactif. Ces éléments correspondent aux critères les plus souvent appréciés dans les avis
""")
