import os
import pandas as pd
import streamlit as st
import numpy as np
import Le_Bars.SeaLevelContrib as slc
import matplotlib.pyplot as plt

st.set_page_config(layout="wide",page_title="Budget",page_icon=":ocean:",initial_sidebar_state="auto")

st.title("Reconstruction du budget du niveau marin")

# --- DICTIONNAIRES DE MAPPING ---
REG_DICT = {'Pays-Bas (Marégraphes ZSM)':[20, 22, 23, 24, 25, 32],
            'Dunkerque' : [468],
            'Le Havre': [453],
            'Toulon' : [980],
            'Brest': [1],
            'Pays-Bas (Altimétrie)': np.array([[2.5, 53], [3.3, 51.5], [4.25, 52.25], [4.75, 53.3], 
                                               [5.5, 53.6], [7, 53.75], [7, 55], [4, 54.5]]),
            'Dunkerque (Altimétrie)': np.array([[2.0, 51.0], [1.75, 51.0], [1.625, 50.875], [1.625, 51.75],
                                                [3.0, 52], [3.0, 51.375], [2.75, 51.25], [2.5, 51.125]])}

OBS_MAP = {"Marégraphique": "tide_gauge",
           "Altimétrique": "altimetry"}

# --- INTERFACE UTILISATEUR ---
col1, col2, col3, col4 = st.columns(4)
with col1: # Observations
    st.markdown("# Observations")
    observations_label = st.selectbox("Type d'observations", list(OBS_MAP.keys()))
    opt_sl = OBS_MAP[observations_label]
    
    # Site et periode d'étude
    st.markdown("#  Site et periode d'étude")
    # Filtrage dynamique des sites compatibles avec le type d'observation
    if opt_sl == "tide_gauge":
        sites_dispos = ['Pays-Bas (Marégraphes ZSM)', 'Dunkerque', 'Le Havre', 'Brest', 'Toulon']
    else:
        sites_dispos = ['Pays-Bas (Altimétrie)', 'Dunkerque (Altimétrie)']
    
    localisation = st.selectbox("Localisation", sites_dispos)
    location = REG_DICT[localisation]
    
    years = np.arange(1940, 2026)
    periode = st.select_slider("Période d'affichage", options=years, value=(1940, 2025))

with col2:
    st.subheader("Composantes")
    opt_antarctica = st.selectbox("Antarctique", ("fred20", "imbie3_2026", "rignot19", "imbie18"))
    opt_greenland = st.selectbox("Groenland", ("fred20", "imbie3_2026", "mouginot19"))
    opt_glaciers = st.selectbox("Glaciers", ("fred20", "marzeion15", "zemp19"))
    opt_tws = st.selectbox("Stockage d'eau terrestre (TWS)", ("fred20", "humphrey19"))
    st.selectbox("GIA (Fixe)", ("ICE-6G (VM5a) model (Peltier et al., 2015)",), disabled=True)

# Choix des sources des composantes
with col3:
    st.subheader("Effet Stérique")
    global_steric_choice = st.selectbox("Stérique Global", ("fred20", "levitus", "None"))
    global_steric = None if global_steric_choice == "None" else global_steric_choice
    
    steric_prod = st.selectbox("Produit Stérique Régional", ("EN4_22", "EN4_21", "IAP"))
    nb_regions = st.radio("Modèle stérique", ["2 région", "1 régions"], horizontal=True)
    
    if nb_regions == "1 région":
        reg_1 = st.selectbox("Région", ("NWS", "ENS", "EBB", "BB"))
        depth_1 = st.number_input("Profondeur (m)", value=3000, step=500)
        smooth_1 = st.slider("Lissage (années)", 1, 20, 9)
        opt_steric = [steric_prod, reg_1, depth_1, smooth_1]
    else:
        c1, c2 = st.columns(2)
        with c1:
            reg_1 = st.selectbox("Région R1", ("EBB", "ENS", "BB", "NWS"), index=0)
            depth_1 = st.number_input("Profondeur R1 (m)", value=500, step=100)
            smooth_1 = st.number_input("Liss. R1 (ans)", value=1, min_value=1)
        with c2:
            reg_2 = st.selectbox("Région R2", ("NWS", "ENS", "EBB", "BB"), index=0)
            depth_2 = st.number_input("Profondeur R2 (m)", value=4000, step=500)
            smooth_2 = st.number_input("Liss. R2 (ans)", value=13, min_value=1)
        opt_steric = [steric_prod, [reg_1, reg_2], [depth_1, depth_2], [smooth_1, smooth_2]]

with col4:
    st.subheader("Atmosphère & Marée")
    wind_method = st.selectbox("Méthode Vent / Pression", ("regression", "dynamical_model"))
    
    if wind_method == "regression":
        wind_model = st.selectbox("Forçage atmosphérique", ("ERA5", "NCEP1"))
        opt_nodal = st.selectbox("Cycle nodal", ("potential", "regression"))
    else:
        wind_model = st.selectbox("Modèle barotrope", ("GTSM2", "GTSM", "WAQUA"))
        opt_nodal = "potential"
        st.info("Cycle nodal forcé sur 'potential' avec un modèle dynamique.")
        
    opt_wind_ibe = [wind_method, wind_model]

# --- CALCUL ET AFFICHAGE ---
st.divider()

CACHE_DIR = "budgets"
def get_budget_filepath(localisation, opt_sl, opt_steric, opt_glaciers, 
                        opt_antarctica, opt_greenland, opt_tws, 
                        opt_wind_ibe, opt_nodal, global_steric):
    """Génère un nom de fichier propre et unique basé sur les options choisies."""
    # Nettoyage des listes pour le nom de fichier (ex: ['EBB', 'NWS'] -> EBB-NWS)
    if isinstance(opt_steric[1], list):
        reg_str = "-".join(opt_steric[1])
        depth_str = "-".join(map(str, opt_steric[2]))
        smooth_str = "-".join(map(str, opt_steric[3]))
    else:
        reg_str = str(opt_steric[1])
        depth_str = str(opt_steric[2])
        smooth_str = str(opt_steric[3])
        
    steric_str = f"{opt_steric[0]}_{reg_str}_{depth_str}m_{smooth_str}y"
    wind_str = f"{opt_wind_ibe[0]}-{opt_wind_ibe[1]}"
    site_str = localisation.replace(" ", "_").replace("(", "").replace(")", "")
    
    filename = (
        f"budget_{site_str}_{opt_sl}_st-{steric_str}_"
        f"gl-{opt_glaciers}_ant-{opt_antarctica}_gr-{opt_greenland}_"
        f"tws-{opt_tws}_w-{wind_str}_nod-{opt_nodal}_gst-{global_steric}.csv"
    )
    return os.path.join(CACHE_DIR, filename)

filepath = get_budget_filepath(localisation, opt_sl, opt_steric, opt_glaciers,opt_antarctica, opt_greenland, opt_tws,opt_wind_ibe, opt_nodal, global_steric)

fichier_existe = os.path.exists(filepath)
if fichier_existe:
    st.info(f"💾 Calcul déjà en cache : `{os.path.basename(filepath)}`")
else:
    st.warning("⚙️ Nouveau jeu de paramètres : calcul requis.")

if st.button("📊 Charger / Calculer et Tracer le budget", type="primary"):
    try:
        if fichier_existe:
            with st.spinner("Chargement depuis le fichier CSV..."):
                # index_col=0 est crucial pour récupérer les années comme index du DataFrame
                budget = pd.read_csv(filepath, index_col=0)
        else:
            with st.spinner("Calcul en cours (première exécution)..."):
                budget = slc.local_budget(
                    location, opt_sl, opt_steric, opt_glaciers,
                    opt_antarctica, opt_greenland, opt_tws, opt_wind_ibe,
                    opt_nodal, global_steric, True
                )
                # Sauvegarde en CSV sur le disque
                budget.to_csv(filepath)
                st.success(f"Sauvegardé dans `{filepath}`")

        # Extraction de la sous-période
        df_sub = budget.loc[periode[0]:periode[1]]

        col1, col2 = st.columns([1, 1]) # Donne un peu plus de place au graphique
        
        with col1:
            fig, ax = slc.plot_budget(localisation, df_sub)
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            st.subheader("Performance du budget")
            
            # Nettoyage des NaN éventuels sur Obs et Total pour éviter les erreurs de calcul
            valid = df_sub[['Obs', 'Total']]#.dropna()
            obs = valid['Obs']
            rec = valid['Total']
            diff = rec - obs
            diff -= diff.mean() # centrage

            # Calcul des 4 métriques clés
            rmse = np.sqrt(np.mean(diff**2))
            corr = obs.corr(rec)
            ecart_max = np.max(np.abs(diff))
            nse = 1 - (np.sum(diff**2) / np.sum((obs - np.mean(obs))**2))

            # Affichage propre en grille 2x2
            m1, m2 = st.columns(2)
            m1.metric("RMSE", f"{rmse:.2f} cm", help="Erreur quadratique moyenne (plus c'est bas, mieux c'est)")
            m2.metric("Ecart maximal", f"{ecart_max:+.2f} cm", help="Écart maximal absolu sur la période")

            m3, m4 = st.columns(2)
            m3.metric("Corrélation (r)", f"{corr:.2f}", help="Synchronisation des variations (-1 à 1)")
            m4.metric("Score NSE", f"{nse:.2f}", help="• NSE = 1. Correspondance parfaite entre le modèle et le signal réel. • NSE = 0. Le modèle n'est pas plus précis que la simple moyenne des observations (seuil critique entre un bon et un mauvais modèle). • NSE < 0. La moyenne observée est un meilleur prédicteur que le modèle lui-même.")

    except Exception as e:
        st.error(f"Erreur : {e}")