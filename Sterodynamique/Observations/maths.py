import numpy as np
from scipy import stats
import pymc as pm
import matplotlib.pyplot as plt
import arviz as az
import statsmodels.api as sm
from scipy.stats import shapiro, probplot
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.diagnostic import het_breuschpagan
import pandas as pd

def regression_multilineaire(ssh, u, v):
    # Identification des valeurs valides (ex: exclure la terre ferme)
    valid = np.isfinite(ssh) & np.isfinite(u) & np.isfinite(v)
    n_valid = np.sum(valid)

    # Il faut au moins plus de données que de paramètres (Intercept + U + V = 3)
    # On met une sécurité à 10 pour le calcul des p-valeurs
    if n_valid < 10:
        return (
            np.full_like(ssh, np.nan),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
        )

    # 1. Construction de la matrice des variables explicatives
    X = np.column_stack([np.ones(n_valid), u[valid], v[valid]])
    y = ssh[valid]

    # 2. Régression multilinéaire (Moindres carrés)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)

    # 3. Calcul des prédictions et des résidus
    y_pred = X @ beta
    residual_valid = y - y_pred

    # Reconstruction du vecteur de résidus complet (avec NaNs sur la terre)
    residual = np.full_like(ssh, np.nan, dtype=float)
    residual[valid] = residual_valid

    # 4. Calcul du R² (Coefficient de détermination)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    ss_res = np.sum(residual_valid**2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    # 5. Calcul des p-valeurs pour chaque coefficient (t-test)
    # Degrés de liberté : N - K - 1 (K = 2 prédicteurs : u et v)
    dof = n_valid - 3
    # Variance des résidus
    mse = ss_res / dof
    # Matrice de covariance des coefficients
    covariance_matrix = mse * np.linalg.inv(X.T @ X)
    # Erreurs standards des coefficients (racine de la diagonale)
    se_coefficients = np.sqrt(np.diag(covariance_matrix))

    # Calcul des statistiques t et des p-valeurs (loi de Student bilatérale)
    t_stats = beta / se_coefficients
    p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=dof))

    # beta[0]=Intercept, beta[1]=u, beta[2]=v
    # p_values[1]=p-valeur de u, p_values[2]=p-valeur de v
    return (
        residual,
        beta[0],
        beta[1],
        beta[2],
        r2,
        p_values[1],
        p_values[2],
    )

def display_test_result(name, objective, H0, H1, statistic,
                        p_value, alpha=0.05):

    print("\n" + "=" * 65)
    print(f"TEST : {name.upper()}")
    print("=" * 65)

    print(f"\nObjectif : {objective}")

    print("\nHypothèses :")
    print(f"H0 : {H0}")
    print(f"H1 : {H1}")

    print("\nRésultats :")
    print(f"Statistique du test : {statistic:.4f}")
    print(f"P-value             : {p_value:.5f}")
    print(f"Seuil de significativité : {alpha:.2f}")

    print("\nConclusion :")

    if p_value > alpha:
        print("DÉCISION : NON-REJET DE H0")
        print("La p-value est supérieure au seuil de significativité.")
        print("Les données ne fournissent pas suffisamment d'éléments")
        print("pour rejeter H0.")
    else:
        print("DÉCISION : REJET DE H0")
        print("La p-value est inférieure ou égale au seuil de significativité.")
        print("Les données fournissent des éléments statistiques")
        print("contre H0.")

    print("=" * 65)

def Bayesian_analysis(ssh, years):

    # PRÉPARATION DES DONNÉES

    ssh = np.asarray(ssh)
    years = np.asarray(years)

    years_mean = years.mean()
    t = years - years_mean

    with pm.Model() as model:

        # Priors
        beta0 = pm.Normal("beta0", mu=0, sigma=10)
        beta1 = pm.Normal("beta1", mu=0, sigma=5)
        sigma = pm.Exponential("sigma", lam=1)

        # Modèle linéaire
        mu = beta0 + beta1 * t

        # Vraisemblance
        likelihood = pm.Normal("SSH_obs",mu=mu,sigma=sigma,observed=ssh)

        # Échantillonnage MCMC
        trace = pm.sample(draws=2000,tune=1000,chains=4,return_inferencedata=True)

    # EXTRACTION DES DISTRIBUTIONS A POSTERIORI

    beta0_samples = trace.posterior["beta0"].values.flatten()
    beta1_samples = trace.posterior["beta1"].values.flatten()
    sigma_samples = trace.posterior["sigma"].values.flatten()

    # Statistiques de beta1
    beta1_mean = beta1_samples.mean()
    beta1_std = beta1_samples.std()

    ci_lower, ci_upper = np.quantile(beta1_samples,[0.025, 0.975])

    prob_positive = np.mean(beta1_samples > 0)

    # AFFICHAGE DES RÉSULTATS

    print("\n" + "=" * 65)
    print("                 RÉGRESSION BAYÉSIENNE")
    print("=" * 65)

    print("\nStatistiques a posteriori :")

    print(f"\nPente beta1       : {beta1_mean:.4f} mm/an")
    print(f"Écart-type        : {beta1_std:.4f} mm/an")

    print(
        f"IC de crédibilité 95 % : "
        f"[{ci_lower:.4f} ; {ci_upper:.4f}] mm/an"
    )

    print(f"P(beta1 > 0)      : {prob_positive:.3%}")

    print("\nRésumé des distributions a posteriori :")

    summary = az.summary(
        trace,
        var_names=["beta0", "beta1", "sigma"]
    )

    print(summary)

    # ==========================================================
    # 5. TEST DE NORMALITÉ DE LA DISTRIBUTION DE BETA1
    # ==========================================================

    shapiro_stat, shapiro_p = shapiro(beta1_samples)

    display_test_result(
        name="Shapiro-Wilk",
        objective="Examiner la normalité de la distribution a posteriori de beta1.",
        H0="La distribution de beta1 est normale.",
        H1="La distribution de beta1 n'est pas normale.",
        statistic=shapiro_stat,
        p_value=shapiro_p
    )

    # ==========================================================
    # 6. HISTOGRAMME DE BETA1
    # ==========================================================

    plt.figure(figsize=(9, 5))

    plt.hist(
        beta1_samples,
        bins=50,
        density=True,
        alpha=0.7,
        color="steelblue",
        edgecolor="white"
    )

    plt.axvline(
        beta1_mean,
        color="red",
        linestyle="--",
        label=f"Moyenne : {beta1_mean:.2f} mm/an"
    )

    

    plt.axvline(
        ci_lower,
        color="orange",
        linestyle=":",
        label="IC de crédibilité 95 %"
    )

    plt.axvline(
        ci_upper,
        color="orange",
        linestyle=":"
    )

    plt.xlabel(r"$\beta_1$ (mm/an)")
    plt.ylabel("Densité de probabilité")
    plt.title("Distribution a posteriori de la tendance SSH")

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 7. QQ-PLOT DE BETA1
    # ==========================================================

    plt.figure(figsize=(7, 7))

    probplot(beta1_samples, dist="norm", plot=plt)

    plt.title("QQ-plot de la distribution a posteriori de beta1")
    plt.xlabel("Quantiles théoriques d'une loi normale")
    plt.ylabel("Quantiles observés de beta1")

    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    return trace, beta0_samples, beta1_samples

def OLS_analysis(ssh, years):

    # ==========================================================
    # 1. PRÉPARATION DES DONNÉES
    # ==========================================================

    ssh = np.asarray(ssh)
    years = np.asarray(years)

    years_mean = years.mean()
    t = years - years_mean

    X = sm.add_constant(t)

    # ==========================================================
    # 2. RÉGRESSION OLS
    # ==========================================================

    model = sm.OLS(ssh, X)
    results = model.fit()

    beta0 = results.params[0]
    beta1 = results.params[1]

    residuals = results.resid

    # ==========================================================
    # 3. RÉSULTATS DE LA RÉGRESSION
    # ==========================================================

    beta0_std = results.bse[0]
    beta1_std = results.bse[1]

    ci = results.conf_int(alpha=0.05)

    ci_lower = ci[1, 0]
    ci_upper = ci[1, 1]

    p_value = results.pvalues[1]

    r2 = results.rsquared
    sigma = np.sqrt(results.mse_resid)

    print("\n" + "=" * 65)
    print("                    RÉGRESSION OLS")
    print("=" * 65)

    print(f"\nNombre d'observations : {len(ssh)}")

    print(f"\nOrdonnée à l'origine beta0 : {beta0:.4f}")
    print(f"Pente beta1                : {beta1:.4f} mm/an")

    print(f"Erreur standard             : {beta1_std:.4f} mm/an")

    print(
        f"IC à 95 %                   : "
        f"[{ci_lower:.4f} ; {ci_upper:.4f}] mm/an"
    )

    print(f"P-value de beta1            : {p_value:.5f}")
    print(f"Coefficient R²              : {r2:.4f}")
    print(f"Écart-type des résidus      : {sigma:.4f} mm")

    # ==========================================================
    # 4. DIAGNOSTIC 1 : CENTRAGE DES ERREURS
    # ==========================================================

    residual_mean = np.mean(residuals)

    print("\n" + "=" * 65)
    print("              DIAGNOSTIC : CENTRAGE DES ERREURS")
    print("=" * 65)

    print("\nObjectif : Vérifier que les erreurs sont centrées.")

    print("\nHypothèse théorique :")
    print("E[epsilon_i] = 0")

    print("\nRésultat :")
    print(f"Moyenne empirique des résidus : {residual_mean:.10f}")

    print("\nInterprétation :")

    print(
        "Dans une régression OLS avec constante, "
        "la moyenne des résidus est théoriquement nulle."
    )

    print(
        "Ce résultat est une propriété de l'estimation OLS "
        "et non un test statistique indépendant."
    )

    # ==========================================================
    # 5. DIAGNOSTIC 2 : INDÉPENDANCE DES ERREURS
    # ==========================================================

    print("\n" + "=" * 65)
    print("             DIAGNOSTIC : INDÉPENDANCE DES ERREURS")
    print("=" * 65)

    # Autocorrélation des résidus
    max_lags = len(residuals) // 2 - 1

    if max_lags >= 1:

        plt.figure(figsize=(9, 5))

        plot_acf(
            residuals,
            lags=max_lags,
            alpha=0.05
        )

        plt.title("Autocorrélation des résidus")
        plt.xlabel("Retard (lag)")
        plt.ylabel("Autocorrélation")

        plt.grid(alpha=0.2)
        plt.tight_layout()
        plt.show()

    # Test de Ljung-Box
    lb = acorr_ljungbox(
        residuals,
        lags=[1, 2, 3, 4],
        return_df=True
    )

    print("\nRésultats du test de Ljung-Box :")

    for lag, row in lb.iterrows():

        display_test_result(
            name=f"Ljung-Box (lag {lag})",
            objective=f"Détecter une autocorrélation des résidus jusqu'au retard {lag}.",
            H0=f"Absence d'autocorrélation jusqu'au retard {lag}.",
            H1=f"Présence d'autocorrélation jusqu'au retard {lag}.",
            statistic=row["lb_stat"],
            p_value=row["lb_pvalue"]
        )

    # ==========================================================
    # 6. DIAGNOSTIC 3 : HOMOSCÉDASTICITÉ
    # ==========================================================

    bp_test = het_breuschpagan(residuals, X)

    bp_stat = bp_test[0]
    bp_pvalue = bp_test[1]

    display_test_result(
        name="Breusch-Pagan",
        objective="Vérifier si la variance des erreurs est constante.",
        H0="Var(epsilon_i) = sigma² : les erreurs sont homoscédastiques.",
        H1="La variance des erreurs n'est pas constante.",
        statistic=bp_stat,
        p_value=bp_pvalue
    )

    # ==========================================================
    # 7. DIAGNOSTIC 4 : NORMALITÉ DES ERREURS
    # ==========================================================

    shapiro_stat, shapiro_p = stats.shapiro(residuals)

    display_test_result(
        name="Shapiro-Wilk",
        objective="Vérifier si les résidus sont compatibles avec une loi normale.",
        H0="Les erreurs suivent une loi normale.",
        H1="Les erreurs ne suivent pas une loi normale.",
        statistic=shapiro_stat,
        p_value=shapiro_p
    )

    # ==========================================================
    # 8. QQ-PLOT DES RÉSIDUS
    # ==========================================================

    plt.figure(figsize=(7, 6))

    stats.probplot(
        residuals,
        dist="norm",
        plot=plt
    )

    plt.title("QQ-plot des résidus OLS")
    plt.xlabel("Quantiles théoriques d'une loi normale")
    plt.ylabel("Quantiles observés des résidus")

    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    return results

def compare_regressions(ssh, years, ols_results, trace):

    # ==========================================================
    # 1. PRÉPARATION DES DONNÉES
    # ==========================================================

    ssh = np.asarray(ssh)
    years = np.asarray(years)

    years_mean = years.mean()
    t = years - years_mean

    # ==========================================================
    # 2. EXTRACTION DES COEFFICIENTS OLS
    # ==========================================================

    beta0_ols = ols_results.params[0]
    beta1_ols = ols_results.params[1]

    # ==========================================================
    # 3. EXTRACTION DES COEFFICIENTS BAYÉSIENS
    # ==========================================================

    beta0_samples = trace.posterior["beta0"].values.flatten()
    beta1_samples = trace.posterior["beta1"].values.flatten()

    beta0_bayes = beta0_samples.mean()
    beta1_bayes = beta1_samples.mean()

    # ==========================================================
    # 4. CALCUL DES DROITES ESTIMÉES
    # ==========================================================

    ssh_ols = beta0_ols + beta1_ols * t

    ssh_bayes = beta0_bayes + beta1_bayes * t

    # ==========================================================
    # 5. COMPARAISON GRAPHIQUE
    # ==========================================================

    plt.figure(figsize=(11, 6))

    plt.scatter(
        years,
        ssh,
        color="steelblue",
        alpha=0.7,
        label="Observations SSH"
    )

    plt.plot(
        years,
        ssh_ols,
        color="red",
        linewidth=2,
        label=f"OLS : {beta1_ols:.3f} mm/an"
    )

    plt.plot(
        years,
        ssh_bayes,
        color="green",
        linestyle="--",
        linewidth=2,
        label=f"Bayésien : {beta1_bayes:.3f} mm/an"
    )

    plt.xlabel("Année")
    plt.ylabel("SSH (mm)")

    plt.title("Comparaison des tendances SSH : OLS vs Bayésien")

    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.show()

    # ==========================================================
    # 6. COMPARAISON NUMÉRIQUE
    # ==========================================================

    print("\n" + "=" * 65)
    print("             COMPARAISON OLS / BAYÉSIEN")
    print("=" * 65)

    comparison = pd.DataFrame(
        {
            "OLS": [beta0_ols, beta1_ols],
            "Bayésien": [beta0_bayes, beta1_bayes]
        },
        index=["beta0", "beta1 (mm/an)"]
    )

    print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))
