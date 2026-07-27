import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def generate_random_weights(
    asset_names: list[str],
) -> pd.Series:
    """
    Génère une seule répartition aléatoire
    long-only dont la somme est égale à 100 %.

    Une nouvelle répartition est créée
    à chaque exécution du programme.
    """

    number_of_assets = len(asset_names)

    if number_of_assets == 0:
        raise ValueError(
            "La liste des actifs est vide."
        )

    random_values = np.random.random(
        number_of_assets
    )

    normalized_weights = (
        random_values
        / random_values.sum()
    )

    return pd.Series(
        normalized_weights,
        index=asset_names,
        name="Random_Weight",
    )


def calculate_random_portfolio(
    asset_returns: pd.DataFrame,
    initial_capital: float,
) -> dict:
    """
    Génère des poids aléatoires puis calcule :

    - les rendements du portefeuille ;
    - la valeur historique du portefeuille ;
    - le rendement cumulé ;
    - le rendement moyen annualisé ;
    - la volatilité annualisée.
    """

    if asset_returns.empty:
        raise ValueError(
            "La DataFrame des rendements est vide."
        )

    clean_returns = (
        asset_returns
        .dropna()
        .copy()
    )

    random_weights = generate_random_weights(
        asset_names=list(
            clean_returns.columns
        )
    )

    portfolio_returns = (
        clean_returns
        .dot(random_weights)
    )

    portfolio_value = (
        initial_capital
        * (
            1
            + portfolio_returns
        ).cumprod()
    )

    cumulative_return = (
        portfolio_value.iloc[-1]
        / initial_capital
        - 1
    )

    annualized_return = (
        portfolio_returns.mean()
        * 250
    )

    annualized_volatility = (
        portfolio_returns.std(ddof=1)
        * np.sqrt(250)
    )

    return {
        "weights": random_weights,
        "portfolio_returns": portfolio_returns,
        "portfolio_value": portfolio_value,
        "cumulative_return": cumulative_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
    }


def display_random_portfolio(
    random_portfolio: dict,
    initial_capital: float,
) -> None:
    """
    Affiche les poids et les métriques principales
    du portefeuille aléatoire.
    """

    weights = random_portfolio[
        "weights"
    ]

    portfolio_value = random_portfolio[
        "portfolio_value"
    ]

    print(
        "\nPORTEFEUILLE À POIDS ALÉATOIRES"
    )
    print("=" * 70)

    print(
        "\nPoids générés :"
    )

    for asset_name, weight in weights.items():
        print(
            f"{asset_name:<15} : "
            f"{weight:.2%}"
        )

    print(
        f"\nSomme des poids            : "
        f"{weights.sum():.2%}"
    )

    print(
        f"Capital initial            : "
        f"{initial_capital:,.2f} MAD"
    )

    print(
        f"Valeur finale              : "
        f"{portfolio_value.iloc[-1]:,.2f} MAD"
    )

    print(
        f"Rendement cumulé           : "
        f"{random_portfolio['cumulative_return']:.2%}"
    )

    print(
        f"Rendement moyen annualisé  : "
        f"{random_portfolio['annualized_return']:.2%}"
    )

    print(
        f"Volatilité annualisée      : "
        f"{random_portfolio['annualized_volatility']:.2%}"
    )


def plot_random_portfolio(
    random_portfolio: dict,
    initial_capital: float,
) -> None:
    """
    Affiche simplement :

    1. la répartition aléatoire des poids ;
    2. l'évolution historique du portefeuille.
    """

    weights = random_portfolio[
        "weights"
    ]

    portfolio_value = random_portfolio[
        "portfolio_value"
    ]

    # Graphique des poids

    plt.figure(
        figsize=(10, 5)
    )

    plt.bar(
        weights.index,
        weights.values,
    )

    plt.title(
        "Répartition aléatoire des poids"
    )

    plt.xlabel(
        "Actifs"
    )

    plt.ylabel(
        "Poids"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    plt.show()

    # Graphique de la valeur du portefeuille

    plt.figure(
        figsize=(10, 5)
    )

    plt.plot(
        portfolio_value.index,
        portfolio_value.values,
        label="Portefeuille aléatoire",
    )

    plt.axhline(
        y=initial_capital,
        linestyle="--",
        label="Capital initial",
    )

    plt.title(
        "Évolution historique du portefeuille aléatoire"
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Valeur du portefeuille en MAD"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    plt.show()