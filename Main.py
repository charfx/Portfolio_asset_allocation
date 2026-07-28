import matplotlib.pyplot as plt

from Config_paramtres import (
    BENCHMARK_NAME,
    CONFIDENCE_LEVEL,
    INITIAL_WEIGHTS,
    RISK_FREE_RATE,
    TRADING_DAYS,
)

from Scripts.Portfolio_construction import (
    build_initial_portfolio,
)

from Scripts.Quantitative_metrics import (
    PortfolioMetrics,
)

from Scripts.Stocks_quant import (
    StockQuantAnalyzer,
)

from Scripts.Monte_carlo import (
    MonteCarloPortfolio,
)


def main() -> None:

    # ============================================================
    # 1. CONSTRUCTION DU PORTEFEUILLE ACTUEL
    # ============================================================

    portfolio = build_initial_portfolio()

    portfolio.display_portfolio()

    # ============================================================
    # 2. ANALYSE QUANTITATIVE DES ACTIONS
    # ============================================================

    stock_analyzer = StockQuantAnalyzer(
        asset_returns=portfolio.asset_returns,
        benchmark_returns=portfolio.benchmark_returns,
        weights=portfolio.weights,
        trading_days=TRADING_DAYS,
        risk_free_rate=RISK_FREE_RATE,
        confidence_level=CONFIDENCE_LEVEL,
    )

    stock_analyzer.generate_analysis_table()

    stock_analyzer.display_analysis_table()

    potential_intruders = (
        stock_analyzer
        .rank_potential_intruders()
    )

    print(
        "\nCLASSEMENT DES ACTIFS "
        "POTENTIELLEMENT PROBLÉMATIQUES"
    )
    print("=" * 120)

    print(
        potential_intruders[
            [
                "CAGR",
                "Sharpe_Ratio",
                "Sortino_Ratio",
                "Maximum_Drawdown",
                "Calmar_Ratio",
                "Beta_MASI",
                "Correlation_MASI",
                "Historical_CVaR",
                "Weakness_Score",
            ]
        ].round(4)
    )

    correlation_matrix = (
        stock_analyzer
        .get_correlation_matrix()
    )

    print(
        "\nMATRICE DE CORRÉLATION DES ACTIONS"
    )
    print("=" * 100)

    print(
        correlation_matrix.round(3)
    )

    # ============================================================
    # 3. MÉTRIQUES DU PORTEFEUILLE ACTUEL
    # ============================================================

    metrics = PortfolioMetrics(
        portfolio_returns=portfolio.portfolio_returns,
        benchmark_returns=portfolio.benchmark_returns,
        initial_capital=portfolio.initial_capital,
        risk_free_rate=RISK_FREE_RATE,
        trading_days=TRADING_DAYS,
        confidence_level=CONFIDENCE_LEVEL,
    )

    metrics.display_summary()

    # ============================================================
    # 4. VISUALISATION DU PORTEFEUILLE VS MASI
    # ============================================================

    portfolio_cumulative_return = (
        1
        + portfolio.portfolio_returns
    ).cumprod() - 1

    benchmark_cumulative_return = (
        1
        + portfolio.benchmark_returns
    ).cumprod() - 1

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        portfolio_cumulative_return,
        label="Portefeuille",
    )

    plt.plot(
        benchmark_cumulative_return,
        label=BENCHMARK_NAME,
    )

    plt.title(
        "Performance du portefeuille vs benchmark"
    )

    plt.xlabel(
        "Date"
    )

    plt.ylabel(
        "Rendement cumulé composé"
    )

    plt.legend()

    plt.grid(
        alpha=0.25
    )

    plt.tight_layout()

    plt.show()

    # ============================================================
    # 5. VÉRIFICATION DES DONNÉES
    # ============================================================

    print(
        "\nVÉRIFICATION DES DONNÉES DE MARCHÉ"
    )
    print("=" * 70)

    print(
        portfolio.market_prices.head()
    )

    print(
        "\nColonnes disponibles :"
    )

    print(
        portfolio.market_prices.columns.tolist()
    )

    print(
        "\nDimensions :"
    )

    print(
        portfolio.market_prices.shape
    )

    print(
        "\nObservations portefeuille :"
    )

    print(
        len(
            portfolio.portfolio_returns
        )
    )

    print(
        "\nObservations MASI :"
    )

    print(
        len(
            portfolio.benchmark_returns
        )
    )

    print(
        "\nVariance MASI :"
    )

    print(
        portfolio.benchmark_returns.var(
            ddof=1
        )
    )

    # ============================================================
    # 6. PRÉPARATION DES ACTIFS POUR MONTE CARLO
    # ============================================================

    # ADI reste disponible dans l'analyse historique,
    # mais elle est exclue de l'univers Monte Carlo.

    monte_carlo_asset_returns = (
        portfolio.asset_returns
        .drop(
            columns=["ADI"],
            errors="ignore",
        )
        .copy()
    )

    print(
        "\nACTIFS UTILISÉS DANS MONTE CARLO"
    )
    print("=" * 70)

    print(
        monte_carlo_asset_returns.columns.tolist()
    )

    # ============================================================
    # 7. CRÉATION DU MOTEUR MONTE CARLO
    # ============================================================

    monte_carlo = MonteCarloPortfolio(
        asset_returns=monte_carlo_asset_returns,
        benchmark_returns=portfolio.benchmark_returns,
        trading_days=TRADING_DAYS,
        risk_free_rate=RISK_FREE_RATE,
        confidence_level=CONFIDENCE_LEVEL,
        random_seed=42,
    )

    # ============================================================
    # 8. EXÉCUTION DES SIMULATIONS
    # ============================================================

    simulation_results = (
        monte_carlo
        .run_simulations(
            number_of_simulations=10_000
        )
    )
    # ============================================================
# SÉLECTION DU PORTEFEUILLE OPTIMAL FINAL
# ============================================================

    selected_portfolios = (
        monte_carlo
        .select_optimal_portfolios(
            minimum_cagr=0.24,
            minimum_sharpe=1.10,
            maximum_drawdown=-0.185,
            maximum_beta=0.90,
            maximum_cvar=0.031,
            maximum_volatility=0.22,
        )
    )

    print(
        "\nNOMBRE DE PORTEFEUILLES ADMISSIBLES :",
        len(
            selected_portfolios
        ),
    )

    robust_optimal_weights = (
        monte_carlo
        .get_robust_optimal_weights(
            selected_portfolios=selected_portfolios,
            top_n=100,
        )
    )

    final_optimal_result = (
        monte_carlo
        .calculate_metrics_from_weights(
            robust_optimal_weights
        )
    )

    monte_carlo.display_final_optimal_portfolio(
        final_optimal_result
    )

    print(
        "\nDIMENSIONS DES RÉSULTATS MONTE CARLO"
    )
    print("=" * 70)

    print(
        simulation_results.shape
    )

    # ============================================================
    # 9. EXTRACTION DES PORTEFEUILLES PRINCIPAUX
    # ============================================================

    maximum_sharpe_portfolio = (
        monte_carlo
        .get_maximum_sharpe_portfolio()
    )

    maximum_calmar_portfolio = (
        monte_carlo
        .get_maximum_calmar_portfolio()
    )

    minimum_drawdown_portfolio = (
        monte_carlo
        .get_minimum_drawdown_portfolio()
    )

    minimum_volatility_portfolio = (
        monte_carlo
        .get_minimum_volatility_portfolio()
    )

    monte_carlo.display_portfolio(
        portfolio_result=maximum_sharpe_portfolio,
        title="PORTEFEUILLE AU SHARPE MAXIMAL",
    )

    monte_carlo.display_portfolio(
        portfolio_result=maximum_calmar_portfolio,
        title="PORTEFEUILLE AU CALMAR MAXIMAL",
    )

    monte_carlo.display_portfolio(
        portfolio_result=minimum_drawdown_portfolio,
        title="PORTEFEUILLE AU DRAWDOWN MINIMAL",
    )

    monte_carlo.display_portfolio(
        portfolio_result=minimum_volatility_portfolio,
        title="PORTEFEUILLE À VOLATILITÉ MINIMALE",
    )

    # ============================================================
    # 10. POIDS ACTUELS SANS ADI
    # ============================================================

    current_weights_without_adi = {
        asset_name: weight
        for asset_name, weight
        in INITIAL_WEIGHTS.items()
        if asset_name != "ADI"
    }

    # Vérification importante :
    # les poids doivent totaliser exactement 100 %.

    current_weights_sum = sum(
        current_weights_without_adi.values()
    )

    print(
        "\nSomme des poids actuels sans ADI :",
        current_weights_sum,
    )

    if not abs(
        current_weights_sum - 1.0
    ) < 1e-8:
        raise ValueError(
            "Les poids actuels sans ADI "
            "ne totalisent pas 100 %."
        )

    # ============================================================
    # 11. VISUALISATION MONTE CARLO
    # ============================================================

    monte_carlo.plot_simulations(
        current_weights=current_weights_without_adi
    )

    # ============================================================
    # 12. FILTRAGE MULTI-CRITÈRES
    # ============================================================

    selected_portfolios = (
        monte_carlo
        .filter_portfolios(
            minimum_cagr=0.20,
            minimum_sharpe=1.00,
            maximum_drawdown=-0.18,
            maximum_beta=0.90,
            maximum_cvar=0.03,
        )
    )

    print(
        "\nPORTEFEUILLES RESPECTANT "
        "LES CONTRAINTES"
    )
    print("=" * 100)

    print(
        "Nombre de portefeuilles retenus :",
        len(selected_portfolios),
    )

    if not selected_portfolios.empty:

        metric_columns = [
            "CAGR",
            "Annualized_Volatility",
            "Sharpe_Ratio",
            "Sortino_Ratio",
            "Maximum_Drawdown",
            "Calmar_Ratio",
            "Historical_VaR",
            "Historical_CVaR",
            "Beta_MASI",
        ]

        weight_columns = [
            column
            for column
            in selected_portfolios.columns
            if column.startswith(
                "Weight_"
            )
        ]

        print(
            selected_portfolios[
                metric_columns
                + weight_columns
            ]
            .head(10)
            .round(4)
        )

    else:
        print(
            "Aucun portefeuille ne respecte "
            "toutes les contraintes."
        )


if __name__ == "__main__":
    main()