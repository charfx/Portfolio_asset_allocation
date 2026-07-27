from Config_paramtres import (
    CONFIDENCE_LEVEL,
    RISK_FREE_RATE,
    TRADING_DAYS,
    BENCHMARK_NAME,
    INITIAL_CAPITAL,
    INITIAL_WEIGHTS,
)

from Scripts.Portfolio_construction import (
    build_initial_portfolio,
)

from Scripts.Quantitative_metrics import (
    PortfolioMetrics,
)



def main():

    portfolio = build_initial_portfolio()

    portfolio.display_portfolio()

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
        len(portfolio.portfolio_returns)
    )

    print(
        "\nObservations MASI :"
    )
    print(
        len(portfolio.benchmark_returns)
    )

    print(
        "\nVariance MASI :"
    )
    print(
        portfolio.benchmark_returns.var()
    )
    metrics = PortfolioMetrics(
        portfolio_returns=(
            portfolio.portfolio_returns
        ),
        benchmark_returns=(
            portfolio.benchmark_returns
        ),
        initial_capital=(
            portfolio.initial_capital
        ),
        risk_free_rate=(
            RISK_FREE_RATE
        ),
        trading_days=(
            TRADING_DAYS
        ),
        confidence_level=(
            CONFIDENCE_LEVEL
        ),
    )

    metrics.display_summary()


if __name__ == "__main__":
    main()