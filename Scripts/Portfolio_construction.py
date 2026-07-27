import numpy as np
import pandas as pd

from Config_paramtres import (
    BENCHMARK_NAME,
    INITIAL_CAPITAL,
    INITIAL_WEIGHTS,
    MARKET_FILES,
    SOURCE_DATA_DIR,
)

from Scripts.data_cleaning import (
    load_market_data,
)


class Portfolio:
    """
    Construit le portefeuille à partir de données
    de marché déjà nettoyées et synchronisées.
    """

    def __init__(
        self,
        market_prices: pd.DataFrame,
        weights: dict[str, float],
        initial_capital: float,
        benchmark_name: str,
    ):
        self.market_prices = (
            market_prices.copy()
        )

        self.benchmark_name = (
            benchmark_name
        )

        self.initial_capital = float(
            initial_capital
        )

        if self.benchmark_name not in self.market_prices.columns:
            raise ValueError(
                f"Le benchmark {self.benchmark_name} "
                "n'existe pas dans les données."
            )

        # Séparation benchmark / actifs
        self.benchmark_prices = (
            self.market_prices[
                self.benchmark_name
            ].copy()
        )

        self.prices = (
            self.market_prices
            .drop(
                columns=[
                    self.benchmark_name
                ]
            )
            .copy()
        )

        self.weights = pd.Series(
            weights,
            dtype=float,
        )

        self._validate_inputs()

        # Tous les rendements sont calculés
        # depuis la même DataFrame synchronisée
        all_returns = (
            self.market_prices
            .pct_change()
            .dropna()
        )

        self.asset_returns = (
            all_returns[
                self.prices.columns
            ]
        )

        self.benchmark_returns = (
            all_returns[
                self.benchmark_name
            ]
        )

        self.portfolio_returns = (
            self.asset_returns
            .dot(self.weights)
        )

        self.capital_allocation = (
            self.weights
            * self.initial_capital
        )

        self.portfolio_value = (
            self.initial_capital
            * (
                1
                + self.portfolio_returns
            ).cumprod()
        )

    def _validate_inputs(self) -> None:

        if self.market_prices.empty:
            raise ValueError(
                "Les données de marché sont vides."
            )

        if self.initial_capital <= 0:
            raise ValueError(
                "Le capital initial doit être positif."
            )

        asset_names = list(
            self.prices.columns
        )

        weight_names = list(
            self.weights.index
        )

        missing_weights = (
            set(asset_names)
            - set(weight_names)
        )

        if missing_weights:
            raise ValueError(
                "Poids manquants pour : "
                f"{sorted(missing_weights)}"
            )

        extra_weights = (
            set(weight_names)
            - set(asset_names)
        )

        if extra_weights:
            raise ValueError(
                "Poids définis pour des actifs inconnus : "
                f"{sorted(extra_weights)}"
            )

        self.weights = (
            self.weights
            .reindex(asset_names)
        )

        if (self.weights < 0).any():
            raise ValueError(
                "Les poids négatifs ne sont pas autorisés."
            )

        if not np.isclose(
            self.weights.sum(),
            1.0,
            atol=1e-8,
        ):
            raise ValueError(
                "La somme des poids doit être égale à 1. "
                f"Somme actuelle : "
                f"{self.weights.sum():.8f}"
            )

    def display_portfolio(self) -> None:

        portfolio_table = pd.DataFrame({
            "Weight": self.weights,
            "Weight_Percentage": (
                self.weights * 100
            ),
            "Capital_Allocation_MAD": (
                self.capital_allocation
            ),
            "Initial_Price": (
                self.prices.iloc[0]
            ),
            "Latest_Price": (
                self.prices.iloc[-1]
            ),
        })

        print(
            "\nCOMPOSITION DU PORTEFEUILLE"
        )
        print("=" * 70)

        print(
            portfolio_table.round({
                "Weight": 4,
                "Weight_Percentage": 2,
                "Capital_Allocation_MAD": 2,
                "Initial_Price": 2,
                "Latest_Price": 2,
            })
        )

        print(
            f"\nBenchmark : "
            f"{self.benchmark_name}"
        )

        print(
            f"Somme des poids : "
            f"{self.weights.sum() * 100:.2f} %"
        )

        print(
            f"Capital initial : "
            f"{self.initial_capital:,.2f} MAD"
        )

        print(
            f"Valeur historique finale : "
            f"{self.portfolio_value.iloc[-1]:,.2f} MAD"
        )


def build_initial_portfolio() -> Portfolio:
    """
    Charge les données synchronisées,
    puis construit le portefeuille.
    """

    market_prices = load_market_data(
        source_directory=SOURCE_DATA_DIR,
        market_files=MARKET_FILES,
        alignment_method="inner",
    )

    portfolio = Portfolio(
        market_prices=market_prices,
        weights=INITIAL_WEIGHTS,
        initial_capital=INITIAL_CAPITAL,
        benchmark_name=BENCHMARK_NAME,
    )

    return portfolio