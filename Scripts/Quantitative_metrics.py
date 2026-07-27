import numpy as np
import pandas as pd

class PortfolioMetrics:
    def __init__(
        self,
        portfolio_returns: pd.Series,
        initial_capital: float,
        risk_free_rate: float = 0.0,
        trading_days: int = 250,
        confidence_level: float = 0.95,
        benchmark_returns: pd.Series | None = None,
    ):
        self.portfolio_returns = portfolio_returns.dropna().copy()
        self.initial_capital = float(initial_capital)
        self.risk_free_rate = float(risk_free_rate)
        self.trading_days = int(trading_days)
        self.confidence_level = float(confidence_level)
        self.benchmark_returns = (
                None
                if benchmark_returns is None
                else benchmark_returns.dropna().copy()
            )
        self._validate_inputs()

    def _validate_inputs(self) -> None:
        if self.portfolio_returns.empty:
            raise ValueError(
                "La série des rendements du portefeuille est vide."
            )

        if self.initial_capital <= 0:
            raise ValueError(
                "Le capital initial doit être strictement positif."
            )

        if self.trading_days <= 0:
            raise ValueError(
                "Le nombre de séances annuelles doit être positif."
            )

        if not 0 < self.confidence_level < 1:
            raise ValueError(
                "Le niveau de confiance doit être compris entre 0 et 1."
            )

    def mean_period_return(self) -> float:
        """
        Rendement arithmétique moyen par observation.
        """

        return self.portfolio_returns.mean()

    def annualized_mean_return(self) -> float:
        """
        Rendement moyen arithmétique annualisé.

        E[R_annuel] = moyenne périodique × nombre de périodes annuelles
        """

        return (
            self.mean_period_return()
            * self.trading_days
        )
    def cumulative_return(self) -> float:
        """
        Rendement total composé sur toute la période.
        """

        return (
            (1 + self.portfolio_returns).prod()
            - 1
        )

    def historical_cagr(self) -> float:
        """
        Calcule le CAGR en utilisant la durée calendaire réelle.
        """

        start_date = self.portfolio_returns.index.min()
        end_date = self.portfolio_returns.index.max()

        number_of_days = (
            end_date - start_date
        ).days

        years = number_of_days / 365.25

        if years <= 0:
            raise ValueError(
                "La période historique est insuffisante "
                "pour calculer le CAGR."
            )

        growth_factor = (
            1 + self.cumulative_return()
        )

        return (
            growth_factor ** (1 / years)
            - 1
        )

    def period_volatility(self) -> float:
        """
        Écart-type des rendements par observation.
        """

        return self.portfolio_returns.std(
            ddof=1
        )

    def annualized_volatility(self) -> float:
        """
        Volatilité annualisée.

        sigma_annuelle = sigma_périodique × sqrt(trading_days)
        """

        return (
            self.period_volatility()
            * np.sqrt(self.trading_days)
        )

    def sharpe_ratio(self) -> float:
        """
        Ratio de Sharpe annualisé.
        """

        volatility = self.annualized_volatility()

        if np.isclose(volatility, 0):
            return np.nan

        excess_return = (
            self.annualized_mean_return()
            - self.risk_free_rate
        )

        return excess_return / volatility

    def wealth_index(self) -> pd.Series:
        """
        Valeur historique du portefeuille.
        """

        return (
            self.initial_capital
            * (1 + self.portfolio_returns).cumprod()
        )

    def drawdown_series(self) -> pd.Series:
        """
        Série historique des drawdowns.
        """

        wealth = self.wealth_index()

        running_maximum = wealth.cummax()

        drawdown = (
            wealth / running_maximum
            - 1
        )

        return drawdown

    def maximum_drawdown(self) -> float:
        """
        Perte maximale depuis un sommet historique.
        """

        return self.drawdown_series().min()

    def historical_var_return(self) -> float:
        """
        VaR historique exprimée en rendement positif de perte.

        Exemple :
        0.02 signifie une VaR de 2 %.
        """

        tail_probability = (
            1 - self.confidence_level
        )

        return -self.portfolio_returns.quantile(
            tail_probability
        )

    def historical_var_amount(self) -> float:
        """
        VaR historique exprimée en MAD.
        """

        return (
            self.initial_capital
            * self.historical_var_return()
        )

    def historical_cvar_return(self) -> float:
        """
        CVaR historique exprimée en rendement positif de perte.
        """

        tail_probability = (
            1 - self.confidence_level
        )

        threshold = self.portfolio_returns.quantile(
            tail_probability
        )

        tail_losses = self.portfolio_returns[
            self.portfolio_returns <= threshold
        ]

        if tail_losses.empty:
            return np.nan

        return -tail_losses.mean()

    def historical_cvar_amount(self) -> float:
        """
        CVaR historique exprimée en MAD.
        """

        return (
            self.initial_capital
            * self.historical_cvar_return()
        )
    def portfolio_beta(self) -> float:
        """
        Calcule le bêta du portefeuille
        par rapport au MASI.
        """

        if self.benchmark_returns is None:
            return np.nan

        aligned_returns = pd.concat(
            [
                self.portfolio_returns.rename(
                    "Portfolio"
                ),
                self.benchmark_returns.rename(
                    "Benchmark"
                ),
            ],
            axis=1,
            join="inner",
        ).dropna()

        if len(aligned_returns) < 2:
            return np.nan

        benchmark_variance = (
            aligned_returns[
                "Benchmark"
            ].var(ddof=1)
        )

        if (
            pd.isna(benchmark_variance)
            or np.isclose(
                benchmark_variance,
                0.0,
            )
        ):
            return np.nan

        covariance = (
            aligned_returns[
                "Portfolio"
            ].cov(
                aligned_returns[
                    "Benchmark"
                ]
            )
        )

        if pd.isna(covariance):
            return np.nan

        return (
            covariance
            / benchmark_variance
        )

    def summary(self) -> dict:
        """
        Retourne toutes les métriques principales.
        """

        return {
            "mean_period_return": self.mean_period_return(),
            "annualized_mean_return": self.annualized_mean_return(),
            "cumulative_return": self.cumulative_return(),
            "historical_cagr": self.historical_cagr(),
            "period_volatility": self.period_volatility(),
            "annualized_volatility": self.annualized_volatility(),
            "sharpe_ratio": self.sharpe_ratio(),
            "maximum_drawdown": self.maximum_drawdown(),
            "historical_var_return": self.historical_var_return(),
            "historical_var_amount": self.historical_var_amount(),
            "historical_cvar_return": self.historical_cvar_return(),
            "historical_cvar_amount": self.historical_cvar_amount(),
            "portfolio_beta": self.portfolio_beta(),
        }

    def display_summary(self) -> None:
        """
        Affiche les métriques dans un format lisible.
        """

        metrics = self.summary()

        print("\nMÉTRIQUES QUANTITATIVES DU PORTEFEUILLE")
        print("=" * 70)

        print(
            f"Rendement moyen par période : "
            f"{metrics['mean_period_return']:.4%}"
        )

        print(
            f"Rendement moyen annualisé   : "
            f"{metrics['annualized_mean_return']:.2%}"
        )

        print(
            f"Rendement cumulé            : "
            f"{metrics['cumulative_return']:.2%}"
        )

        print(
            f"CAGR historique             : "
            f"{metrics['historical_cagr']:.2%}"
        )

        print(
            f"Volatilité par période      : "
            f"{metrics['period_volatility']:.4%}"
        )

        print(
            f"Volatilité annualisée       : "
            f"{metrics['annualized_volatility']:.2%}"
        )

        print(
            f"Ratio de Sharpe             : "
            f"{metrics['sharpe_ratio']:.4f}"
        )

        print(
            f"Maximum drawdown            : "
            f"{metrics['maximum_drawdown']:.2%}"
        )

        print(
            f"VaR historique "
            f"{self.confidence_level:.0%}      : "
            f"{metrics['historical_var_return']:.2%}"
        )

        print(
            f"VaR historique en MAD       : "
            f"{metrics['historical_var_amount']:,.2f} MAD"
        )

        print(
            f"CVaR historique "
            f"{self.confidence_level:.0%}     : "
            f"{metrics['historical_cvar_return']:.2%}"
        )

        print(
            f"CVaR historique en MAD      : "
            f"{metrics['historical_cvar_amount']:,.2f} MAD"
        )
        print(
            f"Bêta du portefeuille        : "
            f"{metrics['portfolio_beta']:.4f}"  
        )