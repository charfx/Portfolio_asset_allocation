import numpy as np
import pandas as pd


class StockQuantAnalyzer:
    """
    Analyse quantitative individuelle des actifs
    composant un portefeuille.

    L'objectif est de déterminer :
    - quels actifs créent du rendement ;
    - quels actifs créent le plus de risque ;
    - quels actifs présentent les plus mauvais drawdowns ;
    - quels actifs sont fortement dépendants du marché ;
    - quels actifs détériorent le rendement ajusté du risque.
    """

    def __init__(
        self,
        asset_returns: pd.DataFrame,
        benchmark_returns: pd.Series,
        weights: pd.Series | dict[str, float] | None = None,
        trading_days: int = 250,
        risk_free_rate: float = 0.025,
        confidence_level: float = 0.95,
    ):
        self.asset_returns = (
            asset_returns
            .copy()
            .dropna(how="all")
        )

        self.benchmark_returns = (
            benchmark_returns
            .copy()
            .rename("Benchmark")
        )

        self.trading_days = int(
            trading_days
        )

        self.risk_free_rate = float(
            risk_free_rate
        )

        self.confidence_level = float(
            confidence_level
        )

        self.asset_names = list(
            self.asset_returns.columns
        )

        if weights is None:
            self.weights = None
        else:
            self.weights = pd.Series(
                weights,
                dtype=float,
            ).reindex(
                self.asset_names
            )

        self.analysis_table: pd.DataFrame | None = None

        self._validate_inputs()

    def _validate_inputs(self) -> None:
        """
        Vérifie la cohérence des données fournies.
        """

        if self.asset_returns.empty:
            raise ValueError(
                "La DataFrame des rendements est vide."
            )

        if self.benchmark_returns.empty:
            raise ValueError(
                "La série des rendements du benchmark est vide."
            )

        if self.trading_days <= 0:
            raise ValueError(
                "TRADING_DAYS doit être positif."
            )

        if not 0 < self.confidence_level < 1:
            raise ValueError(
                "Le niveau de confiance doit être compris entre 0 et 1."
            )

        if self.weights is not None:
            if self.weights.isna().any():
                raise ValueError(
                    "Certains actifs ne possèdent pas de poids."
                )

            if not np.isclose(
                self.weights.sum(),
                1.0,
                atol=1e-8,
            ):
                raise ValueError(
                    "La somme des poids doit être égale à 1."
                )

    @staticmethod
    def _calculate_cumulative_return(
        returns: pd.Series,
    ) -> float:
        """
        Calcule le rendement cumulé composé.
        """

        if returns.empty:
            return np.nan

        return float(
            (1 + returns).prod() - 1
        )

    def _calculate_cagr(
        self,
        returns: pd.Series,
    ) -> float:
        """
        Calcule le taux de croissance annuel composé.
        """

        if returns.empty:
            return np.nan

        number_of_periods = len(
            returns
        )

        number_of_years = (
            number_of_periods
            / self.trading_days
        )

        if number_of_years <= 0:
            return np.nan

        final_growth_factor = float(
            (1 + returns).prod()
        )

        if final_growth_factor <= 0:
            return np.nan

        return float(
            final_growth_factor
            ** (1 / number_of_years)
            - 1
        )

    @staticmethod
    def _calculate_maximum_drawdown(
        returns: pd.Series,
    ) -> float:
        """
        Calcule le maximum drawdown historique.
        """

        if returns.empty:
            return np.nan

        wealth_index = (
            1
            + returns
        ).cumprod()

        running_maximum = (
            wealth_index
            .cummax()
        )

        drawdown = (
            wealth_index
            / running_maximum
            - 1
        )

        return float(
            drawdown.min()
        )

    def _calculate_downside_deviation(
        self,
        returns: pd.Series,
    ) -> float:
        """
        Calcule la downside deviation annualisée.

        Seuls les rendements négatifs sont retenus.
        """

        negative_returns = returns[
            returns < 0
        ]

        if negative_returns.empty:
            return 0.0

        return float(
            negative_returns.std(
                ddof=1
            )
            * np.sqrt(
                self.trading_days
            )
        )

    def _calculate_beta(
        self,
        asset_returns: pd.Series,
    ) -> float:
        """
        Calcule le bêta d'un actif par rapport au benchmark.
        """

        aligned_returns = pd.concat(
            [
                asset_returns.rename("Asset"),
                self.benchmark_returns,
            ],
            axis=1,
            join="inner",
        ).dropna()

        if len(aligned_returns) < 2:
            return np.nan

        benchmark_variance = (
            aligned_returns[
                "Benchmark"
            ].var(
                ddof=1
            )
        )

        if np.isclose(
            benchmark_variance,
            0.0,
        ):
            return np.nan

        covariance = (
            aligned_returns[
                "Asset"
            ].cov(
                aligned_returns[
                    "Benchmark"
                ]
            )
        )

        return float(
            covariance
            / benchmark_variance
        )

    def _calculate_correlation(
        self,
        asset_returns: pd.Series,
    ) -> float:
        """
        Calcule la corrélation entre l'actif
        et le benchmark.
        """

        aligned_returns = pd.concat(
            [
                asset_returns.rename("Asset"),
                self.benchmark_returns,
            ],
            axis=1,
            join="inner",
        ).dropna()

        if len(aligned_returns) < 2:
            return np.nan

        return float(
            aligned_returns[
                "Asset"
            ].corr(
                aligned_returns[
                    "Benchmark"
                ]
            )
        )

    def _calculate_var(
        self,
        returns: pd.Series,
    ) -> float:
        """
        Calcule la VaR historique positive.

        Exemple :
        VaR = 3 % signifie un seuil de perte de 3 %.
        """

        quantile = (
            1
            - self.confidence_level
        )

        return float(
            -returns.quantile(
                quantile
            )
        )

    def _calculate_cvar(
        self,
        returns: pd.Series,
    ) -> float:
        """
        Calcule la perte moyenne observée
        au-delà du seuil VaR.
        """

        quantile = (
            1
            - self.confidence_level
        )

        var_threshold = (
            returns.quantile(
                quantile
            )
        )

        tail_losses = returns[
            returns <= var_threshold
        ]

        if tail_losses.empty:
            return np.nan

        return float(
            -tail_losses.mean()
        )

    def _calculate_alpha(
        self,
        asset_annual_return: float,
        beta: float,
    ) -> float:
        """
        Alpha annualisé simplifié basé sur le CAPM.
        """

        benchmark_annual_return = float(
            self.benchmark_returns.mean()
            * self.trading_days
        )

        if np.isnan(beta):
            return np.nan

        expected_capm_return = (
            self.risk_free_rate
            + beta
            * (
                benchmark_annual_return
                - self.risk_free_rate
            )
        )

        return float(
            asset_annual_return
            - expected_capm_return
        )

    def _calculate_risk_contributions(
        self,
    ) -> pd.DataFrame | None:
        """
        Calcule la contribution de chaque actif
        à la volatilité totale du portefeuille.
        """

        if self.weights is None:
            return None

        covariance_matrix = (
            self.asset_returns
            .cov()
            * self.trading_days
        )

        weights_array = (
            self.weights
            .to_numpy()
        )

        covariance_array = (
            covariance_matrix
            .to_numpy()
        )

        portfolio_variance = float(
            weights_array.T
            @ covariance_array
            @ weights_array
        )

        portfolio_volatility = float(
            np.sqrt(
                max(
                    portfolio_variance,
                    0.0,
                )
            )
        )

        if np.isclose(
            portfolio_volatility,
            0.0,
        ):
            return None

        marginal_risk_contribution = (
            covariance_array
            @ weights_array
            / portfolio_volatility
        )

        component_risk_contribution = (
            weights_array
            * marginal_risk_contribution
        )

        percentage_risk_contribution = (
            component_risk_contribution
            / portfolio_volatility
        )

        return pd.DataFrame(
            {
                "Marginal_Risk_Contribution": (
                    marginal_risk_contribution
                ),
                "Risk_Contribution": (
                    component_risk_contribution
                ),
                "Risk_Contribution_Pct": (
                    percentage_risk_contribution
                ),
            },
            index=self.asset_names,
        )

    def generate_analysis_table(
        self,
    ) -> pd.DataFrame:
        """
        Génère le tableau quantitatif complet
        pour tous les actifs.
        """

        results = []

        risk_contributions = (
            self._calculate_risk_contributions()
        )

        for asset_name in self.asset_names:
            returns = (
                self.asset_returns[
                    asset_name
                ]
                .dropna()
            )

            average_period_return = float(
                returns.mean()
            )

            annualized_return = float(
                average_period_return
                * self.trading_days
            )

            cumulative_return = (
                self._calculate_cumulative_return(
                    returns
                )
            )

            cagr = self._calculate_cagr(
                returns
            )

            period_volatility = float(
                returns.std(
                    ddof=1
                )
            )

            annualized_volatility = float(
                period_volatility
                * np.sqrt(
                    self.trading_days
                )
            )

            if np.isclose(
                annualized_volatility,
                0.0,
            ):
                sharpe_ratio = np.nan
            else:
                sharpe_ratio = (
                    annualized_return
                    - self.risk_free_rate
                ) / annualized_volatility

            downside_deviation = (
                self._calculate_downside_deviation(
                    returns
                )
            )

            if np.isclose(
                downside_deviation,
                0.0,
            ):
                sortino_ratio = np.nan
            else:
                sortino_ratio = (
                    annualized_return
                    - self.risk_free_rate
                ) / downside_deviation

            maximum_drawdown = (
                self._calculate_maximum_drawdown(
                    returns
                )
            )

            if (
                np.isnan(maximum_drawdown)
                or np.isclose(
                    maximum_drawdown,
                    0.0,
                )
            ):
                calmar_ratio = np.nan
            else:
                calmar_ratio = (
                    cagr
                    / abs(
                        maximum_drawdown
                    )
                )

            beta = self._calculate_beta(
                returns
            )

            correlation_with_masi = (
                self._calculate_correlation(
                    returns
                )
            )

            alpha = self._calculate_alpha(
                asset_annual_return=annualized_return,
                beta=beta,
            )

            historical_var = (
                self._calculate_var(
                    returns
                )
            )

            historical_cvar = (
                self._calculate_cvar(
                    returns
                )
            )

            result = {
                "Asset": asset_name,
                "Observations": len(returns),
                "Average_Period_Return": average_period_return,
                "Annualized_Return": annualized_return,
                "Cumulative_Return": cumulative_return,
                "CAGR": cagr,
                "Period_Volatility": period_volatility,
                "Annualized_Volatility": annualized_volatility,
                "Downside_Deviation": downside_deviation,
                "Sharpe_Ratio": sharpe_ratio,
                "Sortino_Ratio": sortino_ratio,
                "Maximum_Drawdown": maximum_drawdown,
                "Calmar_Ratio": calmar_ratio,
                "Beta_MASI": beta,
                "Correlation_MASI": correlation_with_masi,
                "Alpha_CAPM": alpha,
                "Historical_VaR": historical_var,
                "Historical_CVaR": historical_cvar,
            }

            if self.weights is not None:
                weight = float(
                    self.weights[
                        asset_name
                    ]
                )

                result[
                    "Weight"
                ] = weight

                result[
                    "Return_Contribution"
                ] = (
                    weight
                    * annualized_return
                )

                if risk_contributions is not None:
                    result[
                        "Risk_Contribution"
                    ] = float(
                        risk_contributions.loc[
                            asset_name,
                            "Risk_Contribution",
                        ]
                    )

                    result[
                        "Risk_Contribution_Pct"
                    ] = float(
                        risk_contributions.loc[
                            asset_name,
                            "Risk_Contribution_Pct",
                        ]
                    )

            results.append(
                result
            )

        self.analysis_table = (
            pd.DataFrame(
                results
            )
            .set_index(
                "Asset"
            )
        )

        return self.analysis_table

    def display_analysis_table(
        self,
    ) -> None:
        """
        Affiche le tableau principal
        avec un format lisible.
        """

        if self.analysis_table is None:
            self.generate_analysis_table()

        display_columns = [
            "Annualized_Return",
            "CAGR",
            "Annualized_Volatility",
            "Sharpe_Ratio",
            "Sortino_Ratio",
            "Maximum_Drawdown",
            "Calmar_Ratio",
            "Beta_MASI",
            "Correlation_MASI",
            "Alpha_CAPM",
            "Historical_VaR",
            "Historical_CVaR",
        ]

        if self.weights is not None:
            display_columns.extend(
                [
                    "Weight",
                    "Return_Contribution",
                    "Risk_Contribution_Pct",
                ]
            )

        table = (
            self.analysis_table[
                display_columns
            ]
            .copy()
        )

        percentage_columns = [
            "Annualized_Return",
            "CAGR",
            "Annualized_Volatility",
            "Maximum_Drawdown",
            "Alpha_CAPM",
            "Historical_VaR",
            "Historical_CVaR",
            "Weight",
            "Return_Contribution",
            "Risk_Contribution_Pct",
        ]

        for column in percentage_columns:
            if column in table.columns:
                table[column] = (
                    table[column]
                    * 100
                )

        print(
            "\nANALYSE QUANTITATIVE PAR ACTION"
        )
        print("=" * 150)

        print(
            table.round(4)
        )

    def rank_potential_intruders(
        self,
    ) -> pd.DataFrame:
        """
        Classe les actifs présentant potentiellement
        le profil rendement-risque le moins favorable.

        Cette fonction ne décide pas automatiquement
        qu'une action doit être supprimée.
        """

        if self.analysis_table is None:
            self.generate_analysis_table()

        ranking = (
            self.analysis_table[
                [
                    "CAGR",
                    "Sharpe_Ratio",
                    "Sortino_Ratio",
                    "Maximum_Drawdown",
                    "Calmar_Ratio",
                    "Beta_MASI",
                    "Correlation_MASI",
                    "Historical_CVaR",
                ]
            ]
            .copy()
        )

        # Rang 1 = résultat le moins favorable.

        ranking[
            "Rank_CAGR"
        ] = ranking[
            "CAGR"
        ].rank(
            ascending=True,
            method="min",
        )

        ranking[
            "Rank_Sharpe"
        ] = ranking[
            "Sharpe_Ratio"
        ].rank(
            ascending=True,
            method="min",
        )

        ranking[
            "Rank_Sortino"
        ] = ranking[
            "Sortino_Ratio"
        ].rank(
            ascending=True,
            method="min",
        )

        ranking[
            "Rank_Drawdown"
        ] = ranking[
            "Maximum_Drawdown"
        ].rank(
            ascending=True,
            method="min",
        )

        ranking[
            "Rank_Calmar"
        ] = ranking[
            "Calmar_Ratio"
        ].rank(
            ascending=True,
            method="min",
        )

        ranking[
            "Rank_CVaR"
        ] = ranking[
            "Historical_CVaR"
        ].rank(
            ascending=False,
            method="min",
        )

        ranking[
            "Weakness_Score"
        ] = ranking[
            [
                "Rank_CAGR",
                "Rank_Sharpe",
                "Rank_Sortino",
                "Rank_Drawdown",
                "Rank_Calmar",
                "Rank_CVaR",
            ]
        ].mean(
            axis=1
        )

        return (
            ranking
            .sort_values(
                "Weakness_Score",
                ascending=True,
            )
        )

    def get_correlation_matrix(
        self,
    ) -> pd.DataFrame:
        """
        Retourne la matrice de corrélation
        entre les différentes actions.
        """

        return (
            self.asset_returns
            .corr()
        )