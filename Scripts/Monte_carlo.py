import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class MonteCarloPortfolio:
    """
    Simulation Monte Carlo des allocations d'un portefeuille.

    Important :
    - les rendements futurs ne sont pas simulés ;
    - les rendements historiques sont conservés ;
    - seuls les poids des actifs sont générés aléatoirement ;
    - portefeuille long-only ;
    - somme des poids égale à 100 %.
    """
    
    def __init__(
        self,
        asset_returns: pd.DataFrame,
        benchmark_returns: pd.Series,
        trading_days: int = 250,
        risk_free_rate: float = 0.025,
        confidence_level: float = 0.95,
        random_seed: int | None = 42,
    ):
        self.asset_returns = (
            asset_returns
            .copy()
            .dropna()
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

        self.random_seed = random_seed

        self.asset_names = list(
            self.asset_returns.columns
        )

        self.number_of_assets = len(
            self.asset_names
        )

        self.simulation_results: pd.DataFrame | None = None
        
        self._validate_inputs()

    def _validate_inputs(self) -> None:
        """
        Vérifie les données avant simulation.
        """

        if self.asset_returns.empty:
            raise ValueError(
                "La DataFrame des rendements est vide."
            )

        if self.number_of_assets < 2:
            raise ValueError(
                "Il faut au moins deux actifs "
                "pour effectuer une simulation."
            )

        if self.benchmark_returns.empty:
            raise ValueError(
                "Les rendements du benchmark sont vides."
            )

        if self.trading_days <= 0:
            raise ValueError(
                "TRADING_DAYS doit être positif."
            )

        if not 0 < self.confidence_level < 1:
            raise ValueError(
                "CONFIDENCE_LEVEL doit être compris "
                "entre 0 et 1."
            )

        if not isinstance(
            self.asset_returns.index,
            pd.DatetimeIndex,
        ):
            raise TypeError(
                "L'index des rendements doit être "
                "un DatetimeIndex."
            )

    def _align_benchmark_returns(
        self,
    ) -> pd.Series:
        """
        Aligne le benchmark avec les dates
        des rendements des actifs.
        """

        aligned_data = pd.concat(
            [
                self.asset_returns,
                self.benchmark_returns,
            ],
            axis=1,
            join="inner",
        ).dropna()

        if aligned_data.empty:
            raise ValueError(
                "Aucune date commune entre les actifs "
                "et le benchmark."
            )

        self.asset_returns = (
            aligned_data[
                self.asset_names
            ]
            .copy()
        )

        return (
            aligned_data[
                "Benchmark"
            ]
            .copy()
        )
    def normalize_metric(
        self,
        series: pd.Series,
    ) -> pd.Series:
        """
        Normalisation Min-Max entre 0 et 1.
        """

        minimum = series.min()
        maximum = series.max()

        denominator = (
            maximum
            - minimum
        )

        if np.isclose(
            denominator,
            0.0,
        ):
            return pd.Series(
                0.0,
                index=series.index,
            )

        return (
            series
            - minimum
        ) / denominator
    def select_optimal_portfolios(
        self,
        minimum_cagr: float = 0.24,
        minimum_sharpe: float = 1.10,
        maximum_drawdown: float = -0.185,
        maximum_beta: float = 0.90,
        maximum_cvar: float = 0.031,
        maximum_volatility: float = 0.22,
    ) -> pd.DataFrame:
        """
        Sélectionne les portefeuilles respectant
        les contraintes de gestion, puis calcule
        un score multi-critères.

        Les métriques favorisées sont :
        - CAGR élevé ;
        - Sharpe élevé ;
        - Calmar élevé ;
        - drawdown faible ;
        - bêta faible ;
        - CVaR faible.
        """

        self._check_simulations()

        selected = (
            self.simulation_results[
                (
                    self.simulation_results[
                        "CAGR"
                    ] >= minimum_cagr
                )
                &
                (
                    self.simulation_results[
                        "Sharpe_Ratio"
                    ] >= minimum_sharpe
                )
                &
                (
                    self.simulation_results[
                        "Maximum_Drawdown"
                    ] >= maximum_drawdown
                )
                &
                (
                    self.simulation_results[
                        "Beta_MASI"
                    ] <= maximum_beta
                )
                &
                (
                    self.simulation_results[
                        "Historical_CVaR"
                    ] <= maximum_cvar
                )
                &
                (
                    self.simulation_results[
                        "Annualized_Volatility"
                    ] <= maximum_volatility
                )
            ]
            .copy()
        )

        if selected.empty:
            raise ValueError(
                "Aucun portefeuille ne respecte "
                "les contraintes définies. "
                "Relâche légèrement les seuils."
            )

        # Plus élevé = meilleur

        selected[
            "Score_CAGR"
        ] = self.normalize_metric(
            selected[
                "CAGR"
            ]
        )

        selected[
            "Score_Sharpe"
        ] = self.normalize_metric(
            selected[
                "Sharpe_Ratio"
            ]
        )

        selected[
            "Score_Calmar"
        ] = self.normalize_metric(
            selected[
                "Calmar_Ratio"
            ]
        )

        # Maximum drawdown :
        # -15 % est meilleur que -22 %.
        # La normalisation directe fonctionne.

        selected[
            "Score_Drawdown"
        ] = self.normalize_metric(
            selected[
                "Maximum_Drawdown"
            ]
        )

        # Pour le bêta et la CVaR :
        # plus faible = meilleur.

        selected[
            "Score_Beta"
        ] = (
            1
            - self.normalize_metric(
                selected[
                    "Beta_MASI"
                ]
            )
        )

        selected[
            "Score_CVaR"
        ] = (
            1
            - self.normalize_metric(
                selected[
                    "Historical_CVaR"
                ]
            )
        )

        # Score adapté à ton objectif :
        # forte importance au drawdown et au Calmar.

        selected[
            "Final_Score"
        ] = (
            0.20
            * selected[
                "Score_CAGR"
            ]
            +
            0.15
            * selected[
                "Score_Sharpe"
            ]
            +
            0.25
            * selected[
                "Score_Calmar"
            ]
            +
            0.20
            * selected[
                "Score_Drawdown"
            ]
            +
            0.10
            * selected[
                "Score_Beta"
            ]
            +
            0.10
            * selected[
                "Score_CVaR"
            ]
        )

        return (
            selected
            .sort_values(
                "Final_Score",
                ascending=False,
            )
        )

    def get_robust_optimal_weights(
        self,
        selected_portfolios: pd.DataFrame,
        top_n: int = 100,
    ) -> pd.Series:
        """
        Calcule les poids finaux robustes
        comme médiane des meilleurs portefeuilles.

        On évite ainsi de retenir un seul tirage
        Monte Carlo potentiellement instable.
        """

        if selected_portfolios.empty:
            raise ValueError(
                "La sélection de portefeuilles est vide."
            )

        weight_columns = [
            column
            for column
            in selected_portfolios.columns
            if column.startswith(
                "Weight_"
            )
        ]

        if not weight_columns:
            raise ValueError(
                "Aucune colonne de poids trouvée."
            )

        number_to_keep = min(
            top_n,
            len(
                selected_portfolios
            ),
        )

        top_portfolios = (
            selected_portfolios
            .head(
                number_to_keep
            )
        )

        robust_weights = (
            top_portfolios[
                weight_columns
            ]
            .median()
        )

        # Retrait du préfixe Weight_

        robust_weights.index = (
            robust_weights.index
            .str.replace(
                "Weight_",
                "",
                regex=False,
            )
        )

        # Renormalisation pour garantir une somme à 100 %

        robust_weights = (
            robust_weights
            / robust_weights.sum()
        )

        robust_weights = (
            robust_weights
            .reindex(
                self.asset_names
            )
        )

        return robust_weights
    def calculate_metrics_from_weights(
        self,
        weights: pd.Series,
    ) -> dict:
        """
        Recalcule les métriques exactes
        du portefeuille final robuste.
        """

        weights = (
            pd.Series(
                weights,
                dtype=float,
            )
            .reindex(
                self.asset_names
            )
        )

        if weights.isna().any():
            raise ValueError(
                "Les poids finaux ne correspondent "
                "pas aux actifs Monte Carlo."
            )

        if not np.isclose(
            weights.sum(),
            1.0,
            atol=1e-8,
        ):
            raise ValueError(
                "La somme des poids finaux "
                "doit être égale à 1."
            )

        portfolio_returns = (
            self.asset_returns
            .dot(
                weights
            )
        )

        annualized_return = (
            portfolio_returns.mean()
            * self.trading_days
        )

        annualized_volatility = (
            portfolio_returns.std(
                ddof=1
            )
            * np.sqrt(
                self.trading_days
            )
        )

        sharpe_ratio = (
            annualized_return
            - self.risk_free_rate
        ) / annualized_volatility

        cumulative_growth = (
            1
            + portfolio_returns
        ).cumprod()

        cumulative_return = (
            cumulative_growth.iloc[-1]
            - 1
        )

        number_of_years = (
            len(
                portfolio_returns
            )
            / self.trading_days
        )

        cagr = (
            cumulative_growth.iloc[-1]
            ** (
                1
                / number_of_years
            )
            - 1
        )

        running_maximum = (
            cumulative_growth
            .cummax()
        )

        drawdown = (
            cumulative_growth
            / running_maximum
            - 1
        )

        maximum_drawdown = (
            drawdown.min()
        )

        calmar_ratio = (
            cagr
            / abs(
                maximum_drawdown
            )
        )

        negative_returns = (
            portfolio_returns[
                portfolio_returns < 0
            ]
        )

        downside_deviation = (
            negative_returns.std(
                ddof=1
            )
            * np.sqrt(
                self.trading_days
            )
        )

        sortino_ratio = (
            annualized_return
            - self.risk_free_rate
        ) / downside_deviation

        quantile_level = (
            1
            - self.confidence_level
        )

        var_threshold = (
            portfolio_returns.quantile(
                quantile_level
            )
        )

        historical_var = (
            -var_threshold
        )

        tail_returns = (
            portfolio_returns[
                portfolio_returns
                <= var_threshold
            ]
        )

        historical_cvar = (
            -tail_returns.mean()
        )

        aligned_data = pd.concat(
            [
                portfolio_returns.rename(
                    "Portfolio"
                ),
                self.benchmark_returns.rename(
                    "Benchmark"
                ),
            ],
            axis=1,
            join="inner",
        ).dropna()

        benchmark_variance = (
            aligned_data[
                "Benchmark"
            ].var(
                ddof=1
            )
        )

        beta = (
            aligned_data[
                "Portfolio"
            ].cov(
                aligned_data[
                    "Benchmark"
                ]
            )
            / benchmark_variance
        )

        return {
            "Weights": weights,
            "Portfolio_Returns": portfolio_returns,
            "Annualized_Return": annualized_return,
            "Cumulative_Return": cumulative_return,
            "CAGR": cagr,
            "Annualized_Volatility": annualized_volatility,
            "Sharpe_Ratio": sharpe_ratio,
            "Sortino_Ratio": sortino_ratio,
            "Maximum_Drawdown": maximum_drawdown,
            "Calmar_Ratio": calmar_ratio,
            "Historical_VaR": historical_var,
            "Historical_CVaR": historical_cvar,
            "Beta_MASI": beta,
        }
    def display_final_optimal_portfolio(
        self,
        optimal_result: dict,
    ) -> None:
        """
        Affiche le portefeuille final robuste.
        """

        print(
            "\nPORTEFEUILLE FINAL ROBUSTE"
        )
        print("=" * 75)

        print(
            f"Rendement annualisé     : "
            f"{optimal_result['Annualized_Return']:.2%}"
        )

        print(
            f"Rendement cumulé        : "
            f"{optimal_result['Cumulative_Return']:.2%}"
        )

        print(
            f"CAGR                    : "
            f"{optimal_result['CAGR']:.2%}"
        )

        print(
            f"Volatilité annualisée   : "
            f"{optimal_result['Annualized_Volatility']:.2%}"
        )

        print(
            f"Sharpe                  : "
            f"{optimal_result['Sharpe_Ratio']:.4f}"
        )

        print(
            f"Sortino                 : "
            f"{optimal_result['Sortino_Ratio']:.4f}"
        )

        print(
            f"Maximum drawdown        : "
            f"{optimal_result['Maximum_Drawdown']:.2%}"
        )

        print(
            f"Calmar                  : "
            f"{optimal_result['Calmar_Ratio']:.4f}"
        )

        print(
            f"VaR historique          : "
            f"{optimal_result['Historical_VaR']:.2%}"
        )

        print(
            f"CVaR historique         : "
            f"{optimal_result['Historical_CVaR']:.2%}"
        )

        print(
            f"Bêta MASI               : "
            f"{optimal_result['Beta_MASI']:.4f}"
        )

        print(
            "\nPOIDS FINAUX ROBUSTES"
        )

        for asset_name, weight in (
            optimal_result[
                "Weights"
            ].items()
        ):
            print(
                f"{asset_name:<15} : "
                f"{weight:.2%}"
            )

        print(
            f"\nSomme des poids         : "
            f"{optimal_result['Weights'].sum():.2%}"
        )
    def generate_random_weights(
        self,
        number_of_simulations: int,
        minimum_weight: float = 0.05,
        maximum_weight: float = 0.30,
    ) -> np.ndarray:
        """
        Génère des allocations long-only avec
        contraintes de poids minimum et maximum.
        """

        if number_of_simulations <= 0:
            raise ValueError(
                "Le nombre de simulations doit être positif."
            )

        if minimum_weight < 0:
            raise ValueError(
                "Le poids minimum ne peut pas être négatif."
            )

        if maximum_weight > 1:
            raise ValueError(
                "Le poids maximum ne peut pas dépasser 100 %."
            )

        if minimum_weight >= maximum_weight:
            raise ValueError(
                "Le poids minimum doit être inférieur "
                "au poids maximum."
            )

        if (
            minimum_weight * self.number_of_assets
            > 1
        ):
            raise ValueError(
                "Le poids minimum est incompatible "
                "avec le nombre d'actifs."
            )

        rng = np.random.default_rng(
            self.random_seed
        )

        valid_weights = []

        while len(valid_weights) < number_of_simulations:

            batch_size = max(
                5_000,
                number_of_simulations
                - len(valid_weights),
            )

            candidate_weights = rng.dirichlet(
                alpha=np.ones(
                    self.number_of_assets
                ),
                size=batch_size,
            )

            valid_mask = (
                (
                    candidate_weights
                    >= minimum_weight
                ).all(axis=1)
                &
                (
                    candidate_weights
                    <= maximum_weight
                ).all(axis=1)
            )

            valid_weights.extend(
                candidate_weights[
                    valid_mask
                ]
            )

        return np.asarray(
            valid_weights[
                :number_of_simulations
            ]
        )

    def run_simulations(
        self,
        number_of_simulations: int = 10_000,
    ) -> pd.DataFrame:
        """
        Exécute les simulations Monte Carlo.

        Pour chaque allocation, calcule :

        - rendement annualisé ;
        - rendement cumulé ;
        - CAGR ;
        - volatilité annualisée ;
        - Sharpe ;
        - Sortino ;
        - maximum drawdown ;
        - Calmar ;
        - VaR ;
        - CVaR ;
        - bêta par rapport au MASI.
        """

        benchmark_returns = (
            self._align_benchmark_returns()
        )

        weights_matrix = (
            self.generate_random_weights(
                number_of_simulations=number_of_simulations,
                minimum_weight=0.05,
                maximum_weight=0.30,
            )
        )

        returns_matrix = (
            self.asset_returns
            .to_numpy()
        )

        # Dimensions :
        #
        # returns_matrix :
        # observations × actifs
        #
        # weights_matrix.T :
        # actifs × simulations
        #
        # résultat :
        # observations × simulations

        portfolio_returns_matrix = (
            returns_matrix
            @ weights_matrix.T
        )

        number_of_periods = (
            portfolio_returns_matrix.shape[0]
        )

        number_of_years = (
            number_of_periods
            / self.trading_days
        )

        # Rendement moyen annualisé

        annualized_returns = (
            portfolio_returns_matrix.mean(
                axis=0
            )
            * self.trading_days
        )

        # Volatilité annualisée

        annualized_volatility = (
            portfolio_returns_matrix.std(
                axis=0,
                ddof=1,
            )
            * np.sqrt(
                self.trading_days
            )
        )

        # Sharpe

        sharpe_ratios = np.divide(
            annualized_returns
            - self.risk_free_rate,
            annualized_volatility,
            out=np.full(
                number_of_simulations,
                np.nan,
            ),
            where=annualized_volatility != 0,
        )

        # Rendements cumulés

        cumulative_growth = np.cumprod(
            1
            + portfolio_returns_matrix,
            axis=0,
        )

        final_growth = (
            cumulative_growth[-1]
        )

        cumulative_returns = (
            final_growth
            - 1
        )

        # CAGR

        cagr = np.where(
            final_growth > 0,
            final_growth
            ** (
                1
                / number_of_years
            )
            - 1,
            np.nan,
        )

        # Maximum Drawdown

        running_maximum = np.maximum.accumulate(
            cumulative_growth,
            axis=0,
        )

        drawdown_matrix = (
            cumulative_growth
            / running_maximum
            - 1
        )

        maximum_drawdowns = (
            drawdown_matrix.min(
                axis=0
            )
        )

        # Calmar

        calmar_ratios = np.divide(
            cagr,
            np.abs(
                maximum_drawdowns
            ),
            out=np.full(
                number_of_simulations,
                np.nan,
            ),
            where=maximum_drawdowns != 0,
        )

        # Downside deviation

        downside_returns = np.where(
            portfolio_returns_matrix < 0,
            portfolio_returns_matrix,
            np.nan,
        )

        downside_deviation = (
            np.nanstd(
                downside_returns,
                axis=0,
                ddof=1,
            )
            * np.sqrt(
                self.trading_days
            )
        )

        # Sortino

        sortino_ratios = np.divide(
            annualized_returns
            - self.risk_free_rate,
            downside_deviation,
            out=np.full(
                number_of_simulations,
                np.nan,
            ),
            where=downside_deviation != 0,
        )

        # VaR historique

        loss_quantile = (
            1
            - self.confidence_level
        )

        var_thresholds = np.quantile(
            portfolio_returns_matrix,
            loss_quantile,
            axis=0,
        )

        historical_var = (
            -var_thresholds
        )

        # CVaR historique

        historical_cvar = np.empty(
            number_of_simulations
        )

        for simulation_index in range(
            number_of_simulations
        ):
            simulation_returns = (
                portfolio_returns_matrix[
                    :,
                    simulation_index,
                ]
            )

            tail_returns = simulation_returns[
                simulation_returns
                <= var_thresholds[
                    simulation_index
                ]
            ]

            if len(tail_returns) == 0:
                historical_cvar[
                    simulation_index
                ] = np.nan
            else:
                historical_cvar[
                    simulation_index
                ] = -tail_returns.mean()

        # Bêta par rapport au MASI

        benchmark_array = (
            benchmark_returns
            .to_numpy()
        )

        benchmark_centered = (
            benchmark_array
            - benchmark_array.mean()
        )

        portfolio_centered = (
            portfolio_returns_matrix
            - portfolio_returns_matrix.mean(
                axis=0
            )
        )

        covariance_with_benchmark = (
            benchmark_centered
            @ portfolio_centered
        ) / (
            number_of_periods
            - 1
        )

        benchmark_variance = (
            benchmark_array.var(
                ddof=1
            )
        )

        if np.isclose(
            benchmark_variance,
            0.0,
        ):
            betas = np.full(
                number_of_simulations,
                np.nan,
            )
        else:
            betas = (
                covariance_with_benchmark
                / benchmark_variance
            )

        # Construction du tableau final

        results = pd.DataFrame({
            "Simulation": np.arange(
                1,
                number_of_simulations + 1,
            ),
            "Annualized_Return": annualized_returns,
            "Cumulative_Return": cumulative_returns,
            "CAGR": cagr,
            "Annualized_Volatility": annualized_volatility,
            "Sharpe_Ratio": sharpe_ratios,
            "Downside_Deviation": downside_deviation,
            "Sortino_Ratio": sortino_ratios,
            "Maximum_Drawdown": maximum_drawdowns,
            "Calmar_Ratio": calmar_ratios,
            "Historical_VaR": historical_var,
            "Historical_CVaR": historical_cvar,
            "Beta_MASI": betas,
        })

        for asset_index, asset_name in enumerate(
            self.asset_names
        ):
            results[
                f"Weight_{asset_name}"
            ] = weights_matrix[
                :,
                asset_index,
            ]

        self.simulation_results = results

        return self.simulation_results

    def _check_simulations(
        self,
    ) -> None:
        """
        Vérifie que les simulations existent.
        """

        if (
            self.simulation_results is None
            or self.simulation_results.empty
        ):
            raise ValueError(
                "Lance d'abord run_simulations()."
            )

    def get_maximum_sharpe_portfolio(
        self,
    ) -> pd.Series:
        """
        Retourne le portefeuille
        ayant le Sharpe maximal.
        """

        self._check_simulations()

        index = (
            self.simulation_results[
                "Sharpe_Ratio"
            ].idxmax()
        )

        return (
            self.simulation_results
            .loc[index]
        )

    def get_maximum_calmar_portfolio(
        self,
    ) -> pd.Series:
        """
        Retourne le portefeuille
        ayant le Calmar maximal.
        """

        self._check_simulations()

        index = (
            self.simulation_results[
                "Calmar_Ratio"
            ].idxmax()
        )

        return (
            self.simulation_results
            .loc[index]
        )

    def get_minimum_drawdown_portfolio(
        self,
    ) -> pd.Series:
        """
        Retourne le portefeuille
        dont le maximum drawdown est
        le moins profond.
        """

        self._check_simulations()

        index = (
            self.simulation_results[
                "Maximum_Drawdown"
            ].idxmax()
        )

        return (
            self.simulation_results
            .loc[index]
        )

    def get_minimum_volatility_portfolio(
        self,
    ) -> pd.Series:
        """
        Retourne le portefeuille
        ayant la volatilité minimale.
        """

        self._check_simulations()

        index = (
            self.simulation_results[
                "Annualized_Volatility"
            ].idxmin()
        )

        return (
            self.simulation_results
            .loc[index]
        )

    def filter_portfolios(
        self,
        minimum_cagr: float | None = None,
        minimum_sharpe: float | None = None,
        maximum_drawdown: float | None = None,
        maximum_beta: float | None = None,
        maximum_cvar: float | None = None,
    ) -> pd.DataFrame:
        """
        Filtre les portefeuilles selon
        plusieurs contraintes.

        Exemple :

        minimum_cagr=0.20
        minimum_sharpe=1.00
        maximum_drawdown=-0.18
        maximum_beta=0.90
        maximum_cvar=0.03
        """

        self._check_simulations()

        filtered_results = (
            self.simulation_results
            .copy()
        )

        if minimum_cagr is not None:
            filtered_results = filtered_results[
                filtered_results[
                    "CAGR"
                ]
                >= minimum_cagr
            ]

        if minimum_sharpe is not None:
            filtered_results = filtered_results[
                filtered_results[
                    "Sharpe_Ratio"
                ]
                >= minimum_sharpe
            ]

        if maximum_drawdown is not None:
            filtered_results = filtered_results[
                filtered_results[
                    "Maximum_Drawdown"
                ]
                >= maximum_drawdown
            ]

        if maximum_beta is not None:
            filtered_results = filtered_results[
                filtered_results[
                    "Beta_MASI"
                ]
                <= maximum_beta
            ]

        if maximum_cvar is not None:
            filtered_results = filtered_results[
                filtered_results[
                    "Historical_CVaR"
                ]
                <= maximum_cvar
            ]

        return (
            filtered_results
            .sort_values(
                "Calmar_Ratio",
                ascending=False,
            )
        )

    def display_portfolio(
        self,
        portfolio_result: pd.Series,
        title: str,
    ) -> None:
        """
        Affiche les métriques et les poids
        d'une simulation sélectionnée.
        """

        print(
            f"\n{title}"
        )
        print("=" * 75)

        print(
            f"Simulation              : "
            f"{int(portfolio_result['Simulation'])}"
        )

        print(
            f"Rendement annualisé     : "
            f"{portfolio_result['Annualized_Return']:.2%}"
        )

        print(
            f"Rendement cumulé        : "
            f"{portfolio_result['Cumulative_Return']:.2%}"
        )

        print(
            f"CAGR                    : "
            f"{portfolio_result['CAGR']:.2%}"
        )

        print(
            f"Volatilité annualisée   : "
            f"{portfolio_result['Annualized_Volatility']:.2%}"
        )

        print(
            f"Sharpe                  : "
            f"{portfolio_result['Sharpe_Ratio']:.4f}"
        )

        print(
            f"Sortino                 : "
            f"{portfolio_result['Sortino_Ratio']:.4f}"
        )

        print(
            f"Maximum drawdown        : "
            f"{portfolio_result['Maximum_Drawdown']:.2%}"
        )

        print(
            f"Calmar                  : "
            f"{portfolio_result['Calmar_Ratio']:.4f}"
        )

        print(
            f"VaR historique          : "
            f"{portfolio_result['Historical_VaR']:.2%}"
        )

        print(
            f"CVaR historique         : "
            f"{portfolio_result['Historical_CVaR']:.2%}"
        )

        print(
            f"Bêta MASI               : "
            f"{portfolio_result['Beta_MASI']:.4f}"
        )

        print(
            "\nPoids :"
        )

        for asset_name in self.asset_names:
            print(
                f"{asset_name:<15} : "
                f"{portfolio_result[f'Weight_{asset_name}']:.2%}"
            )

    def plot_simulations(
        self,
        current_weights: pd.Series | dict[str, float] | None = None,
    ) -> None:
        """
        Visualise les simulations dans
        l'espace volatilité / CAGR.

        La couleur représente le Sharpe.
        """

        self._check_simulations()

        maximum_sharpe = (
            self.get_maximum_sharpe_portfolio()
        )

        maximum_calmar = (
            self.get_maximum_calmar_portfolio()
        )

        minimum_drawdown = (
            self.get_minimum_drawdown_portfolio()
        )

        plt.figure(
            figsize=(12, 7)
        )

        scatter = plt.scatter(
            self.simulation_results[
                "Annualized_Volatility"
            ],
            self.simulation_results[
                "CAGR"
            ],
            c=self.simulation_results[
                "Sharpe_Ratio"
            ],
            s=12,
            alpha=0.55,
        )

        plt.colorbar(
            scatter,
            label="Ratio de Sharpe",
        )

        plt.scatter(
            maximum_sharpe[
                "Annualized_Volatility"
            ],
            maximum_sharpe[
                "CAGR"
            ],
            marker="*",
            s=250,
            label="Sharpe maximal",
        )

        plt.scatter(
            maximum_calmar[
                "Annualized_Volatility"
            ],
            maximum_calmar[
                "CAGR"
            ],
            marker="X",
            s=180,
            label="Calmar maximal",
        )

        plt.scatter(
            minimum_drawdown[
                "Annualized_Volatility"
            ],
            minimum_drawdown[
                "CAGR"
            ],
            marker="D",
            s=130,
            label="Drawdown minimal",
        )

        if current_weights is not None:
            current_weights = pd.Series(
                current_weights,
                dtype=float,
            ).reindex(
                self.asset_names
            )

            current_returns = (
                self.asset_returns
                .dot(
                    current_weights
                )
            )

            current_growth = (
                1
                + current_returns
            ).cumprod()

            current_cagr = (
                current_growth.iloc[-1]
                ** (
                    self.trading_days
                    / len(
                        current_returns
                    )
                )
                - 1
            )

            current_volatility = (
                current_returns.std(
                    ddof=1
                )
                * np.sqrt(
                    self.trading_days
                )
            )
            

            plt.scatter(
                current_volatility,
                current_cagr,
                marker="P",
                s=180,
                label="Portefeuille actuel",
            )

        plt.xlabel(
            "Volatilité annualisée"
        )

        plt.ylabel(
            "CAGR historique"
        )

        plt.title(
            "Monte Carlo des allocations du portefeuille"
        )

        plt.grid(
            alpha=0.25
        )

        plt.legend()

        plt.tight_layout()

        plt.show()