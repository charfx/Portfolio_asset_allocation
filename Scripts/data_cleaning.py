import pandas as pd
import numpy as np
from pathlib import Path

def clean_single_asset(
    file_path: str | Path,
    asset_name: str,
    date_column: str = "Date",
    price_column: str = "Price",
) -> pd.DataFrame:
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Le fichier de l'actif {asset_name} est introuvable : "
            f"{file_path}"
        )

    # Chargement du CSV
    data = pd.read_csv(file_path)

    # Vérification des colonnes nécessaires
    required_columns = {date_column, price_column}

    missing_columns = required_columns.difference(data.columns)

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans {file_path.name} : "
            f"{sorted(missing_columns)}"
        )

    # Conservation des colonnes utiles uniquement
    data = data[[date_column, price_column]].copy()

    # Conversion de la date
    data[date_column] = pd.to_datetime(
        data[date_column],
        errors="coerce",
        dayfirst=False,
    )

    # Nettoyage du prix
    data[price_column] = (
        data[price_column]
        .astype(str)
        .str.strip()
        .str.replace("\u202f", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", "", regex=False)
    )

    data[price_column] = pd.to_numeric(
        data[price_column],
        errors="coerce",
    )

    # Suppression des dates ou prix invalides
    data = data.dropna(
        subset=[date_column, price_column]
    )

    # Suppression des prix impossibles
    data = data[data[price_column] > 0]

    # Suppression des dates dupliquées
    # On conserve la dernière observation trouvée pour chaque date
    data = data.drop_duplicates(
        subset=[date_column],
        keep="last",
    )

    # Tri chronologique
    data = data.sort_values(date_column)

    # Date comme index
    data = data.set_index(date_column)

    # Nom de la colonne = nom de l'actif
    data = data.rename(
        columns={price_column: asset_name}
    )

    return data

def build_merged_market_data(
    source_directory: str | Path,
    market_files: dict[str, str],
    alignment_method: str = "inner",
) -> pd.DataFrame:
    """
    Nettoie et fusionne les actions et le benchmark
    dans une seule DataFrame.
    """

    source_directory = Path(
        source_directory
    )

    cleaned_series = []

    for asset_name, file_name in market_files.items():

        file_path = (
            source_directory
            / file_name
        )

        cleaned_asset = clean_single_asset(
            file_path=file_path,
            asset_name=asset_name,
            date_column="Date",
            price_column="Price",
        )

        cleaned_series.append(
            cleaned_asset
        )

    if alignment_method == "inner":

        merged_prices = pd.concat(
            cleaned_series,
            axis=1,
            join="inner",
        )

    elif alignment_method == "ffill":

        merged_prices = pd.concat(
            cleaned_series,
            axis=1,
            join="outer",
        )

        merged_prices = (
            merged_prices
            .sort_index()
            .ffill()
            .dropna()
        )

    else:
        raise ValueError(
            "alignment_method doit être "
            "'inner' ou 'ffill'."
        )

    merged_prices = (
        merged_prices
        .sort_index()
        .dropna()
    )

    if merged_prices.empty:
        raise ValueError(
            "Aucune date commune n'a été trouvée "
            "entre les actifs et le benchmark."
        )

    return merged_prices
def load_market_data(
    source_directory: str | Path,
    market_files: dict[str, str],
    alignment_method: str = "inner",
) -> pd.DataFrame:
    """
    Retourne les prix nettoyés et synchronisés
    de tous les actifs et du benchmark.
    """

    market_data = build_merged_market_data(
        source_directory=source_directory,
        market_files=market_files,
        alignment_method=alignment_method,
    )

    print(
        "\nDonnées de marché chargées avec succès."
    )

    print(
        f"Nombre d'observations : "
        f"{len(market_data)}"
    )

    print(
        f"Nombre de séries      : "
        f"{market_data.shape[1]}"
    )

    print(
        f"Première date         : "
        f"{market_data.index.min().date()}"
    )

    print(
        f"Dernière date         : "
        f"{market_data.index.max().date()}"
    )

    print(
        f"Valeurs manquantes    : "
        f"{market_data.isna().sum().sum()}"
    )

    return market_data