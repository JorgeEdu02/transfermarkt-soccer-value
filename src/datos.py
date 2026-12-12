"""Contratos de lectura de las ocho tablas Gold congeladas."""
import pandas as pd
from src.config import GOLD

CLAVES = {
    "dim_player": ["PLAYER_ID"],
    "dim_club": ["CLUB_ID"],
    "dim_competition": ["COMPETITION_ID"],
    "dim_date": ["DATE_KEY"],
    "fact_player_valuation": ["PLAYER_ID", "VALUATION_DATE"],
    "fact_player_match": ["GAME_ID", "PLAYER_ID"],
    "fact_match_event": ["GAME_EVENT_ID"],
    "fact_transfer": ["PLAYER_ID", "TRANSFER_DATE", "FROM_CLUB_ID", "TO_CLUB_ID"],
}
FECHAS = {
    "dim_date": "DATE", "fact_player_valuation": "VALUATION_DATE",
    "fact_player_match": "GAME_DATE", "fact_match_event": "EVENT_DATE",
    "fact_transfer": "TRANSFER_DATE",
}


def leer_gold(tabla):
    datos = pd.read_csv(GOLD / f"{tabla}.csv", low_memory=False)
    faltantes = set(CLAVES[tabla]) - set(datos.columns)
    if faltantes:
        raise ValueError(f"{tabla}: faltan columnas {sorted(faltantes)}")
    return datos
