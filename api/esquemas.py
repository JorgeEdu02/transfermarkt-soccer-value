from datetime import date
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Texto = Annotated[str, StringConstraints(min_length=1, max_length=128, strip_whitespace=True)]
Conteo = Annotated[int, Field(ge=0, le=2147483647)]
Positivo = Annotated[float, Field(ge=0, le=1e15)]
Binario = Annotated[int, Field(ge=0, le=1)]


class Core(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    N_VALORACIONES_HIST: Conteo
    ANIOS_EN_SERIE: Positivo
    EDAD: Annotated[float, Field(gt=0, le=120)]
    EDAD_CUADRADA: Positivo
    DRAWDOWN: Annotated[float, Field(ge=0, le=1)]
    MESES_DESDE_PICO: Positivo
    LOG_VALOR_PICO_HISTORICO_EUR: Positivo
    RACHA_VALOR: int | None
    LOG_RET_6M: float | None
    LOG_RET_ULTIMA: float | None
    LOG_VALOR_ANTERIOR_EUR: Positivo | None
    LOG_VALOR_PREVIO_6M_EUR: Positivo | None
    TIENE_TRANSFER_HIST: Binario
    LOG_MARKET_VALUE_IN_EUR: Positivo
    N_TRANSFER_730D: Conteo
    N_VALORACIONES_730D: Conteo
    COUNTRY_OF_BIRTH: Texto | None
    CLUB_N_JUGADORES_VALORADOS: Conteo
    VALOR_REL_LIGA_MEDIANO: Positivo | None
    COMPETITION_ID: Texto | None
    VALOR_REL_CLUB_MEDIANO: Positivo | None
    PARTIDOS_REGISTRADOS_365D: Conteo
    N_CLUBES_DESTINO_HIST: Conteo
    N_TRANSFER_HIST: Conteo
    TIENE_PARTIDOS_365D: Binario
    N_PARTIDOS_CON_EVENTOS_365D: Conteo
    SUST_SALIDA_365D: Conteo
    N_SUST_MOTIVO_CONOCIDO_365D: Conteo
    SUST_LESION_730D: Conteo
    CLUB_PARTIDOS_365D: Conteo
    N_TRANSFER_365D: Conteo
    LIGA_N_JUGADORES_VALORADOS: Conteo | None
    SUST_TACTICA_365D: Conteo
    TIENE_EVENTOS_365D: Binario
    TIENE_PARTIDOS_180D: Binario
    SUST_ENTRADA_365D: Conteo
    PARTIDOS_REGISTRADOS_180D: Conteo
    N_TRANSFER_SIN_COSTO_HIST: Conteo
    N_TRANSFER_FEE_CONOCIDO_730D: Conteo
    N_TRANSFER_FEE_CONOCIDO_HIST: Conteo
    N_VALORACIONES_365D: Conteo
    VALOR_REL_CLUB_MEDIO: Positivo | None
    SUST_LESION_365D: Conteo
    CLUB_VALOR_MEDIO_EUR: Positivo | None
    SUST_LESION_180D: Conteo
    CLUB_VALOR_MEDIANO_EUR: Positivo | None
    LIGA_VALOR_MEDIANO_EUR: Positivo | None
    GOLES_180D: Conteo | None
    GOLES_365D: Conteo | None


class Jugador(Core):
    obt_snapshot: Texto | None = None
    PLAYER_ID: Annotated[int, Field(gt=0, le=9223372036854775807)]
    VALUATION_DATE: date
    MARKET_VALUE_IN_EUR: Annotated[float, Field(gt=0, le=1e15)]
    MINUTOS_180D: Positivo | None
    MINUTOS_180D_ANTERIORES: Positivo | None

    @field_validator("VALUATION_DATE", mode="before")
    @classmethod
    def fecha(cls, valor):
        if isinstance(valor, str) and len(valor) == 10:
            return date.fromisoformat(valor)
        return valor


class Resultado(BaseModel):
    id_prediccion: str
    id_lote: str
    timestamp_utc: str
    PLAYER_ID: int
    VALUATION_DATE: date
    MARKET_VALUE_IN_EUR: float
    obt_snapshot: str | None
    entrada_sha256: str
    nombre_modelo: str
    version_modelo: int | None
    run_id: str | None
    policy_hash: str | None
    probability_threshold: float | None
    economic_threshold_eur: float | None
    probabilidad: float | None
    clase_predicha: int | None
    score_economico: float | None
    revision_prioritaria: bool
    decision: str
    respaldo: bool
    modo: str
    estado: str
    error: str | None
    latencia_ms: float
