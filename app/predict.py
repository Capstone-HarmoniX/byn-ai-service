import logging
import time
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal, Self
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field, StringConstraints, model_validator

from .chat_models import CalendarDate, ChatInput, Quantity
from .contracts import ApiResponse, ContractError, JsonRoute, check_service_key
from .forecast_model import HISTORY_WEEKS, ForecastModel, covers_weeks

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/v1", tags=["Prediksi Kebutuhan Stok"], route_class=JsonRoute
)
MIN_HISTORY_ENTRIES = 14
WINDOW_DAYS = 28
MODEL_NAME = "baseline_moving_average"
MODEL_VERSION = "0.1.0"
StockStatus = Literal["aman", "menipis", "kritis"]


class SalesEntry(ChatInput):
    date: CalendarDate
    qtyDus: Quantity


class ProductHistory(ChatInput):
    productId: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=36)
    ]
    productName: (
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)] | None
    ) = None
    currentStockDus: Quantity
    minStockDus: Quantity = 0
    salesHistory: Annotated[list[SalesEntry], Field(max_length=366)]

    @model_validator(mode="after")
    def unique_dates(self) -> Self:
        dates = [entry.date for entry in self.salesHistory]
        if len(set(dates)) != len(dates):
            raise ValueError("Setiap tanggal salesHistory hanya boleh muncul sekali.")
        return self


class PredictRequest(ChatInput):
    horizonDays: Annotated[int, Field(strict=True, ge=1, le=30)]
    products: Annotated[list[ProductHistory], Field(min_length=1, max_length=50)]


class StockPrediction(BaseModel):
    productId: str
    predictedDemandDus: int
    recommendedRestockDus: int
    stockStatus: StockStatus


class PredictResponse(BaseModel):
    modelName: str
    modelVersion: str
    generatedAt: datetime
    horizonDays: int
    predictions: list[StockPrediction]


class WeeklyProductHistory(ChatInput):
    productId: UUID
    weeklyDemandDus: Annotated[
        list[Quantity], Field(min_length=HISTORY_WEEKS, max_length=HISTORY_WEEKS)
    ]


class WeeklyPredictRequest(ChatInput):
    historyWeekEnd: CalendarDate
    forecastWeekStart: CalendarDate
    horizonWeeks: Annotated[int, Field(strict=True, ge=1, le=2)]
    products: Annotated[list[WeeklyProductHistory], Field(min_length=1, max_length=50)]

    @model_validator(mode="after")
    def validate_weeks(self) -> Self:
        gap = (self.forecastWeekStart - self.historyWeekEnd).days
        if (
            self.historyWeekEnd.weekday() != 6
            or self.historyWeekEnd.toordinal() < HISTORY_WEEKS * 7
            or gap not in (1, 8)
            or self.forecastWeekStart.toordinal() + 7 * self.horizonWeeks - 1
            > date.max.toordinal()
        ):
            raise ValueError(
                "Riwayat empat minggu berakhir pada Minggu. "
                "Prediksi dimulai pada Senin berikutnya atau satu minggu setelahnya."
            )
        if len({product.productId for product in self.products}) != len(self.products):
            raise ValueError("Setiap productId hanya boleh muncul sekali.")
        return self


class WeeklyStockPrediction(BaseModel):
    productId: UUID
    predictedDemandDus: int


class WeeklyPredictResponse(BaseModel):
    modelName: str
    modelVersion: str
    forecastWeekStart: date
    horizonWeeks: int
    predictions: list[WeeklyStockPrediction]


def forecast_demand(history: list[SalesEntry], horizon_days: int) -> int:
    """Average daily sales over the last 28 calendar days, rounded up."""
    last = max(entry.date for entry in history)
    first = max(
        min(entry.date for entry in history), last - timedelta(days=WINDOW_DAYS - 1)
    )
    days = (last - first).days + 1
    sold = sum(entry.qtyDus for entry in history if entry.date >= first)
    return -(-sold * horizon_days // days)


def predict_product(product: ProductHistory, demand: int) -> StockPrediction:
    needed = demand + product.minStockDus
    if product.currentStockDus < product.minStockDus:
        status: StockStatus = "kritis"
    elif product.currentStockDus < needed:
        status = "menipis"
    else:
        status = "aman"
    return StockPrediction(
        productId=product.productId,
        predictedDemandDus=demand,
        recommendedRestockDus=max(0, needed - product.currentStockDus),
        stockStatus=status,
    )


@router.post(
    "/predict/stock",
    dependencies=[Depends(check_service_key)],
    responses={
        400: {
            "model": ApiResponse[None],
            "description": "Field kosong, format tidak valid, atau riwayat tidak cukup",
        },
        401: {"model": ApiResponse[None], "description": "API key tidak valid"},
        415: {
            "model": ApiResponse[None],
            "description": "Content-Type harus application/json",
        },
        "4XX": {"model": ApiResponse[None]},
        500: {
            "model": ApiResponse[None],
            "description": "Kesalahan internal layanan AI",
        },
    },
)
def predict_stock(
    payload: PredictRequest, request: Request
) -> ApiResponse[PredictResponse]:
    started = time.perf_counter()
    if any(len(p.salesHistory) < MIN_HISTORY_ENTRIES for p in payload.products):
        raise ContractError(
            400,
            "13",
            "Riwayat penjualan tidak cukup untuk prediksi "
            f"(minimal {MIN_HISTORY_ENTRIES} entri).",
        )

    model: ForecastModel | None = getattr(request.app.state, "forecast", None)
    if model and not all(covers_weeks(p.salesHistory) for p in payload.products):
        # The weekly model needs four full weeks of lags for every product.
        logger.info("History shorter than %d weeks; using baseline", HISTORY_WEEKS)
        model = None
    predictions = None
    if model:
        try:
            predictions = [
                predict_product(
                    p, model.predict_demand(p.salesHistory, payload.horizonDays)
                )
                for p in payload.products
            ]
        except Exception as error:  # noqa: BLE001 - any model failure falls back
            logger.error(
                "Forecast model failed (%s); using baseline", type(error).__name__
            )
            model = None
    if predictions is None:
        predictions = [
            predict_product(p, forecast_demand(p.salesHistory, payload.horizonDays))
            for p in payload.products
        ]
    name, version = (
        (model.name, model.version) if model else (MODEL_NAME, MODEL_VERSION)
    )

    logger.info(
        "predict model=%s version=%s products=%d horizonDays=%d durationMs=%.1f",
        name,
        version,
        len(payload.products),
        payload.horizonDays,
        (time.perf_counter() - started) * 1000,
    )
    return ApiResponse(
        responseMessage="Prediksi berhasil dibuat.",
        responseCode="00",
        data=PredictResponse(
            modelName=name,
            modelVersion=version,
            generatedAt=datetime.now(UTC),
            horizonDays=payload.horizonDays,
            predictions=predictions,
        ),
    )


@router.post(
    "/predict/stock/weekly",
    dependencies=[Depends(check_service_key)],
    responses={
        400: {"model": ApiResponse[None], "description": "Input mingguan tidak valid"},
        401: {"model": ApiResponse[None], "description": "API key tidak valid"},
        415: {"model": ApiResponse[None], "description": "Gunakan application/json"},
        "4XX": {"model": ApiResponse[None]},
        500: {
            "model": ApiResponse[None],
            "description": "Kesalahan internal layanan AI",
        },
        503: {
            "model": ApiResponse[None],
            "description": "Model mingguan tidak tersedia",
        },
    },
)
def predict_stock_weekly(
    payload: WeeklyPredictRequest, request: Request
) -> ApiResponse[WeeklyPredictResponse]:
    model: ForecastModel | None = getattr(request.app.state, "forecast", None)
    unavailable = "Prediksi mingguan tidak tersedia."
    if model is None or model.horizon_weeks != 1:
        raise ContractError(503, "14", unavailable)

    first_week = payload.historyWeekEnd + timedelta(days=1)
    lead_weeks = (payload.forecastWeekStart - first_week).days // 7
    try:
        predictions = [
            WeeklyStockPrediction(
                productId=product.productId,
                predictedDemandDus=model.predict_weekly_demand(
                    product.weeklyDemandDus,
                    first_week,
                    lead_weeks,
                    payload.horizonWeeks,
                ),
            )
            for product in payload.products
        ]
    except Exception as error:
        logger.error("Weekly forecast failed (%s)", type(error).__name__)
        raise ContractError(503, "14", unavailable) from error

    return ApiResponse(
        responseMessage="Prediksi mingguan berhasil dibuat.",
        responseCode="00",
        data=WeeklyPredictResponse(
            modelName=model.name,
            modelVersion=model.version,
            forecastWeekStart=payload.forecastWeekStart,
            horizonWeeks=payload.horizonWeeks,
            predictions=predictions,
        ),
    )
