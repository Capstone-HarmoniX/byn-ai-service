from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, Self

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, StringConstraints, model_validator

from .chat_models import CalendarDate, ChatInput, Quantity
from .contracts import ApiResponse, ContractError, JsonRoute, check_service_key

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
    salesHistory: list[SalesEntry]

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


def forecast_demand(history: list[SalesEntry], horizon_days: int) -> int:
    """Average daily sales over the last 28 calendar days, rounded up."""
    last = max(entry.date for entry in history)
    first = max(
        min(entry.date for entry in history), last - timedelta(days=WINDOW_DAYS - 1)
    )
    days = (last - first).days + 1
    sold = sum(entry.qtyDus for entry in history if entry.date >= first)
    return -(-sold * horizon_days // days)


def predict_product(product: ProductHistory, horizon_days: int) -> StockPrediction:
    demand = forecast_demand(product.salesHistory, horizon_days)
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
def predict_stock(payload: PredictRequest) -> ApiResponse[PredictResponse]:
    if any(len(p.salesHistory) < MIN_HISTORY_ENTRIES for p in payload.products):
        raise ContractError(
            400,
            "13",
            "Riwayat penjualan tidak cukup untuk prediksi "
            f"(minimal {MIN_HISTORY_ENTRIES} entri).",
        )
    return ApiResponse(
        responseMessage="Prediksi berhasil dibuat.",
        responseCode="00",
        data=PredictResponse(
            modelName=MODEL_NAME,
            modelVersion=MODEL_VERSION,
            generatedAt=datetime.now(UTC),
            horizonDays=payload.horizonDays,
            predictions=[
                predict_product(p, payload.horizonDays) for p in payload.products
            ],
        ),
    )
