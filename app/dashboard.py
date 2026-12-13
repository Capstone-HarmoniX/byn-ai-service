import asyncio
import logging
import os
import re
from calendar import monthrange
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta, timezone
from typing import Annotated
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .chat_models import CalendarDate
from .dashboard_models import (
    AgingMeta,
    DashboardDataSource,
    DashboardErrorDetails,
    DashboardErrorResponse,
    DashboardResponse,
    DemandMeta,
    FinanceSummary,
    GroupBy,
    MonthlyDemand,
    MonthlySales,
    PaymentMeta,
    PaymentTotals,
    Period,
    ProductRanking,
    RankingMeta,
    ReceivablesBucket,
    SalesMeta,
    Sort,
    StockComparison,
    StockComparisonResponse,
    StockSummary,
    StoreType,
    WeekMeta,
)

logger = logging.getLogger(__name__)
JAKARTA = timezone(timedelta(hours=7), "Asia/Jakarta")
DEFAULT_AGE_BUCKETS = "0-7,8-30,31-60,61+"
bearer = HTTPBearer(scheme_name="SupabaseJWT", bearerFormat="JWT", auto_error=False)


class DashboardError(Exception):
    def __init__(self, status: int, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.status = status
        self.body = DashboardErrorResponse(
            error=DashboardErrorDetails(
                code=code, message=message, details={"field": field} if field else None
            )
        )


class DashboardRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Awaitable[Response]]:
        handle = super().get_route_handler()

        async def dashboard_response(request: Request) -> Response:
            try:
                response = await handle(request)
            except RequestValidationError as error:
                field = ".".join(str(part) for part in error.errors()[0]["loc"][1:])
                response = error_response(
                    DashboardError(
                        400, "VALIDATION_ERROR", f"Format {field} tidak valid.", field
                    )
                )
            except DashboardError as error:
                response = error_response(error)
            except Exception as error:  # noqa: BLE001 - keep provider errors in dashboard format
                logger.error("Dashboard request failed (%s)", type(error).__name__)
                response = error_response(
                    DashboardError(
                        500, "INTERNAL_ERROR", "Gagal membaca data dashboard."
                    )
                )
            response.headers["Cache-Control"] = "no-store"
            return response

        return dashboard_response


def error_response(error: DashboardError) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if error.status == 401 else None
    return JSONResponse(
        error.body.model_dump(exclude_none=True),
        status_code=error.status,
        headers=headers,
    )


async def verify_dashboard_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> UUID:
    unauthorized = "Bearer token tidak ada, tidak valid, atau kedaluwarsa."
    if credentials is None:
        raise DashboardError(401, "UNAUTHORIZED", unauthorized)

    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    key = os.getenv("SUPABASE_PUBLISHABLE_KEY", "").strip()
    unavailable = "Autentikasi dashboard belum tersedia."
    if not url or not key:
        raise DashboardError(503, "AUTH_UNAVAILABLE", unavailable)

    try:
        async with asyncio.timeout(5), httpx.AsyncClient(timeout=5) as client:
            response = await client.get(
                f"{url}/auth/v1/user",
                headers={
                    "apikey": key,
                    "Authorization": f"Bearer {credentials.credentials}",
                },
            )
        if response.status_code in (400, 401, 403):
            raise DashboardError(401, "UNAUTHORIZED", unauthorized)
        response.raise_for_status()
        user = response.json()
        user_id = UUID(str(user["id"]))
    except (TimeoutError, httpx.HTTPError, ValueError, TypeError, KeyError) as error:
        raise DashboardError(503, "AUTH_UNAVAILABLE", unavailable) from error

    if user.get("is_anonymous"):
        raise DashboardError(
            403, "FORBIDDEN", "Akun anonim tidak dapat mengakses dashboard."
        )
    return user_id


def dashboard_source(request: Request, user_id: UUID) -> DashboardDataSource:
    if (
        request.app.state.mode != "development"
        and user_id not in request.app.state.dashboard_users
    ):
        raise DashboardError(403, "FORBIDDEN", "Akses dashboard tidak diizinkan.")
    factory = getattr(request.app.state, "dashboard_source_factory", None)
    if factory is None:
        raise DashboardError(
            501, "NOT_IMPLEMENTED", "Sumber data dashboard belum terhubung."
        )
    return factory(user_id)


DashboardUser = Annotated[UUID, Depends(verify_dashboard_user)]
ProductId = Annotated[UUID, Query()]
HorizonWeeks = Annotated[int, Query(ge=1, le=2)]
router = APIRouter(
    prefix="/api/v1/dashboard",
    tags=["Dashboard v2"],
    route_class=DashboardRoute,
    responses={
        400: {"model": DashboardErrorResponse, "description": "Query tidak valid"},
        401: {
            "model": DashboardErrorResponse,
            "description": "Bearer token tidak valid",
        },
        403: {"model": DashboardErrorResponse, "description": "Akses ditolak"},
        "4XX": {"model": DashboardErrorResponse},
        500: {
            "model": DashboardErrorResponse,
            "description": "Query atau agregasi gagal",
        },
        501: {
            "model": DashboardErrorResponse,
            "description": "Sumber data belum terhubung",
        },
        503: {
            "model": DashboardErrorResponse,
            "description": "Autentikasi tidak tersedia",
        },
    },
)
PRODUCT_ERRORS = {
    404: {
        "model": DashboardErrorResponse,
        "description": "Produk tidak ditemukan atau tidak aktif",
    },
}
FORECAST_ERRORS = {
    502: {
        "model": DashboardErrorResponse,
        "description": "Layanan prediksi gagal merespons",
    },
}


def today() -> date:
    return datetime.now(JAKARTA).date()


def week_meta(day: date) -> WeekMeta:
    start = day - timedelta(days=day.weekday())
    return WeekMeta(weekStart=start, weekEnd=start + timedelta(days=6))


def period_bounds(day: date, period: Period) -> tuple[date, date]:
    if period == "week":
        week = week_meta(day)
        return week.weekStart, week.weekEnd
    if period == "year":
        return date(day.year, 1, 1), date(day.year, 12, 31)
    if period == "quarter":
        first_month = ((day.month - 1) // 3) * 3 + 1
        last_month = first_month + 2
    else:
        first_month = last_month = day.month
    return date(day.year, first_month, 1), date(
        day.year, last_month, monthrange(day.year, last_month)[1]
    )


def validate_date_range(start: date, end: date) -> None:
    if start > end:
        raise DashboardError(
            400, "VALIDATION_ERROR", "endDate tidak boleh sebelum startDate.", "endDate"
        )


def parse_age_buckets(value: str) -> tuple[str, ...]:
    labels = tuple(label.strip() for label in value.split(","))
    invalid = DashboardError(
        400,
        "VALIDATION_ERROR",
        "ageBuckets harus berurutan dari 0 tanpa celah dan diakhiri rentang terbuka.",
        "ageBuckets",
    )
    next_start = 0
    for index, label in enumerate(labels):
        match = re.fullmatch(r"(0|[1-9][0-9]*)(?:-(0|[1-9][0-9]*)|\+)", label)
        if match is None or int(match[1]) != next_start:
            raise invalid
        if match[2] is None:
            if index == len(labels) - 1:
                return labels
            raise invalid
        end = int(match[2])
        if end < next_start:
            raise invalid
        next_start = end + 1
    raise invalid


@router.get("/stock/summary", responses=FORECAST_ERRORS)
def stock_summary(
    request: Request, user: DashboardUser
) -> DashboardResponse[StockSummary, WeekMeta]:
    week = week_meta(today())
    stock = dashboard_source(request, user).stock_summary(week.weekStart, week.weekEnd)
    return DashboardResponse(data=stock, meta=week)


@router.get("/stock/product-ranking")
def product_ranking(
    request: Request,
    user: DashboardUser,
    period: Period,
    sort: Sort,
    limit: Annotated[int, Query(ge=1, le=100)] = 5,
) -> DashboardResponse[list[ProductRanking], RankingMeta]:
    start, end = period_bounds(today(), period)
    rows = dashboard_source(request, user).product_ranking(start, end, sort, limit)
    rankings = [
        ProductRanking(**row.model_dump(), rank=rank)
        for rank, row in enumerate(rows, start=1)
    ]
    return DashboardResponse(
        data=rankings,
        meta=RankingMeta(period=period, startDate=start, endDate=end, sort=sort),
    )


@router.get(
    "/stock/available-vs-prediction", responses=PRODUCT_ERRORS | FORECAST_ERRORS
)
def available_vs_prediction(
    request: Request,
    user: DashboardUser,
    productId: ProductId,
    horizonWeeks: HorizonWeeks,
) -> StockComparisonResponse:
    stock = dashboard_source(request, user).available_stock(productId, horizonWeeks)
    if stock is None:
        raise DashboardError(
            404, "PRODUCT_NOT_FOUND", "Produk tidak ditemukan atau tidak aktif."
        )
    return StockComparisonResponse(
        data=StockComparison(
            **stock.model_dump(),
            productId=productId,
            horizonWeeks=horizonWeeks,
            predictionStatus="available"
            if stock.predictedDemandDus is not None
            else "unavailable",
        )
    )


@router.get("/stock/monthly-demand-heatmap", responses=PRODUCT_ERRORS)
def monthly_demand_heatmap(
    request: Request,
    user: DashboardUser,
    productId: ProductId,
    year: Annotated[int, Query(ge=1, le=9999)],
) -> DashboardResponse[list[MonthlyDemand], DemandMeta]:
    demand = dashboard_source(request, user).monthly_demand(productId, year)
    if demand is None:
        raise DashboardError(
            404, "PRODUCT_NOT_FOUND", "Produk tidak ditemukan atau tidak aktif."
        )
    months = [
        MonthlyDemand(month=month, demandDus=demand.get(month, 0))
        for month in range(1, 13)
    ]
    return DashboardResponse(
        data=months, meta=DemandMeta(productId=productId, year=year)
    )


@router.get("/finance/summary")
def finance_summary(
    request: Request, user: DashboardUser
) -> DashboardResponse[FinanceSummary, WeekMeta]:
    week = week_meta(today())
    finance = dashboard_source(request, user).finance_summary(
        week.weekStart, week.weekEnd
    )
    return DashboardResponse(data=finance, meta=week)


@router.get("/finance/sales-trend")
def sales_trend(
    request: Request,
    user: DashboardUser,
    startDate: CalendarDate,
    endDate: CalendarDate,
    storeType: StoreType,
) -> DashboardResponse[list[MonthlySales], SalesMeta]:
    validate_date_range(startDate, endDate)
    sales = dashboard_source(request, user).sales_trend(startDate, endDate, storeType)
    start_month = (startDate.year - 1) * 12 + startDate.month - 1
    end_month = (endDate.year - 1) * 12 + endDate.month - 1
    data = []
    for index in range(start_month, end_month + 1):
        year, month = divmod(index, 12)
        label = f"{year + 1:04d}-{month + 1:02d}"
        data.append(MonthlySales(month=label, salesRp=sales.get(label, 0)))
    return DashboardResponse(
        data=data,
        meta=SalesMeta(startDate=startDate, endDate=endDate, storeType=storeType),
    )


@router.get("/finance/payment-methods")
def payment_methods(
    request: Request,
    user: DashboardUser,
    startDate: CalendarDate,
    endDate: CalendarDate,
    storeType: StoreType,
    groupBy: GroupBy = "month",
) -> DashboardResponse[list[PaymentTotals], PaymentMeta]:
    validate_date_range(startDate, endDate)
    totals = dashboard_source(request, user).payment_methods(
        startDate, endDate, storeType, groupBy
    )
    return DashboardResponse(
        data=totals, meta=PaymentMeta(storeType=storeType, groupBy=groupBy)
    )


@router.get("/finance/receivables/aging")
def receivables_aging(
    request: Request,
    user: DashboardUser,
    asOfDate: CalendarDate | None = None,
    ageBuckets: Annotated[str, Query(max_length=120)] = DEFAULT_AGE_BUCKETS,
) -> DashboardResponse[list[ReceivablesBucket], AgingMeta]:
    buckets = parse_age_buckets(ageBuckets)
    as_of = asOfDate or today()
    totals = dashboard_source(request, user).receivables_aging(as_of, buckets)
    by_bucket = {row.bucket: row for row in totals}
    data = [
        by_bucket.get(bucket)
        or ReceivablesBucket(bucket=bucket, receivableRp=0, paymentCount=0)
        for bucket in buckets
    ]
    return DashboardResponse(data=data, meta=AgingMeta(asOfDate=as_of))
