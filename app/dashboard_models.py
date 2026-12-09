from datetime import date
from typing import Generic, Literal, Protocol, TypeVar
from uuid import UUID

from pydantic import BaseModel

Period = Literal["week", "month", "quarter", "year"]
Sort = Literal["asc", "desc"]
StoreType = Literal["agen", "toko"]
GroupBy = Literal["week", "month"]
Data = TypeVar("Data")
Meta = TypeVar("Meta")


class DashboardResponse(BaseModel, Generic[Data, Meta]):
    data: Data
    meta: Meta


class DashboardErrorDetails(BaseModel):
    code: str
    message: str
    details: dict[str, str] | None = None


class DashboardErrorResponse(BaseModel):
    error: DashboardErrorDetails


class WeekMeta(BaseModel):
    weekStart: date
    weekEnd: date
    timezone: Literal["Asia/Jakarta"] = "Asia/Jakarta"


class StockSummary(BaseModel):
    totalDemandWeeklyDus: int
    predictedDemandNextWeekDus: int | None = None
    totalWarehouseStockDus: int
    productsNeedRestock: int


class ProductSales(BaseModel):
    productId: UUID
    productName: str
    soldDus: int


class ProductRanking(ProductSales):
    rank: int


class RankingMeta(BaseModel):
    period: Period
    startDate: date
    endDate: date
    sort: Sort


class AvailableStock(BaseModel):
    productName: str
    availableStockDus: int
    predictedDemandDus: int | None = None


class StockComparison(AvailableStock):
    productId: UUID
    horizonWeeks: int
    predictionStatus: Literal["available", "unavailable"]


class StockComparisonResponse(BaseModel):
    data: StockComparison


class MonthlyDemand(BaseModel):
    month: int
    demandDus: int


class DemandMeta(BaseModel):
    productId: UUID
    year: int
    unit: Literal["dus"] = "dus"


class FinanceSummary(BaseModel):
    salesThisWeekRp: int
    totalReceivablesRp: int


class MonthlySales(BaseModel):
    month: str
    salesRp: int


class SalesMeta(BaseModel):
    startDate: date
    endDate: date
    storeType: StoreType


class PaymentTotals(BaseModel):
    period: str
    cashAmountRp: int
    bonAmountRp: int
    cashCount: int
    bonCount: int


class PaymentMeta(BaseModel):
    storeType: StoreType
    groupBy: GroupBy


class ReceivablesBucket(BaseModel):
    bucket: str
    receivableRp: int
    paymentCount: int


class AgingMeta(BaseModel):
    asOfDate: date
    basis: Literal["payment_created_at"] = "payment_created_at"
    unit: Literal["day"] = "day"


class DashboardDataSource(Protocol):
    """Read-only queries already scoped to the authorized dashboard user."""

    def stock_summary(self, start: date, end: date) -> StockSummary: ...

    def product_ranking(
        self, start: date, end: date, sort: Sort, limit: int
    ) -> list[ProductSales]: ...

    def available_stock(
        self, product_id: UUID, horizon_weeks: int
    ) -> AvailableStock | None: ...

    def monthly_demand(self, product_id: UUID, year: int) -> dict[int, int] | None: ...

    def finance_summary(self, start: date, end: date) -> FinanceSummary: ...

    def sales_trend(
        self, start: date, end: date, store_type: StoreType
    ) -> dict[str, int]: ...

    def payment_methods(
        self, start: date, end: date, store_type: StoreType, group_by: GroupBy
    ) -> list[PaymentTotals]: ...

    def receivables_aging(
        self, as_of: date, buckets: tuple[str, ...]
    ) -> list[ReceivablesBucket]: ...
