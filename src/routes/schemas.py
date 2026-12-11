"""
NOCTURNA Trading System - The API's response shapes, and request bodies the
routes read without a validator.

These models describe the ``data`` of each response (``src/routes/openapi.py``
publishes them in the OpenAPI document). They forbid unknown fields, so the
contract tests fail when a route returns something the description does not
say. Money and quantities are decimal strings, never floats.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DecimalStr = str
Timestamp = str
EngineState = Literal["stopped", "starting", "running", "failed", "unreachable"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# -- system ---------------------------------------------------------------------------


class Health(Strict):
    status: Literal["healthy"]
    timestamp: Timestamp


class Ready(Strict):
    status: Literal["ready", "not ready"]
    database: Literal["ok", "unreachable"]


class Version(Strict):
    version: str = Field(description="The application's version")
    api_version: str = Field(description="The current API version")
    versions: list[str] = Field(description="Every API version served, each under /api/<version>")
    openapi: str = Field(description="Path of the current version's OpenAPI document")
    environment: str
    timestamp: Timestamp


# -- auth and users -------------------------------------------------------------------


class TokenPair(Strict):
    access_token: str
    refresh_token: str = Field(description="Single use: a reused refresh token revokes every session")
    token_type: Literal["Bearer"]
    expires_in: int = Field(description="Seconds until the access token expires")


class User(Strict):
    id: int
    username: str
    email: str
    is_active: bool
    is_admin: bool
    roles: list[str]
    trading_mode: Literal["PAPER"]
    trading_disabled: bool
    created_at: Timestamp | None
    last_login: Timestamp | None


class UserDetail(User):
    settings: dict[str, Any] | None


class Login(TokenPair):
    user: User


class UserData(Strict):
    user: User


class UserDetailData(Strict):
    user: UserDetail


class UserPage(Strict):
    users: list[User]
    total: int
    page: int
    per_page: int
    pages: int


class RefreshRequest(Strict):
    refresh_token: str


class LogoutRequest(Strict):
    refresh_token: str | None = Field(default=None, description="Also revoke this refresh token")


class UserUpdate(Strict):
    is_active: bool | None = None
    is_admin: bool | None = None
    roles: list[Literal["reader", "trader"]] | None = Field(default=None, description="Admin rights: is_admin")
    trading_mode: Literal["PAPER"] | None = None
    trading_disabled: bool | None = None


class PasswordChange(Strict):
    current_password: str
    new_password: str = Field(min_length=12, max_length=128)


class ApiKey(Strict):
    id: int
    key_id: str
    name: str
    description: str | None
    permissions: list[Literal["read", "trade"]]
    is_active: bool
    created_at: Timestamp | None
    expires_at: Timestamp | None
    last_used: Timestamp | None
    use_count: int


class ApiKeyCreate(Strict):
    name: str = Field(default="API Key", max_length=100)
    description: str = Field(default="", max_length=500)
    permissions: list[Literal["read", "trade"]] = Field(
        default=["read"], min_length=1, description="An API key never carries admin rights")
    expires_in_days: int | None = Field(default=None, ge=1, le=365)


class NewApiKey(Strict):
    api_key: str = Field(description="The key itself: shown once, never stored")
    key: ApiKey
    message: str


class ApiKeyList(Strict):
    api_keys: list[ApiKey]


class AuditEntry(Strict):
    id: int
    timestamp: Timestamp | None
    event_type: str
    success: bool | None
    user_id: int | None
    username: str | None
    ip_address: str | None
    request_id: str | None
    endpoint: str | None
    response_status: int | None


class AuditPage(Strict):
    logs: list[AuditEntry]
    total: int
    page: int
    per_page: int
    pages: int


# -- trading --------------------------------------------------------------------------


class Risk(Strict):
    halt_kind: str | None = Field(description="drawdown, operator or another halt's kind")
    drawdown: DecimalStr = Field(description="From the high-water mark, as a fraction")
    cumulative_drawdown: DecimalStr = Field(description="From the original high-water mark, as a fraction")
    high_water_mark: DecimalStr | None
    cooling_down: bool = Field(description="True after the daily loss limit, until the next trading day")
    orders_today: int
    turnover_today: DecimalStr
    predicted_volatility: float | None
    volatility_scale: DecimalStr | None
    drawdown_scale: DecimalStr | None
    kill_count: int = Field(description="Drawdown kills in the last 90 days")
    lockout_until: Timestamp | None = Field(description="Manual resume is refused before this time")


class Discrepancy(Strict):
    item: str = Field(description="A symbol, or cash")
    engine: DecimalStr | None
    broker: DecimalStr | None


class Reconciliation(Strict):
    at: Timestamp
    in_sync: bool
    discrepancies: list[Discrepancy]
    drift_usd: DecimalStr = Field(description="Absolute drift found, in dollars")
    unexplained_drift_count: int = Field(description="Discrepancies the engine cannot explain from its fills")
    unknown_orders: list[str] = Field(description="Orders whose broker lookup failed")


class StreamHealth(Strict):
    connected: bool
    last_update_at: Timestamp | None
    reconnect_count: int
    failed_reconnects: int


class Status(Strict):
    """Fields after ``state`` are present once the engine has run in this process (or published)."""

    configured: bool = Field(description="Alpaca keys are set")
    state: EngineState = Field(description="unreachable: the engine process has not published for 30 s")
    started_at: Timestamp | None = None
    last_poll: Timestamp | None = None
    next_poll: Timestamp | None = None
    last_error: str | None = None
    as_of: Timestamp | None = None
    equity: DecimalStr | None = None
    cash: DecimalStr | None = None
    realized_pnl: DecimalStr | None = None
    fees: DecimalStr | None = None
    halted: bool | None = None
    halt_reason: str | None = None
    open_orders: int | None = None
    positions: int | None = None
    risk: Risk | None = None
    last_reconciliation: Reconciliation | None = None
    stream: StreamHealth | None = None


class TradingHealth(Strict):
    engine: EngineState


class Position(Strict):
    symbol: str
    qty: DecimalStr
    avg_price: DecimalStr
    price: DecimalStr
    market_value: DecimalStr
    unrealized_pnl: DecimalStr


class Positions(Strict):
    as_of: Timestamp
    positions: list[Position]


class Targets(Strict):
    targets: dict[str, DecimalStr | None] = Field(description="Target weight of each symbol, as a fraction of equity")


class Order(Strict):
    client_order_id: str
    broker_order_id: str | None
    symbol: str
    side: Literal["buy", "sell"]
    qty: DecimalStr
    order_type: str
    time_in_force: str
    limit_price: DecimalStr | None
    stop_price: DecimalStr | None
    status: str
    filled_qty: DecimalStr
    avg_fill_price: DecimalStr | None
    tag: str | None
    reason: str | None
    created_at: Timestamp
    updated_at: Timestamp


class Orders(Strict):
    working: list[Order] = Field(description="The engine's working orders")
    history: list[Order] = Field(description="Recorded orders, newest first")


class PlacedOrder(Strict):
    order: Order | None


class Fill(Strict):
    fill_id: str
    client_order_id: str
    symbol: str
    side: Literal["buy", "sell"]
    qty: DecimalStr
    price: DecimalStr
    fee: DecimalStr
    fee_qty: DecimalStr
    timestamp: Timestamp


class Fills(Strict):
    fills: list[Fill]


class EquityPoint(Strict):
    timestamp: Timestamp
    equity: DecimalStr
    cash: DecimalStr
    gross_exposure: DecimalStr
    realized_pnl: DecimalStr
    fees: DecimalStr
    halted: bool


class EquityCurve(Strict):
    equity_curve: list[EquityPoint] = Field(description="Oldest first")


class EmergencyStopResult(Strict):
    reason: str | None
    engine: Literal["halted", "not running", "not answering"]
    close_orders: list[str] = Field(description="Client order ids of the orders closing the positions")
    cancelled_orders: list[str] | None = Field(
        default=None, description="Broker order ids cancelled directly, when no engine handled the stop")


class ValidationErrors(Strict):
    validation_errors: list[dict[str, Any]] | None = None
    errors: list[dict[str, Any]] | None = None


# -- strategies and the trading profile -------------------------------------------------


class ParameterChoice(Strict):
    value: Any = Field(description="A value from the strategy's validation grid")
    label: str


class StrategyParameter(Strict):
    name: str
    label: str
    choices: list[ParameterChoice]


class LabVerdict(Strict):
    run_id: int
    passed: bool
    verdict: str | None
    data: Literal["alpaca", "history"]
    start: str
    end: str
    finished_at: Timestamp | None


class StrategyInfo(Strict):
    name: str = Field(description="The registered name (flask validate <name>)")
    title: str
    summary: str
    source: str = Field(description="The paper or idea it follows")
    verdict: Literal["benchmark", "rejected"] = Field(description="What validation concluded")
    verdict_detail: str
    doc: str = Field(description="Where the evidence is written up")
    execution: Literal["open", "close"] = Field(description="Which auction its equity orders go to")
    symbols: list[str]
    asset_classes: list[str]
    defaults: dict[str, Any] = Field(description="The parameters it starts with on the dashboard")
    parameters: list[StrategyParameter]
    lab: LabVerdict | None = Field(description="The strategy lab's newest finished validation of it")


class Strategies(Strict):
    strategies: list[StrategyInfo]


class MixEntry(Strict):
    strategy: str
    params: dict[str, Any]
    weight: DecimalStr = Field(description="Share of the account, as a fraction; the shares add up to at most 1")


class TradingProfile(Strict):
    id: int | None = Field(description="None: the default profile (nothing saved yet)")
    mix: list[MixEntry]
    risk: dict[str, Any] = Field(description="Overrides of the environment's RISK_* / SIZING_* settings")
    note: str
    created_by: str | None
    created_at: Timestamp | None
    activated_at: Timestamp | None = Field(description="When the engine first traded it")


class RiskSetting(Strict):
    name: str = Field(description="The setting, as its environment variable in lower case")
    label: str
    kind: Literal["fraction", "integer", "boolean", "dollars"]
    minimum: DecimalStr | None
    maximum: DecimalStr | None
    off: DecimalStr | None = Field(description="A value outside the bounds that turns the control off")
    optional: bool = Field(description="null is allowed (no limit)")
    value: Any = Field(description="What the saved profile trades with")
    source: Literal["profile", "environment"]
    environment: Any = Field(description="The value from .env (or its default)")


class ProfileState(Strict):
    saved: TradingProfile = Field(description="What the engine trades from its next start")
    running: TradingProfile | None = Field(description="What the running engine trades (None: not running)")
    pending: bool = Field(description="The engine runs and a newer profile is saved: restart to apply it")
    risk: list[RiskSetting]


class ProfileSaved(Strict):
    profile: TradingProfile
    restart_needed: bool = Field(description="The engine runs another profile: restart it to apply this one")


class ProfileBody(Strict):
    mix: list[MixEntry]
    risk: dict[str, Any] = Field(default_factory=dict, description="Only the settings to override")
    note: str = ""


# -- the strategy lab ---------------------------------------------------------------------


class LabRunBody(Strict):
    kind: Literal["backtest", "validate"]
    start: str = Field(description="First day traded, YYYY-MM-DD; earlier bars warm up the indicators")
    end: str | None = Field(default=None, description="Last day, YYYY-MM-DD (default: today)")
    data: Literal["alpaca", "history"] = Field(
        default="alpaca", description="alpaca: Alpaca's daily bars. history: proxies for SPY, IEF and BIL from 1970")
    strategy: str | None = Field(default=None, description="validate: the strategy (GET /trading/strategies)")
    mix: list[MixEntry] | None = Field(default=None, description="backtest: the mix, as in PUT /trading/profile")
    risk: dict[str, Any] | None = Field(default=None, description="backtest: risk overrides, as in the profile")


class LabRunSummary(Strict):
    id: int
    kind: Literal["backtest", "validate"]
    status: Literal["queued", "running", "done", "failed", "cancelled"]
    title: str
    spec: dict[str, Any] = Field(description="What was asked: period, data, and the mix or the strategy")
    created_by: str | None
    created_at: Timestamp
    started_at: Timestamp | None
    finished_at: Timestamp | None
    headline: str | None = Field(description="The result in one line (the verdict, or returns and drawdown)")
    error: str | None


class LabRunDetail(LabRunSummary):
    result: dict[str, Any] | None = Field(
        description="backtest: summary, curve, years, fills, fees, notes, and benchmark: the 60/40 over the same "
                    "days and limits (its title, summary, curve, years; null when the mix is the 60/40). validate: "
                    "passed, curve (out of sample), notes, report (the JSON tear sheet). notes: where the bars fell "
                    "short of the period asked for")
    report: str | None = Field(description="validate: the tear sheet in Markdown")


class LabRuns(Strict):
    runs: list[LabRunSummary]


class LabRunQueued(Strict):
    run: LabRunSummary


class LabRunData(Strict):
    run: LabRunDetail


class LabEquity(Strict):
    filename: str
    csv: str = Field(description="date, then the equity of each series, one row per session")


# -- alerts and preferences ---------------------------------------------------------------


class AlertChannel(Strict):
    name: Literal["telegram", "ntfy", "webhook"]
    label: str
    configured: bool = Field(description="Its address is set in .env (secrets never leave .env)")
    enabled: bool


class AlertCategory(Strict):
    name: str
    label: str
    description: str
    locked: bool = Field(description="Always sent: it cannot be turned off")
    enabled: bool


class AlertSettings(Strict):
    channels: list[AlertChannel]
    categories: list[AlertCategory]


class AlertSettingsBody(Strict):
    channels: dict[str, bool] = Field(default_factory=dict)
    categories: dict[str, bool] = Field(default_factory=dict)


class TestAlertResult(Strict):
    channel: str
    sent: bool
    error: str | None = Field(description="Why it failed: an HTTP status or an error type, never the address")


class TestAlertResults(Strict):
    results: list[TestAlertResult]


class Preferences(Strict):
    display_name: str = Field(description="The name the dashboard greets you by (empty: your username)")
    theme: Literal["auto", "dark", "light"]
    accent: Literal["violet", "indigo", "magenta", "teal", "amber"]
    cards: list[str] = Field(description="The overview's cards, in order")
    hidden: list[str] = Field(description="Cards not shown")


class PreferencesBody(Strict):
    display_name: str | None = None
    theme: Literal["auto", "dark", "light"] | None = None
    accent: Literal["violet", "indigo", "magenta", "teal", "amber"] | None = None
    cards: list[str] | None = None
    hidden: list[str] | None = None
