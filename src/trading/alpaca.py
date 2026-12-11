"""
NOCTURNA Trading System - Alpaca paper broker (alpaca-py).

Translates between the engine's domain model and Alpaca's Trading API. Order
reports arrive on Alpaca's trade-update websocket and are handed to the
listener from the stream's thread; the engine service queues them so the
engine itself stays single-threaded.

Live trading is disabled: the adapter refuses to start unless the paper-only
guard passes, and it only ever connects to the paper endpoint.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from decimal import ROUND_UP, Decimal
from functools import partial
from typing import Any

from src.trading.safety import assert_paper_only

from .broker import BPS, UpdateListener
from .clock import Clock
from .domain import (
    AssetClass,
    Bar,
    Fill,
    Instrument,
    Order,
    OrderRequest,
    OrderStatus,
    OrderType,
    OrderUpdate,
    Side,
    TimeInForce,
)

logger = logging.getLogger(__name__)

#: alpaca-py 0.44 exposes no timeout on any client (its REST session calls
#: ``requests`` with no timeout), so broker calls run in a thread and are
#: abandoned after this deadline: a hung broker call must not stall the engine
#: thread indefinitely. There is no separate connect timeout to set, so one
#: total deadline applies (the plan's 15s read timeout).
ALPACA_TIMEOUT_SECONDS = 15.0
#: Stream reconnect backoff (plan 1.1): 1s, 2s, 5s, 15s, 60s, capped at 5 minutes.
STREAM_BACKOFF_SECONDS: tuple[float, ...] = (1.0, 2.0, 5.0, 15.0, 60.0, 300.0)
#: Reconnects are counted as failed when the stream dies this quickly again
FAILED_RECONNECT_SECONDS = 1.0

#: Alpaca order statuses -> domain statuses. ``done_for_day`` and the
#: replace/hold states keep an order working, so they map to an open status.
_ORDER_STATUS = {
    "pending_new": OrderStatus.PENDING_NEW,
    "new": OrderStatus.NEW,
    "accepted": OrderStatus.NEW,
    "accepted_for_bidding": OrderStatus.NEW,
    "held": OrderStatus.NEW,
    "calculated": OrderStatus.NEW,
    "stopped": OrderStatus.NEW,
    "suspended": OrderStatus.NEW,
    "pending_replace": OrderStatus.NEW,
    "done_for_day": OrderStatus.NEW,
    "partially_filled": OrderStatus.PARTIALLY_FILLED,
    "filled": OrderStatus.FILLED,
    "pending_cancel": OrderStatus.PENDING_CANCEL,
    "canceled": OrderStatus.CANCELED,
    "replaced": OrderStatus.CANCELED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
}

#: Trade-update events -> domain statuses. Events not listed (pending_replace,
#: restated) change nothing the engine tracks.
_EVENT_STATUS = {
    "pending_new": OrderStatus.PENDING_NEW,
    "new": OrderStatus.NEW,
    "accepted": OrderStatus.NEW,
    "partial_fill": OrderStatus.PARTIALLY_FILLED,
    "fill": OrderStatus.FILLED,
    "pending_cancel": OrderStatus.PENDING_CANCEL,
    "canceled": OrderStatus.CANCELED,
    "replaced": OrderStatus.CANCELED,
    "expired": OrderStatus.EXPIRED,
    "rejected": OrderStatus.REJECTED,
}


def _value(enum_or_str: Any) -> str:
    return str(getattr(enum_or_str, "value", enum_or_str))


def _decimal(value: Any) -> Decimal:
    return Decimal(str(value)) if value is not None else Decimal("0")


class AlpacaBroker:
    """
    The Broker interface on Alpaca's paper Trading API.

    Crypto fees are estimated from ``crypto_fee_bps`` when a fill is booked
    (Alpaca charges purchases in the asset received and sales in USD); the
    exact amounts are taken from the account at the next reconciliation.
    """

    def __init__(self, *, api_key: str, secret_key: str, instruments: Mapping[str, Instrument], clock: Clock,
                 crypto_fee_bps: Decimal = Decimal("25"), trading_client: Any = None,
                 stock_client: Any = None, crypto_client: Any = None) -> None:
        assert_paper_only()
        if trading_client is None:
            from alpaca.trading.client import TradingClient

            trading_client = TradingClient(api_key, secret_key, paper=True)
        self._client = trading_client
        self._instruments = dict(instruments)
        self._clock = clock
        self._crypto_fee_bps = crypto_fee_bps
        self._listener: UpdateListener | None = None
        self._lock = threading.Lock()
        # Alpaca reports crypto pairs as "BTC/USD" or, in older responses, "BTCUSD"
        self._symbols = {s: s for s in self._instruments}
        self._symbols.update({s.replace("/", ""): s for s in self._instruments})
        self._api_key, self._secret_key = api_key, secret_key
        self._stock_client = stock_client
        self._crypto_client = crypto_client
        #: Daemon threads for broker calls: a call that hangs is abandoned at
        #: the deadline, but its thread is left to finish on its own.
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="alpaca-http")

    def _call[T](self, fn: Callable[[], T], what: str, timeout: float = ALPACA_TIMEOUT_SECONDS) -> T:
        """Run a broker call with a deadline; TimeoutError if it hangs."""
        future = self._executor.submit(fn)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            logger.error("Alpaca call %s timed out after %.0fs", what, timeout)
            raise

    # -- Broker interface ---------------------------------------------------

    def set_listener(self, listener: UpdateListener) -> None:
        self._listener = listener

    def submit(self, request: OrderRequest) -> None:
        from alpaca.common.exceptions import APIError

        try:
            order = self._call(lambda: self._client.submit_order(self._to_alpaca(request)), "submit_order")
        except APIError as e:
            if e.status_code == 422 and "client_order_id" in str(e):
                # Already placed (e.g. retried after a restart): report the original
                self._report_existing(request.client_order_id)
                return
            self._emit(OrderUpdate(request.client_order_id, OrderStatus.REJECTED, self._clock.now(),
                                   reason=f"Alpaca rejected the order: {e}"))
            return
        except Exception as e:  # network failure or timeout: the order may or may not exist
            logger.error("Order %s submission failed: %s", request.client_order_id, e)
            # Never REJECTED: the order's state is UNKNOWN until a probe or a
            # reconciliation says otherwise (C3).
            self._report_existing(request.client_order_id, missing_status=OrderStatus.UNKNOWN,
                                  missing_reason=f"submission failed: {type(e).__name__}; order state unknown")
            return
        self._emit(self._update_from_order(order))

    def cancel(self, client_order_id: str) -> bool:
        """
        Cancel a working order, retrying transient failures, then verify with
        the broker. True only when the order is gone or terminal at the
        broker; False when cancellation could not be verified.
        """
        from alpaca.common.exceptions import APIError

        for attempt in range(3):
            try:
                order = self._call(lambda: self._client.get_order_by_client_id(client_order_id),
                                   "get_order_by_client_id")
                break
            except APIError as e:
                if e.status_code == 404:
                    return True  # the broker does not know it: nothing to cancel
                logger.warning("Cancel lookup of %s failed: %s", client_order_id, e)
                return False
            except Exception as e:
                if attempt == 2:
                    logger.error("Cancel lookup of %s failed 3 times: %s", client_order_id, e)
                    return False
                time.sleep(0.1 * (attempt + 1))
        else:  # pragma: no cover - the loop always breaks or returns
            return False
        if _ORDER_STATUS.get(_value(order.status), OrderStatus.NEW).is_terminal:
            return True
        for attempt in range(3):
            try:
                self._call(lambda: self._client.cancel_order_by_id(order.id), "cancel_order_by_id")
                break
            except Exception as e:
                if attempt == 2:
                    logger.error("Cancel of %s failed 3 times: %s", client_order_id, e)
                    return False
                time.sleep(0.1 * (attempt + 1))
        # Verify: the order must be terminal or gone at the broker.
        for _ in range(3):
            try:
                current = self.order(client_order_id)
            except Exception:
                current = None  # lookup failure is not proof of anything; retry below
            if current is None or current.status.is_terminal:
                return True
            time.sleep(0.2)
        logger.error("Cancel of %s could not be verified: the order is still open at the broker",
                     client_order_id)
        return False

    def on_bars(self, bars: Mapping[str, Bar]) -> None:
        """Alpaca executes orders itself."""

    def positions(self) -> dict[str, Decimal]:
        held = {}
        for p in self._call(self._client.get_all_positions, "get_all_positions"):
            symbol = self._symbols.get(p.symbol, p.symbol)
            qty = abs(_decimal(p.qty))
            held[symbol] = -qty if _value(p.side) == "short" else qty
        return {s: q for s, q in held.items() if q}

    def cost_basis(self) -> dict[str, tuple[Decimal, Decimal]]:
        """(signed qty, signed cost) per symbol, for starting a ledger from the account."""
        basis = {}
        for p in self._call(self._client.get_all_positions, "get_all_positions"):
            symbol = self._symbols.get(p.symbol, p.symbol)
            qty = abs(_decimal(p.qty))
            if _value(p.side) == "short":
                qty = -qty
            basis[symbol] = (qty, qty * _decimal(p.avg_entry_price))
        return basis

    def cash(self) -> Decimal:
        return _decimal(self._call(self._client.get_account, "get_account").cash)

    def _open_orders_page(self, after: datetime | None) -> list[Any]:
        """One page of open orders, oldest first, starting after ``after``."""
        from alpaca.common.enums import Sort
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        return list(self._client.get_orders(GetOrdersRequest(
            status=QueryOrderStatus.OPEN, limit=500, direction=Sort.ASC, after=after)))

    def open_orders(self) -> list[Order]:
        """
        All open orders, paginated past Alpaca's 500-per-page cap. A page that
        returns exactly 500 is never taken as complete: the next page is
        fetched with ``after`` set past the newest order seen. Returning a
        truncated list would silently hide working orders from reconciliation.
        """

        seen: set[str] = set()
        orders: list[Order] = []
        after: datetime | None = None
        for _page in range(100):
            page = self._call(partial(self._open_orders_page, after), "get_orders")
            new = [o for o in (self._to_domain(a) for a in page) if o is not None
                   and o.client_order_id not in seen]
            if not new:
                break
            for o in new:
                seen.add(o.client_order_id)
                orders.append(o)
            if len(page) < 500:
                break
            after = max(a.created_at for a in page)
        else:
            raise RuntimeError("open_orders: more than 100 pages of open orders; refusing a truncated list")
        return orders

    def order(self, client_order_id: str) -> Order | None:
        """
        The broker's current view of one order, or None if it does not know
        it (404). Any other failure raises: callers must not mistake a lookup
        failure for "not found" (C4).
        """
        from alpaca.common.exceptions import APIError

        try:
            return self._to_domain(self._call(
                lambda: self._client.get_order_by_client_id(client_order_id), "get_order_by_client_id"))
        except APIError as e:
            if e.status_code == 404:
                return None
            raise

    def cancel_all(self) -> list[str]:
        """Alpaca's own cancel-all: every open order, whoever placed it."""
        return [str(r.id) for r in self._call(self._client.cancel_orders, "cancel_orders")]

    def close_all(self) -> list[str]:
        """
        Alpaca's own liquidation: cancels every open order and closes every
        position. Returns broker order ids, labelled as such (``broker:<id>``),
        so no caller can mistake them for client order ids.
        """
        responses = self._call(lambda: self._client.close_all_positions(cancel_orders=True),
                               "close_all_positions")
        return [f"broker:{r.order_id}" if r.order_id else f"{r.symbol}: failed ({r.status})"
                for r in responses]

    def latest_price(self, symbol: str) -> Decimal | None:
        """
        Best-effort latest trade price for a symbol the engine does not trade
        (a hand-bought position's mark at reconcile time). None when the
        symbol is unknown or the lookup fails; never raises.
        """
        try:
            if "/" in symbol:
                if self._crypto_client is None:
                    from alpaca.data.historical import CryptoHistoricalDataClient

                    self._crypto_client = CryptoHistoricalDataClient(self._api_key, self._secret_key)
                from alpaca.data.requests import CryptoLatestTradeRequest

                trades = self._crypto_client.get_crypto_latest_trade(
                    CryptoLatestTradeRequest(symbol_or_symbols=symbol))
            else:
                if self._stock_client is None:
                    from alpaca.data.historical import StockHistoricalDataClient

                    self._stock_client = StockHistoricalDataClient(self._api_key, self._secret_key)
                from alpaca.data.requests import StockLatestTradeRequest

                trades = self._stock_client.get_stock_latest_trade(
                    StockLatestTradeRequest(symbol_or_symbols=symbol))
            trade = trades.get(symbol) or trades.get(symbol.replace("/", ""))
            return _decimal(trade.price) if trade is not None else None
        except Exception as e:
            logger.warning("Latest price for %s failed: %s", symbol, e)
            return None

    # -- trade updates ------------------------------------------------------

    def handle_trade_update(self, update: Any) -> None:
        """Called from the trade-update stream with an alpaca-py TradeUpdate."""
        event = _value(update.event)
        status = _EVENT_STATUS.get(event)
        if status is None:
            return
        order = update.order
        fill = None
        if event in ("fill", "partial_fill") and update.qty and update.price:
            fill = self._fill_from(order, update)
        self._emit(OrderUpdate(order.client_order_id, status, update.timestamp, fill=fill,
                               broker_order_id=str(order.id)))

    def _fill_from(self, order: Any, update: Any) -> Fill:
        symbol = self._symbols.get(order.symbol, order.symbol)
        side = Side(_value(order.side))
        qty, price = _decimal(update.qty), _decimal(update.price)
        fee, fee_qty = Decimal("0"), Decimal("0")
        instrument = self._instruments.get(symbol)
        if instrument is not None and instrument.asset_class is AssetClass.CRYPTO:
            if side is Side.BUY:
                fee_qty = (qty * self._crypto_fee_bps / BPS / instrument.qty_increment).to_integral_value(
                    rounding=ROUND_UP) * instrument.qty_increment
                fee_qty = min(fee_qty, qty / 2)
            else:
                fee = qty * price * self._crypto_fee_bps / BPS
        execution = update.execution_id or f"{order.id}:{_decimal(order.filled_qty)}"
        return Fill(f"alpaca:{execution}", order.client_order_id, symbol, side, qty, price, fee,
                    update.timestamp, fee_qty=fee_qty)

    # -- conversions --------------------------------------------------------

    def _emit(self, update: OrderUpdate) -> None:
        if self._listener is not None:
            self._listener(update)

    def _report_existing(self, client_order_id: str, missing_status: OrderStatus | None = None,
                         missing_reason: str = "") -> None:
        try:
            existing = self._call(lambda: self._client.get_order_by_client_id(client_order_id),
                                  "get_order_by_client_id")
        except Exception:
            if missing_status is not None:
                self._emit(OrderUpdate(client_order_id, missing_status, self._clock.now(), reason=missing_reason))
            return
        self._emit(self._update_from_order(existing))

    def _update_from_order(self, order: Any) -> OrderUpdate:
        status = _ORDER_STATUS.get(_value(order.status), OrderStatus.NEW)
        filled = _decimal(order.filled_qty)
        return OrderUpdate(order.client_order_id, status, self._clock.now(), broker_order_id=str(order.id),
                           reason=_value(order.status),
                           filled_qty=filled if filled else None,
                           avg_fill_price=_decimal(order.filled_avg_price) if filled else None,
                           fill_id=f"alpaca:{order.id}:{filled}" if filled else None)

    def _to_domain(self, order: Any) -> Order | None:
        symbol = self._symbols.get(order.symbol, order.symbol)
        try:
            request = OrderRequest(
                client_order_id=order.client_order_id, symbol=symbol, side=Side(_value(order.side)),
                qty=_decimal(order.qty), order_type=OrderType(_value(order.order_type or order.type)),
                time_in_force=TimeInForce(_value(order.time_in_force)),
                limit_price=_decimal(order.limit_price) if order.limit_price else None,
                stop_price=_decimal(order.stop_price) if order.stop_price else None,
            )
        except ValueError as e:  # an order type the engine does not model (e.g. trailing stop)
            logger.warning("Ignoring Alpaca order %s: %s", order.client_order_id, e)
            return None
        filled = _decimal(order.filled_qty)
        return Order(
            request=request,
            status=_ORDER_STATUS.get(_value(order.status), OrderStatus.NEW),
            created_at=order.created_at,
            updated_at=order.updated_at,
            broker_order_id=str(order.id),
            filled_qty=filled,
            avg_fill_price=_decimal(order.filled_avg_price) if filled else None,
        )

    def _to_alpaca(self, request: OrderRequest) -> Any:
        from alpaca.trading import enums
        from alpaca.trading.requests import (
            LimitOrderRequest,
            MarketOrderRequest,
            StopLimitOrderRequest,
            StopOrderRequest,
        )

        common = dict(symbol=request.symbol, qty=float(request.qty),
                      side=enums.OrderSide(request.side.value),
                      time_in_force=enums.TimeInForce(request.time_in_force.value),
                      client_order_id=request.client_order_id)
        if request.order_type is OrderType.MARKET:
            return MarketOrderRequest(**common)
        # OrderRequest requires the prices each order type uses
        limit, stop = request.limit_price, request.stop_price
        if request.order_type is OrderType.LIMIT:
            assert limit is not None
            return LimitOrderRequest(**common, limit_price=float(limit))
        if request.order_type is OrderType.STOP:
            assert stop is not None
            return StopOrderRequest(**common, stop_price=float(stop))
        assert limit is not None and stop is not None
        return StopLimitOrderRequest(**common, limit_price=float(limit), stop_price=float(stop))


def load_instruments(client: Any, wanted: Iterable[tuple[str, AssetClass]]) -> dict[str, Instrument]:
    """
    Build instruments from Alpaca's asset records. Equities trade in whole
    shares (fractional orders cannot use the opening auction); crypto uses
    Alpaca's minimum order size and increment.

    Raises:
        ValueError: If an asset is missing or not tradable.
    """
    instruments = {}
    for symbol, asset_class in wanted:
        asset = client.get_asset(symbol)
        if not asset.tradable or _value(asset.status) != "active":
            raise ValueError(f"{symbol} is not tradable on Alpaca")
        if asset_class is AssetClass.CRYPTO:
            increment = _decimal(asset.min_trade_increment) if asset.min_trade_increment else Decimal("1e-9")
            minimum = _decimal(asset.min_order_size) if asset.min_order_size else increment
            instruments[symbol] = Instrument(symbol, asset_class, qty_increment=increment, min_qty=minimum)
        else:
            instruments[symbol] = Instrument(symbol, asset_class, shortable=bool(asset.shortable and
                                                                                 asset.easy_to_borrow))
    return instruments


class TradeUpdateStream:
    """
    Runs Alpaca's trade-update websocket in a daemon thread, with liveness
    and reconnects (C1).

    * ``last_update_at`` is stamped on every update the handler receives;
      ``connected`` tells whether the websocket thread is currently inside
      ``run()``; ``is_alive()`` is True only while the thread is alive and
      connected.
    * When ``run()`` returns (a drop, not a stop), the stream reconnects with
      exponential backoff (1s, 2s, 5s, 15s, 60s, capped at 5 min). A run that
      dies within a second counts as a failed reconnect; ``on_disconnect``
      fires after 2 failed reconnects, ``on_reconnect`` fires when a reconnect
      attempt starts. The service forces a reconciliation on every reconnect.
    """

    def __init__(self, *, api_key: str, secret_key: str, on_update: Callable[[Any], None],
                 stream: Any = None, on_reconnect: Callable[[], None] | None = None,
                 on_disconnect: Callable[[int], None] | None = None,
                 backoff: tuple[float, ...] = STREAM_BACKOFF_SECONDS) -> None:
        if stream is None:
            from alpaca.trading.stream import TradingStream

            stream = TradingStream(api_key, secret_key, paper=True)
        self._stream = stream
        self._on_update = on_update
        self._on_reconnect = on_reconnect
        self._on_disconnect = on_disconnect
        self._backoff = backoff
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._lock = threading.Lock()
        self.last_update_at: datetime | None = None
        self.connected = False
        self.reconnect_count = 0
        self.failed_reconnects = 0

    def start(self) -> None:
        async def handler(update: Any) -> None:
            try:
                with self._lock:
                    self.last_update_at = datetime.now(UTC)
                self._on_update(update)
            except Exception:
                logger.exception("Trade update handler failed")

        self._stream.subscribe_trade_updates(handler)
        self._stopping.clear()
        self._thread = threading.Thread(target=self._run_loop, name="alpaca-trade-updates", daemon=True)
        self._thread.start()

    def _run_loop(self) -> None:
        attempt = 0
        while not self._stopping.is_set():
            if attempt:
                # A new run after a disconnect: this is a reconnect. The
                # service forces a reconciliation on it (reconnect_count).
                self.reconnect_count += 1
                if self._on_reconnect is not None:
                    self._on_reconnect()
            started = time.monotonic()
            self.connected = True
            try:
                self._stream.run()
            except Exception:
                logger.exception("Trade update stream failed")
            finally:
                self.connected = False
            if self._stopping.is_set():
                return
            # run() returned: the websocket dropped.
            attempt += 1
            if time.monotonic() - started < FAILED_RECONNECT_SECONDS:
                self.failed_reconnects += 1
                logger.warning("Trade update stream died after %.2fs (failed reconnect %d)",
                               time.monotonic() - started, self.failed_reconnects)
                if self.failed_reconnects == 2 and self._on_disconnect is not None:
                    self._on_disconnect(self.failed_reconnects)
            else:
                self.failed_reconnects = 0
            delay = self._backoff[min(attempt - 1, len(self._backoff) - 1)]
            logger.warning("Trade update stream disconnected; reconnecting in %.0fs (attempt %d)",
                           delay, attempt)
            if self._stopping.wait(delay):
                return

    def is_alive(self) -> bool:
        """True while the stream thread is alive (connected, or backing off between reconnects)."""
        return self._thread is not None and self._thread.is_alive()

    def stream_status(self) -> dict[str, Any]:
        """Liveness for the service and the dashboard: connection, last update, reconnects."""
        return {
            "connected": self.connected,
            "last_update_at": self.last_update_at.isoformat() if self.last_update_at else None,
            "reconnect_count": self.reconnect_count,
            "failed_reconnects": self.failed_reconnects,
        }

    def stop(self) -> None:
        self._stopping.set()
        try:
            self._stream.stop()
        except Exception as e:
            logger.warning("Stopping the trade update stream failed: %s", e)
