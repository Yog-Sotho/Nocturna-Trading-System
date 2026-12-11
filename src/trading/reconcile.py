"""
NOCTURNA Trading System - Reconciliation with the broker.

The broker is the source of truth for cash, positions and orders. Reconciliation
is split in two parts, so one never blocks the other:

* positions/cash — runs always, even with open orders (a GTC order working
  for days must not suppress position/cash reconciliation for days);
* order adoption — runs only when no order update is waiting to be processed,
  or a fill could be counted twice.

An order is never marked CANCELED on a lookup *failure*: only on a positive
terminal status from the broker. A lookup failure leaves the order UNKNOWN:
it is retried later and alerted after repeated failures. An order the broker
does not know at all (404) is cancelled in the engine's view; an order the
broker reports open is adopted, not cancelled.

An adjustment that raises equity (a deposit, a dividend) moves the risk
gate's high-water mark with it, so it cannot mask a drawdown. One that lowers
equity counts as a loss: a withdrawal can trip the kill switch, which fails
safe, and resuming after a drawdown halt does not restart the high-water mark.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from .broker import Broker
from .domain import OrderStatus, OrderUpdate
from .engine import Engine


@dataclass(frozen=True)
class Discrepancy:
    item: str  # a symbol, or "cash"
    engine: Decimal
    broker: Decimal

    @property
    def delta(self) -> Decimal:
        return self.broker - self.engine


@dataclass(frozen=True)
class ReconciliationReport:
    timestamp: datetime
    discrepancies: tuple[Discrepancy, ...]
    adopted_orders: tuple[str, ...]
    closed_orders: tuple[str, ...]
    #: Orders whose broker lookup failed: state unknown, not cancelled
    unknown_orders: tuple[str, ...] = ()
    #: Symbols adjusted without a market price (no mark was available)
    unpriced: tuple[str, ...] = ()
    #: Total absolute drift in dollars (|quantity drift| x price, cash at face value)
    drift_usd: Decimal = Decimal("0")
    #: Discrepancies the engine cannot explain from its own fills
    unexplained_drift_count: int = 0

    @property
    def in_sync(self) -> bool:
        return not (self.discrepancies or self.adopted_orders or self.closed_orders)


def _mark(engine: Engine, broker: Broker, symbol: str) -> tuple[Decimal, bool]:
    """Best available price for ``symbol``: broker mark, engine price, entry price."""
    latest = getattr(broker, "latest_price", None)
    if latest is not None:
        price = latest(symbol)
        if price is not None and price > 0:
            return price, True
    price = engine.prices.get(symbol)
    if price is not None and price > 0:
        return price, True
    avg = engine.ledger.position(symbol).avg_price
    if avg > 0:
        return avg, True
    return Decimal("0"), False


def reconcile_positions(engine: Engine, broker: Broker) -> tuple[list[Discrepancy], tuple[str, ...], Decimal]:
    """Positions and cash only. Runs always, even with open orders."""
    discrepancies: list[Discrepancy] = []
    unpriced: list[str] = []
    drift = Decimal("0")
    ledger = engine.ledger
    held = broker.positions()
    for symbol in sorted(set(held) | set(ledger.positions)):
        mine, theirs = ledger.position(symbol).qty, held.get(symbol, Decimal("0"))
        if mine == theirs:
            continue
        price, priced = _mark(engine, broker, symbol)
        if not priced:
            unpriced.append(symbol)  # price stays 0: flagged, never silently valued
        ledger.adjust_position(symbol, theirs - mine, price)
        discrepancies.append(Discrepancy(symbol, mine, theirs))
        drift += abs(theirs - mine) * price
    cash = broker.cash()
    old_cash = ledger.cash
    if cash != old_cash:
        discrepancies.append(Discrepancy("cash", old_cash, cash))
        ledger.adjust_cash(cash - old_cash)
        drift += abs(cash - old_cash)
    return discrepancies, tuple(unpriced), drift


def reconcile_orders(engine: Engine, broker: Broker) -> tuple[list[str], list[str], list[str]]:
    """
    Order adoption only. Call only when no order update is waiting to be
    processed, or a fill could be counted twice.

    Returns:
        (adopted, closed, unknown) client order ids.
    """
    broker_open = {o.client_order_id: o for o in broker.open_orders()}
    adopted = []
    for client_order_id, order in broker_open.items():
        if client_order_id not in engine.orders:
            engine.sync_order(order)
            adopted.append(client_order_id)

    closed, unknown = [], []
    for order in engine.open_orders():
        client_order_id = order.client_order_id
        if client_order_id in broker_open:
            continue
        try:
            final = broker.order(client_order_id)
        except Exception:
            # Lookup failure: the order's state is UNKNOWN. Never cancel on
            # a failure; retry at the next reconciliation.
            unknown.append(client_order_id)
            continue
        if final is None:
            # The broker positively does not know it (404): it never reached
            # the broker (e.g. lost in a network failure).
            final = order.apply(OrderUpdate(client_order_id, OrderStatus.CANCELED, engine.clock.now(),
                                            reason="not found at the broker"))
            engine.sync_order(final)
            closed.append(client_order_id)
        elif final.status.is_terminal:
            engine.sync_order(final)
            closed.append(client_order_id)
        else:
            # The broker reports it open but open_orders() missed it: adopt
            # the broker's view, do not cancel a live order.
            engine.sync_order(final)
            adopted.append(client_order_id)
    return adopted, closed, unknown


def reconcile(engine: Engine, broker: Broker) -> ReconciliationReport:
    """Make the engine agree with the broker: positions/cash plus order adoption."""
    equity_before = engine.equity()
    discrepancies, unpriced, drift = reconcile_positions(engine, broker)
    adopted, closed, unknown = reconcile_orders(engine, broker)
    gain = engine.equity() - equity_before
    if gain > 0:
        engine.risk.adjust_for_flow(gain)
        engine.emit_risk_state()

    report = ReconciliationReport(engine.clock.now(), tuple(discrepancies), tuple(adopted), tuple(closed),
                                  unknown_orders=tuple(unknown), unpriced=unpriced, drift_usd=drift,
                                  unexplained_drift_count=len(discrepancies))
    if not report.in_sync or report.unknown_orders:
        engine._emit("reconciled", detail=_describe(report))
    return report


def _describe(report: ReconciliationReport) -> str:
    parts = [f"{d.item}: engine {d.engine} -> broker {d.broker}" for d in report.discrepancies]
    if report.adopted_orders:
        parts.append(f"adopted orders {', '.join(report.adopted_orders)}")
    if report.closed_orders:
        parts.append(f"closed orders {', '.join(report.closed_orders)}")
    if report.unknown_orders:
        parts.append(f"order state unknown after lookup failure: {', '.join(report.unknown_orders)}")
    if report.unpriced:
        parts.append(f"no market price for {', '.join(report.unpriced)}")
    return "; ".join(parts)
