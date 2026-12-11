"""
NOCTURNA Trading System - Alerts and the heartbeat.

What needs a person's attention (the kill switch, a halt, the daily loss
limit, broker and strategy errors, a fill the engine did not place, positions
corrected from the broker, a failed engine, an engine process that stopped
answering) is sent to any of:

* Telegram: a bot's ``sendMessage`` (ALERT_TELEGRAM_BOT_TOKEN, ALERT_TELEGRAM_CHAT_ID);
* ntfy: a topic URL such as ``https://ntfy.sh/<topic>`` (ALERT_NTFY_URL, and
  ALERT_NTFY_TOKEN for a protected topic); anyone who knows a public topic's
  name can read it, so pick one that cannot be guessed;
* any webhook that takes a JSON POST (ALERT_WEBHOOK_URL).

Alerts go out from a thread of their own, so the engine never waits on a chat
service, and one repeated within ``DEDUP_WINDOW`` is sent once.

Each alert has a category (``CATEGORIES``). On the dashboard the operator
chooses which optional categories are sent and which configured channels are
used (``AlertChoices``, stored in the database and read by every process);
safety and problem alerts cannot be turned off, and at least one configured
channel is always used.

The heartbeat (HEARTBEAT_URL, a healthchecks.io check's ping URL) is the dead
man's switch: it is pinged while the engine runs and pinged at ``/fail`` when
the engine has failed. A stopped engine, a dead process or a dead host sends
nothing, and the check alerts once its grace period runs out.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol
from urllib.parse import urlsplit, urlunsplit

from flask import Flask

from src.config import Settings

from .clock import Clock
from .engine import EngineEvent
from .runtime import STALE_AFTER

logger = logging.getLogger(__name__)

#: An alert with the same key as one sent this recently is not sent again
DEDUP_WINDOW = timedelta(minutes=15)
#: Telegram's limit is 4096 characters; ntfy sends longer bodies as attachments
TELEGRAM_MAX_CHARS = 4096
NTFY_MAX_BYTES = 4096
HTTP_TIMEOUT = 10.0
#: healthchecks.io asks for at most 5 pings a minute per check
MIN_PING_GAP = 15.0


@dataclass(frozen=True)
class Category:
    label: str
    description: str
    #: Always sent: the dashboard cannot turn it off
    locked: bool = False
    #: Sent until the operator chooses otherwise
    default: bool = True


CATEGORIES: dict[str, Category] = {
    "safety": Category("Safety", "The kill switch, a halt, the daily loss limit.", locked=True),
    "problems": Category("Problems", "Broker errors, a fill the engine did not place, a failed engine, "
                                     "an engine process that stopped answering.", locked=True),
    "warnings": Category("Warnings", "Strategy and engine errors, positions corrected from the broker."),
    "lifecycle": Category("Comings and goings", "The engine process starting and stopping, trading resumed, "
                                                "the engine answering again."),
    "fills": Category("Fills", "Every order the engine filled.", default=False),
    "lab": Category("Strategy lab", "A lab run finished or failed."),
}
CHANNELS: dict[str, str] = {"telegram": "Telegram", "ntfy": "ntfy", "webhook": "Webhook"}


@dataclass(frozen=True)
class Alert:
    title: str
    message: str = ""
    urgent: bool = False
    #: Alerts with the same key are sent once per DEDUP_WINDOW; empty never deduplicates
    key: str = ""
    #: A CATEGORIES name; an alert without one is a problem, so it is never silenced by mistake
    category: str = "problems"


@dataclass(frozen=True)
class AlertChoices:
    """What the operator chose on the dashboard; a channel or category not mentioned keeps its default."""

    channels: Mapping[str, bool] = field(default_factory=dict)
    categories: Mapping[str, bool] = field(default_factory=dict)

    def sends(self, category: str) -> bool:
        known = CATEGORIES.get(category)
        if known is None or known.locked:
            return True
        return self.categories.get(category, known.default)

    def uses(self, channel: str) -> bool:
        return self.channels.get(channel, True)

    def to_dict(self) -> dict[str, dict[str, bool]]:
        return {"channels": dict(self.channels), "categories": dict(self.categories)}

    @classmethod
    def from_dict(cls, data: Any) -> AlertChoices:
        """Stored choices; anything unrecognised is ignored, so a bad row cannot silence an alert."""
        if not isinstance(data, Mapping):
            return cls()

        def flags(value: Any, known: Mapping[str, Any]) -> dict[str, bool]:
            if not isinstance(value, Mapping):
                return {}
            return {k: v for k, v in value.items() if k in known and isinstance(v, bool)}

        return cls(flags(data.get("channels"), CHANNELS), flags(data.get("categories"), CATEGORIES))


Post = Callable[[str, bytes, Mapping[str, str]], None]


def http_post(url: str, body: bytes, headers: Mapping[str, str]) -> None:
    """
    Raises:
        urllib.error.HTTPError: On a non-2xx answer.
        urllib.error.URLError: If the service cannot be reached.
    """
    if urlsplit(url).scheme not in ("http", "https"):
        raise ValueError("only http(s) URLs are allowed")
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    # The scheme is checked above, so B310 (file:// and custom schemes) does not apply
    with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT):  # nosec B310
        pass


def _describe_failure(e: Exception) -> str:
    """Never the exception text: it can hold the URL, and the URL holds the secret."""
    return f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else type(e).__name__


def _retryable(e: Exception) -> bool:
    return not isinstance(e, urllib.error.HTTPError) or e.code == 429 or e.code >= 500


class Sink(Protocol):
    name: str

    def send(self, alert: Alert) -> None: ...


class TelegramSink:
    name = "telegram"

    def __init__(self, token: str, chat_id: str, post: Post = http_post) -> None:
        self._url = f"https://api.telegram.org/bot{token}/sendMessage"
        self._chat_id = chat_id
        self._post = post

    def send(self, alert: Alert) -> None:
        text = f"{alert.title}\n{alert.message}" if alert.message else alert.title
        body = {"chat_id": self._chat_id, "text": text[:TELEGRAM_MAX_CHARS],
                "disable_notification": not alert.urgent}
        self._post(self._url, json.dumps(body).encode(), {"Content-Type": "application/json"})


class NtfySink:
    name = "ntfy"

    def __init__(self, url: str, token: str | None = None, post: Post = http_post) -> None:
        self._url = url
        self._token = token
        self._post = post

    def send(self, alert: Alert) -> None:
        headers = {
            # Header values must be Latin-1 for http.client; the message carries anything else
            "Title": alert.title.encode("ascii", "replace").decode(),
            "Priority": "5" if alert.urgent else "3",
            "Tags": "rotating_light" if alert.urgent else "information_source",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        body = (alert.message or alert.title).encode()[:NTFY_MAX_BYTES]
        self._post(self._url, body.decode(errors="ignore").encode(), headers)


class WebhookSink:
    name = "webhook"

    def __init__(self, url: str, post: Post = http_post) -> None:
        self._url = url
        self._post = post

    def send(self, alert: Alert) -> None:
        body = {"title": alert.title, "message": alert.message, "urgent": alert.urgent,
                "timestamp": datetime.now(UTC).isoformat()}
        self._post(self._url, json.dumps(body).encode(), {"Content-Type": "application/json"})


class _Background:
    """Runs jobs in order on one daemon thread, started on first use so it lives in the forked worker."""

    def __init__(self, name: str, maxsize: int = 100) -> None:
        self._name = name
        self._queue: queue.Queue[Callable[[], None]] = queue.Queue(maxsize)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(self, job: Callable[[], None]) -> bool:
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            return False
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
                self._thread.start()
        return True

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            try:
                job()
            except Exception:
                logger.exception("%s job failed", self._name)
            finally:
                self._queue.task_done()

    def flush(self, timeout: float) -> bool:
        """Wait until every submitted job has run; False if some are still waiting at ``timeout``."""
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.01)
        return True


class AlertDispatcher:
    def __init__(self, sinks: list[Sink], clock: Clock | None = None, dedup_window: timedelta = DEDUP_WINDOW,
                 retry_delays: tuple[float, ...] = (2.0, 10.0),
                 choices: Callable[[], AlertChoices] | None = None) -> None:
        """
        Args:
            retry_delays: Waits before each retry of a send that failed for a reason worth retrying.
            choices: The operator's current choices; read on the sending thread, never the caller's.
        """
        self._sinks = list(sinks)
        self._choices = choices or AlertChoices
        self._now = clock.now if clock is not None else (lambda: datetime.now(UTC))
        self._window = dedup_window
        self._retry_delays = retry_delays
        self._lock = threading.Lock()
        self._sent: dict[str, datetime] = {}
        #: Key -> when the in-flight alert was raised; expires like _sent, so
        #: a delivery still queued or blocked after the window cannot
        #: suppress a repeat raised after the window.
        self._inflight: dict[str, datetime] = {}
        self._background = _Background("alerts")

    @property
    def enabled(self) -> bool:
        return bool(self._sinks)

    @property
    def channels(self) -> list[str]:
        """The configured channels."""
        return [sink.name for sink in self._sinks]

    def _current_choices(self) -> AlertChoices:
        try:
            return self._choices()
        except Exception:
            logger.exception("Reading the alert choices failed; sending as by default")
            return AlertChoices()

    def _chosen_sinks(self, choices: AlertChoices) -> list[Sink]:
        """The channels in use; all of them if the choices turned every configured one off."""
        return [sink for sink in self._sinks if choices.uses(sink.name)] or list(self._sinks)

    def notify(self, alert: Alert) -> None:
        logger.log(logging.WARNING if alert.urgent else logging.INFO, "Alert: %s. %s", alert.title, alert.message)
        if not self._sinks:
            return
        notified_at = self._now()
        if alert.key:
            with self._lock:
                self._sent = {k: at for k, at in self._sent.items() if notified_at - at < self._window}
                self._inflight = {k: at for k, at in self._inflight.items() if notified_at - at < self._window}
                if alert.key in self._sent or alert.key in self._inflight:
                    return
                self._inflight[alert.key] = notified_at
        if not self._background.submit(lambda: self._deliver_and_record(alert, notified_at)):
            logger.error("Too many alerts waiting; dropped: %s", alert.title)
            if alert.key:
                with self._lock:
                    if self._inflight.get(alert.key) == notified_at:
                        del self._inflight[alert.key]

    def _deliver_and_record(self, alert: Alert, notified_at: datetime) -> None:
        delivered = self._deliver(alert)
        if alert.key:
            with self._lock:
                # Only clear our own in-flight marker: a repeat raised after
                # the window may already have replaced it.
                if self._inflight.get(alert.key) == notified_at:
                    del self._inflight[alert.key]
                # Dedup is recorded only on actual delivery: a failed send
                # does not silence the next attempt. The window runs from
                # when the alert was raised, not from when the background
                # thread finished delivering it: a slow delivery must not
                # extend the window and suppress a later repeat.
                if delivered and notified_at > self._sent.get(alert.key, notified_at - self._window):
                    self._sent[alert.key] = notified_at

    def _send_to_sink(self, sink: Sink, alert: Alert) -> bool:
        """Send to one sink, with retries; True when it was delivered."""
        for attempt, delay in enumerate((0.0, *self._retry_delays), start=1):
            time.sleep(delay)
            try:
                sink.send(alert)
                return True
            except Exception as e:
                logger.warning("Alert via %s failed (attempt %d): %s", sink.name, attempt, _describe_failure(e))
                if not _retryable(e):
                    return False
        return False

    def _deliver(self, alert: Alert) -> bool:
        """
        Send to every channel in use. Sinks run in parallel, so one sink's
        retries never delay a safety alert to another channel.

        Returns:
            True when at least one channel received the alert.
        """
        choices = self._current_choices()
        if not choices.sends(alert.category):
            logger.info("Alert not sent (%s alerts are turned off): %s", alert.category, alert.title)
            return False
        sinks = self._chosen_sinks(choices)
        if len(sinks) == 1:
            return self._send_to_sink(sinks[0], alert)
        with ThreadPoolExecutor(max_workers=len(sinks), thread_name_prefix="alert-sink") as pool:
            # Consume every result: any() would short-circuit and the map
            # iterator cancels the futures it never yielded.
            return any(list(pool.map(lambda sink: self._send_to_sink(sink, alert), sinks)))

    def flush(self, timeout: float = 30.0) -> bool:
        return self._background.flush(timeout)

    def deliver_now(self, alert: Alert) -> list[tuple[str, str | None]]:
        """
        Send once on this thread, whatever its category, to every channel in use:
        each channel's name and why it failed (None if sent).
        """
        results: list[tuple[str, str | None]] = []
        for sink in self._chosen_sinks(self._current_choices()):
            try:
                sink.send(alert)
                results.append((sink.name, None))
            except Exception as e:
                results.append((sink.name, _describe_failure(e)))
        return results


def build_alerts(settings: Settings, choices: Callable[[], AlertChoices] | None = None) -> AlertDispatcher:
    sinks: list[Sink] = []
    if settings.alert_telegram_bot_token is not None and settings.alert_telegram_chat_id:
        sinks.append(TelegramSink(settings.alert_telegram_bot_token.get_secret_value(),
                                  settings.alert_telegram_chat_id))
    if settings.alert_ntfy_url is not None:
        token = settings.alert_ntfy_token.get_secret_value() if settings.alert_ntfy_token else None
        sinks.append(NtfySink(settings.alert_ntfy_url.get_secret_value(), token))
    if settings.alert_webhook_url is not None:
        sinks.append(WebhookSink(settings.alert_webhook_url.get_secret_value()))
    return AlertDispatcher(sinks, choices=choices)


# -- what is worth an alert ------------------------------------------------------------


class EngineAlerts:
    """An engine listener: the events that need a person become alerts."""

    def __init__(self, alerts: AlertDispatcher) -> None:
        self._alerts = alerts

    def __call__(self, event: EngineEvent) -> None:
        alert = event_alert(event)
        if alert is not None:
            self._alerts.notify(alert)


def event_alert(event: EngineEvent) -> Alert | None:
    detail = event.detail
    match event.kind:
        case "kill_switch":
            # The halt that follows carries the same reason, so it is not sent twice
            return Alert("Kill switch: trading halted", detail, urgent=True, key=f"halt:{detail}", category="safety")
        case "halt":
            return Alert("Trading halted", detail, urgent=True, key=f"halt:{detail}", category="safety")
        case "resume":
            return Alert("Trading resumed", category="lifecycle")
        case "broker_error":
            return Alert("Broker error", detail, urgent=True, key=f"broker_error:{detail}")
        case "strategy_error":
            return Alert("Strategy error", detail, key=f"strategy_error:{detail}", category="warnings")
        case "unknown_fill" if event.fill is not None:
            fill = event.fill
            return Alert("Fill the engine did not place",
                         f"{fill.side.value} {fill.qty} {fill.symbol} at {fill.price} "
                         f"(client order {fill.client_order_id})", urgent=True, key=f"unknown_fill:{fill.fill_id}")
        case "fill" if event.fill is not None:
            fill = event.fill
            return Alert(f"Filled: {fill.side.value} {fill.qty} {fill.symbol}",
                         f"at {fill.price}, fee {fill.fee} (client order {fill.client_order_id})", category="fills")
        case "reconciled":
            return Alert("Positions corrected from the broker", detail, key="reconciled", category="warnings")
        case "reconciliation_stale":
            return Alert("No reconciliation for 15 minutes", detail, urgent=True,
                         key="reconciliation_stale", category="problems")
    return None


class Heartbeat:
    """
    Pings ``url`` while the engine is healthy and ``url``/fail when it is not:
    at once when that changes, otherwise once per ``interval``, and never
    faster than ``MIN_PING_GAP``.
    """

    def __init__(self, url: str, interval: float = 60.0, post: Post = http_post,
                 clock: Callable[[], float] = time.monotonic) -> None:
        parts = urlsplit(url)
        self._ok_url = url
        self._fail_url = urlunsplit(parts._replace(path=parts.path.rstrip("/") + "/fail"))
        self._interval = max(interval, MIN_PING_GAP)
        self._post = post
        self._clock = clock
        self._last: float | None = None
        self._healthy: bool | None = None
        self._background = _Background("heartbeat", maxsize=10)

    def beat(self, healthy: bool, detail: str = "") -> None:
        now = self._clock()
        if self._last is not None:
            gap = now - self._last
            if gap < MIN_PING_GAP or (healthy == self._healthy and gap < self._interval):
                return
        self._last, self._healthy = now, healthy
        url = self._ok_url if healthy else self._fail_url
        self._background.submit(lambda: self._ping(url, detail))

    def _ping(self, url: str, detail: str) -> None:
        try:
            self._post(url, detail.encode(), {"Content-Type": "text/plain; charset=utf-8"})
        except Exception as e:
            logger.warning("Heartbeat ping failed: %s", _describe_failure(e))

    def flush(self, timeout: float = 30.0) -> bool:
        return self._background.flush(timeout)


def build_heartbeat(settings: Settings) -> Heartbeat | None:
    if settings.heartbeat_url is None:
        return None
    return Heartbeat(settings.heartbeat_url.get_secret_value(), settings.heartbeat_interval_seconds)


class EngineMonitor:
    """
    Watches the engine's views where the engine runs: alerts when it fails,
    reports a new error or reaches the daily loss limit, and drives the
    heartbeat. Call it with each views document.
    """

    def __init__(self, alerts: AlertDispatcher, heartbeat: Heartbeat | None = None) -> None:
        self._alerts = alerts
        self._heartbeat = heartbeat
        self._state: str | None = None
        self._error: str | None = None
        self._cooling_down = False
        self._stream_down = False

    def __call__(self, views: Mapping[str, Any]) -> None:
        status = views["status"]
        state, error = status["state"], status.get("last_error")
        if state == "failed" and self._state != "failed":
            self._alerts.notify(Alert("Engine failed", error or "", urgent=True))
        if state == "running" and error and error != self._error:
            category = error.partition(":")[0]
            self._alerts.notify(Alert("Engine error", error, key=f"engine_error:{category}", category="warnings"))
        cooling_down = bool((status.get("risk") or {}).get("cooling_down"))
        if cooling_down and not self._cooling_down:
            self._alerts.notify(Alert(
                "Daily loss limit reached",
                f"No new orders until the next New York trading day (equity {status.get('equity')})",
                urgent=True, key="cooling_down", category="safety"))
        # Trade-update stream watchdog: alert once the stream has been down
        # with 2 failed reconnects, and once when it comes back.
        stream = status.get("stream") or {}
        if stream:
            down = not stream.get("connected") and stream.get("failed_reconnects", 0) >= 2
            if down and not self._stream_down:
                self._alerts.notify(Alert(
                    "Trade-update stream disconnected",
                    f"{stream.get('failed_reconnects')} failed reconnects; fills arrive only via reconciliation",
                    urgent=True, key="stream_disconnected"))
            elif not down and self._stream_down:
                self._alerts.notify(Alert("Trade-update stream reconnected",
                                          f"{stream.get('reconnect_count', 0)} reconnects",
                                          category="lifecycle"))
            self._stream_down = down
        self._state, self._error, self._cooling_down = state, error, cooling_down
        if self._heartbeat is not None and state in ("running", "failed"):
            self._heartbeat.beat(state == "running", _summary(status))


def _summary(status: Mapping[str, Any]) -> str:
    parts = [f"state {status['state']}"]
    for name in ("equity", "halted", "last_error"):
        if status.get(name) is not None:
            parts.append(f"{name} {status[name]}")
    return ", ".join(parts)


class ReachabilityMonitor:
    """
    Watches, from the web API, that a separate engine process still answers:
    the engine process reports everything else itself, but cannot report its
    own death. An engine never seen since this process started is left to the
    heartbeat, so starting the API before the engine does not alert.
    """

    def __init__(self, alerts: AlertDispatcher) -> None:
        self._alerts = alerts
        self._state: str | None = None

    def __call__(self, views: Mapping[str, Any]) -> None:
        state = views["status"]["state"]
        if state == "unreachable" and self._state not in (None, "unreachable"):
            self._alerts.notify(Alert(
                "Engine not answering",
                f"The engine process has not published a heartbeat for {int(STALE_AFTER.total_seconds())} seconds; "
                "trading may have stopped. The emergency stop still reaches the broker.",
                urgent=True, key="engine_unreachable"))
        elif self._state == "unreachable" and state != "unreachable":
            self._alerts.notify(Alert("Engine answering again", f"state {state}", category="lifecycle"))
        if state != "unreachable" or self._state is not None:
            self._state = state


def start_monitoring(app: Flask, interval: float = 5.0) -> threading.Thread | None:
    """
    Watch the engine from the web process: all of it when the engine runs
    here (embedded), only that it answers when it runs as its own process.
    Call in the serving process (after gunicorn's fork), not at app creation.
    """
    settings: Settings = app.extensions["settings"]
    alerts: AlertDispatcher = app.extensions["alerts"]
    runtime = app.extensions["trading"]
    monitor: Callable[[Mapping[str, Any]], None]
    if settings.engine_mode == "external":
        if not alerts.enabled:
            return None
        monitor = ReachabilityMonitor(alerts)
    else:
        heartbeat = build_heartbeat(settings)
        if not alerts.enabled and heartbeat is None:
            return None
        monitor = EngineMonitor(alerts, heartbeat)

    def watch() -> None:
        while True:
            try:
                monitor(runtime.views())
            except Exception:
                logger.exception("Engine monitor failed")
            time.sleep(interval)

    thread = threading.Thread(target=watch, name="engine-monitor", daemon=True)
    thread.start()
    return thread
