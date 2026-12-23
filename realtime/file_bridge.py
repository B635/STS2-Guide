"""Local file bridge used by the read-only STS2 mod."""
from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple

from pydantic import ValidationError

from realtime.checkpoint import checkpoint_record_payload_matches
from realtime.processor import (
    RealtimeCompatibilityError,
    RealtimeEventProcessor,
)
from realtime.protocol import GameStateEvent


def default_exchange_dir() -> Path:
    configured = os.getenv("STS2_GUIDE_EXCHANGE_DIR")
    if configured:
        return Path(configured).expanduser()
    app_data = os.getenv("APPDATA")
    base = Path(app_data) if app_data else Path.home() / "AppData" / "Roaming"
    return base / "SlayTheSpire2" / "STS2Guide"


def default_input_path() -> Path:
    return default_exchange_dir() / "state-event.json"


def default_events_dir() -> Path:
    return default_exchange_dir() / "events"


def default_output_path() -> Path:
    return default_exchange_dir() / "advice-event.json"


def default_checkpoint_path() -> Path:
    configured = os.getenv("STS2_GUIDE_CHECKPOINT_FILE")
    if configured:
        return Path(configured).expanduser()
    return default_exchange_dir() / "active-run.json"


_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


def _is_transient_io_error(exc: OSError) -> bool:
    if isinstance(exc, PermissionError):
        return True
    return getattr(exc, "winerror", None) in (5, 32, 33)


def _retry_transient_io(
    operation,
    *,
    attempts: int = 5,
    base_delay: float = 0.02,
    timeout: float = 0.5,
):
    deadline = time.monotonic() + timeout
    last_exc: Optional[OSError] = None
    for attempt in range(attempts):
        try:
            return operation()
        except OSError as exc:
            if not _is_transient_io_error(exc):
                raise
            last_exc = exc
            if attempt + 1 >= attempts or time.monotonic() >= deadline:
                break
            time.sleep(base_delay * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _read_text_with_retry(path: Path) -> str:
    return _retry_transient_io(lambda: path.read_text(encoding="utf-8"))


def _unlink_with_retry(path: Path) -> None:
    _retry_transient_io(lambda: path.unlink(missing_ok=True))


def _atomic_write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    _retry_transient_io(
        lambda: temporary.write_text(serialized, encoding="utf-8"),
        attempts=5,
        base_delay=0.02,
        timeout=0.5,
    )
    # Bounded retry for transient PermissionError / sharing violations
    # (antivirus, reader holding the file).  Total wait <= ~0.75 s; persistent
    # failures after 5 attempts surface as a real error rather than hiding a
    # multi-instance problem.
    deadline = time.monotonic() + 1.0
    last_exc: Optional[OSError] = None
    for attempt in range(5):
        try:
            os.replace(temporary, path)
            return
        except OSError as exc:
            if not _is_transient_io_error(exc):
                raise
            last_exc = exc
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05 * (attempt + 1))
    if last_exc is not None:
        raise last_exc


class GameStateFileBridge:
    def __init__(
        self,
        processor: RealtimeEventProcessor,
        input_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
        events_dir: Optional[Path] = None,
    ):
        self.processor = processor
        self.input_path = Path(input_path or default_input_path())
        self.output_path = Path(output_path or default_output_path())
        self.events_dir = Path(
            events_dir
            if events_dir is not None
            else self.input_path.parent / "events"
        )
        self._last_fingerprint: Optional[Tuple[int, int]] = None

    def run_once(self) -> Optional[Dict]:
        event_path, queued = self._next_event_path()
        if event_path is None:
            return None

        # A mirror read is acknowledged only after its advice side effect
        # succeeds, just like a queued event. Capture before reading so a
        # concurrently replaced snapshot remains eligible for the next poll.
        fingerprint = None
        if not queued:
            stat = event_path.stat()
            fingerprint = (stat.st_mtime_ns, stat.st_size)
        raw: dict = {}
        try:
            raw = json.loads(_read_text_with_retry(event_path))
            event = GameStateEvent.model_validate(raw)
            if not queued:
                event = self._prefer_committed_snapshot(event)
            result = self.processor.process(event)
        except RealtimeCompatibilityError as exc:
            result = {
                "event_id": raw.get("event_id"),
                "event_type": raw.get("event_type"),
                "status": "unsupported",
                "duplicate": False,
                "state_id": None,
                "run_id": raw.get("run_id"),
                "decision_id": raw.get("decision_id"),
                "advice": None,
                "recommendation": None,
                "compatibility_issues": list(exc.reason_codes),
                "advice_disposition": {
                    "action": "clear_all",
                    "run_id": raw.get("run_id"),
                    "decision_id": raw.get("decision_id"),
                },
                "message": str(exc),
                "received_at": datetime.now(timezone.utc).isoformat(),
            }
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            production_gate = (
                self.processor.compatibility_manifest is not None
            )
            result = {
                "event_id": raw.get("event_id"),
                "event_type": raw.get("event_type"),
                "status": (
                    "unsupported" if production_gate else "invalid"
                ),
                "duplicate": False,
                "state_id": None,
                "run_id": raw.get("run_id"),
                "decision_id": raw.get("decision_id"),
                "advice": None,
                "recommendation": None,
                "compatibility_issues": (
                    ["invalid_production_event"]
                    if production_gate
                    else []
                ),
                "advice_disposition": {
                    "action": (
                        "clear_all" if production_gate else "preserve"
                    ),
                    "run_id": raw.get("run_id"),
                    "decision_id": raw.get("decision_id"),
                },
                "message": str(exc),
                "received_at": datetime.now(timezone.utc).isoformat(),
            }
        # Processing may already have advanced the active-run checkpoint.
        # Keep a queued event until its advice side effect also succeeds: a
        # retry then receives the checkpoint replay result and safely repeats
        # the idempotent publish/owner-checked clear before acknowledging it.
        self._apply_advice_disposition(
            result,
            protected_event_path=(event_path if queued else None),
        )
        if queued:
            self._acknowledge_event(event_path)
            if (
                (result.get("advice_disposition") or {}).get("action")
                == "clear_run"
            ):
                try:
                    self.events_dir.rmdir()
                except OSError:
                    pass
        else:
            self._last_fingerprint = fingerprint
        return result

    def _prefer_committed_snapshot(self, mirror: GameStateEvent) -> GameStateEvent:
        # The Mod commits the spool before its best-effort mirror. A drained
        # spool may therefore have left a newer successfully processed snapshot
        # in the checkpoint. Replay that snapshot through process(), not its
        # cached advice directly. Equal IDs/revisions still take the normal
        # collision path; an actually newer run still takes the takeover path.
        store = self.processor.checkpoint
        checkpoint = store.load() if store is not None else None
        latest = checkpoint.get("latest_event") if checkpoint else None
        if not checkpoint or not checkpoint_record_payload_matches(latest):
            return mirror
        payload = latest["payload"]
        if (payload.get("run_id") != checkpoint.get("run_id")
                or payload.get("sequence") != checkpoint.get("last_sequence")):
            return mirror
        same_run = mirror.run_id == checkpoint["run_id"]
        committed = GameStateEvent.model_validate(payload)
        if same_run:
            older = mirror.sequence < committed.sequence
        else:
            # Failure to qualify as a new-run start is not proof of age.
            # Never resurrect an old run after rejecting a newer malformed start.
            older = (mirror.emitted_at.tzinfo is not None
                     and committed.emitted_at.tzinfo is not None
                     and mirror.emitted_at < committed.emitted_at)
        return committed if older else mirror

    def _apply_advice_disposition(
        self,
        result: dict,
        *,
        protected_event_path: Path | None = None,
    ) -> None:
        disposition = result.get("advice_disposition") or {}
        action = disposition.get("action", "preserve")
        owner_run_id = disposition.get("run_id")
        owner_decision_id = disposition.get("decision_id")
        if action == "preserve":
            return
        if action == "publish":
            recommendation = result.get("recommendation") or {}
            if (
                not owner_run_id
                or not owner_decision_id
                or result.get("run_id") != owner_run_id
                or result.get("decision_id") != owner_decision_id
                or recommendation.get("decision_id") != owner_decision_id
            ):
                raise ValueError("advice publish owner does not match result")
            _atomic_write_json(self.output_path, result)
            return
        if action == "clear":
            if owner_run_id and owner_decision_id:
                self._clear_advice_if_owned(
                    owner_run_id,
                    owner_decision_id,
                )
            return
        if action == "clear_run":
            if owner_run_id:
                self._clear_run_artifacts(
                    owner_run_id,
                    protected_event_path=protected_event_path,
                )
            return
        if action == "clear_all":
            self._clear_advice_file()
            return
        raise ValueError(f"Unknown advice disposition: {action}")

    def _visible_advice_owner(self) -> tuple[str, str] | None:
        if not self.output_path.exists():
            return None
        try:
            visible = json.loads(_read_text_with_retry(self.output_path))
        except (OSError, json.JSONDecodeError):
            return None
        visible_decision_id = (
            visible.get("decision_id")
            or visible.get("recommendation", {}).get("decision_id")
        )
        visible_run_id = visible.get("run_id")
        if not visible_run_id or not visible_decision_id:
            return None
        return str(visible_run_id), str(visible_decision_id)

    def _clear_advice_if_owned(
        self,
        run_id: str,
        decision_id: str,
    ) -> None:
        if self._visible_advice_owner() == (run_id, decision_id):
            self._clear_advice_file()

    def _next_event_path(self) -> tuple[Optional[Path], bool]:
        if self.events_dir.exists():
            queued = self._ordered_spool_paths(
                list(self.events_dir.glob("*.json"))
            )
            if queued:
                return queued[0], True

        # The spool is a notification queue, not the sole recovery source.
        # Once drained, replay the complete snapshot through the same schema,
        # compatibility and checkpoint/lifecycle validation as queued events.
        if not self.input_path.exists():
            return None, False
        stat = self.input_path.stat()
        fingerprint = (stat.st_mtime_ns, stat.st_size)
        if fingerprint == self._last_fingerprint:
            return None, False
        return self.input_path, False

    @staticmethod
    def _parse_emitted_us(raw: dict) -> int:
        emitted_text = str(raw["emitted_at"])
        if emitted_text.endswith("Z"):
            emitted_text = f"{emitted_text[:-1]}+00:00"
        emitted_at = datetime.fromisoformat(emitted_text)
        if emitted_at.tzinfo is None:
            raise ValueError("naive emitted_at")
        delta = emitted_at.astimezone(timezone.utc) - _UTC_EPOCH
        return (
            (delta.days * 86_400 + delta.seconds) * 1_000_000
            + delta.microseconds
        )

    @classmethod
    def _ordered_spool_paths(cls, paths: list[Path]) -> list[Path]:
        """Order distinct runs chronologically while preserving (run_id, sequence).

        Within one run, sequence numbers are the authoritative causal order:
        wall-clock NTP step-backs or float64 timestamp quantization must never
        reorder sequence N+1 ahead of sequence N.
        """
        if not paths:
            return []
        entries: list[tuple[Path, str | None, int | None, int, int]] = []
        run_anchors: dict[str, tuple[int, int]] = {}
        for path in paths:
            try:
                mtime_ns = path.stat().st_mtime_ns
            except OSError:
                mtime_ns = 0
            fallback_us = mtime_ns // 1_000
            run_id: str | None = None
            sequence: int | None = None
            emitted_us = fallback_us
            try:
                raw = json.loads(_read_text_with_retry(path))
                if isinstance(raw, dict):
                    raw_run_id = raw.get("run_id")
                    raw_sequence = raw.get("sequence")
                    if (
                        isinstance(raw_run_id, str)
                        and raw_run_id.strip()
                        and isinstance(raw_sequence, int)
                        and not isinstance(raw_sequence, bool)
                    ):
                        run_id = raw_run_id
                        sequence = raw_sequence
                    emitted_us = cls._parse_emitted_us(raw)
            except (KeyError, OSError, ValueError, json.JSONDecodeError):
                pass
            entries.append((path, run_id, sequence, emitted_us, mtime_ns))
            if run_id is not None and sequence is not None:
                candidate_anchor = (sequence, emitted_us)
                current_anchor = run_anchors.get(run_id)
                if current_anchor is None or candidate_anchor < current_anchor:
                    run_anchors[run_id] = candidate_anchor

        def sort_key(
            item: tuple[Path, str | None, int | None, int, int],
        ) -> tuple[int, str, int, int, int, int, str]:
            path, run_id, sequence, emitted_us, mtime_ns = item
            if run_id is not None and sequence is not None:
                anchor_us = run_anchors[run_id][1]
                return (
                    anchor_us,
                    run_id,
                    0,
                    sequence,
                    emitted_us,
                    mtime_ns,
                    path.name,
                )
            return (
                emitted_us,
                "",
                1,
                0,
                emitted_us,
                mtime_ns,
                path.name,
            )

        entries.sort(key=sort_key)
        return [entry[0] for entry in entries]

    @classmethod
    def _event_order_key(cls, path: Path) -> tuple[int, str, int, int, str]:
        """Single-path fallback order key using exact integer microseconds."""
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        fallback_us = mtime_ns // 1_000
        try:
            raw = json.loads(_read_text_with_retry(path))
            emitted_us = cls._parse_emitted_us(raw)
            run_id = str(raw.get("run_id") or "")
            raw_seq = raw.get("sequence")
            sequence = (
                raw_seq
                if isinstance(raw_seq, int) and not isinstance(raw_seq, bool)
                else 0
            )
            return emitted_us, run_id, sequence, mtime_ns, path.name
        except (KeyError, OSError, ValueError, json.JSONDecodeError):
            return fallback_us, "", 0, mtime_ns, path.name

    @staticmethod
    def _acknowledge_event(event_path: Path) -> None:
        _unlink_with_retry(event_path)

    @staticmethod
    def _artifact_run_id(path: Path) -> str | None:
        try:
            payload = json.loads(_read_text_with_retry(path))
        except (OSError, json.JSONDecodeError):
            return None
        run_id = payload.get("run_id")
        return str(run_id) if run_id else None

    def _clear_run_artifacts(
        self,
        run_id: str,
        *,
        protected_event_path: Path | None = None,
    ) -> None:
        visible_owner = self._visible_advice_owner()
        if visible_owner is not None and visible_owner[0] == run_id:
            self._clear_advice_file()
        if (
            self.input_path.exists()
            and self._artifact_run_id(self.input_path) == run_id
        ):
            _unlink_with_retry(self.input_path)
        if self.events_dir.exists():
            for path in self.events_dir.glob("*.json"):
                if (
                    protected_event_path is not None
                    and path == protected_event_path
                ):
                    continue
                if self._artifact_run_id(path) == run_id:
                    _unlink_with_retry(path)
            try:
                self.events_dir.rmdir()
            except OSError:
                pass

    def _clear_advice_file(self) -> None:
        _unlink_with_retry(self.output_path)
        _unlink_with_retry(
            self.output_path.with_name(f"{self.output_path.name}.tmp")
        )

    def run_forever(
        self,
        poll_interval: float = 0.25,
        stop_event: threading.Event | None = None,
        on_poll: Callable[[], None] | None = None,
    ) -> None:
        stop = stop_event or threading.Event()
        while not stop.is_set():
            if on_poll is not None:
                on_poll()
            self.run_once()
            stop.wait(max(0.05, poll_interval))
