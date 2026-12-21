"""Runtime-independent background execution for personalization updates."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from queue import Full, Queue
from threading import Event, RLock, Thread
from typing import Any, Callable

from common.config import AvatarConfig
from emulation.core.stages.personalization import PersonalizationStage


@dataclass
class _TrainingWindow:
    """The newest prepared inputs shared by producer and trainer threads."""

    size: int
    frames: deque[Any] = field(init=False)
    motions: deque[dict[str, Any]] = field(init=False)
    generation: int = -1
    lock: RLock = field(default_factory=RLock)
    updated: Event = field(default_factory=Event)

    def __post_init__(self) -> None:
        self.frames = deque(maxlen=self.size)
        self.motions = deque(maxlen=self.size)


@dataclass
class _BackgroundWorkers:
    """Latest-only input handoff and lifecycle for one personalization owner."""

    inputs: Queue[tuple[int, int, bytes, dict[str, Any]] | None] = field(
        default_factory=lambda: Queue(maxsize=1)
    )
    lock: RLock = field(default_factory=RLock)
    stopped: Event = field(default_factory=Event)
    active: Event = field(default_factory=Event)
    generation: int = 0
    producer: Thread | None = None
    trainer: Thread | None = None

    def put_latest(self, item: tuple[int, int, bytes, dict[str, Any]] | None) -> None:
        with self.lock:
            try:
                self.inputs.put_nowait(item)
            except Full:
                self.inputs.get_nowait()
                self.inputs.put_nowait(item)


class PersonalizationExecutor:
    """Prepare newest inputs and train a sliding window without blocking callers."""

    def __init__(
        self,
        client_id: str,
        cfg: AvatarConfig | None = None,
        device: str = "cuda",
        stage: PersonalizationStage | None = None,
        on_training_completed: Callable[[int], None] | None = None,
    ) -> None:
        self.stage = stage or PersonalizationStage(client_id, cfg, device)
        self._window = _TrainingWindow(self.stage.cfg.personalization.window_size)
        self._workers = _BackgroundWorkers()
        self._avatar_lock = RLock()
        self._on_training_completed = on_training_completed
        self._workers.active.set()
        self._workers.producer = Thread(target=self._run_producer, daemon=True)
        self._workers.trainer = Thread(target=self._run_trainer, daemon=True)
        self._workers.producer.start()
        self._workers.trainer.start()

    @property
    def training_iteration(self) -> int:
        return self.stage.training_iteration

    def process(
        self,
        frame_idx: int,
        image_bytes: bytes,
        motion: dict[str, Any],
    ) -> dict[str, object]:
        """Keep only the newest unprepared input and return immediately."""
        if not self.stage.training_ready:
            return {"status": "not_ready", "training_iteration": self.training_iteration}
        with self._workers.lock:
            if not self._workers.active.is_set():
                return {"status": "inactive", "training_iteration": self.training_iteration}
            generation = self._workers.generation
        self._workers.put_latest((generation, frame_idx, image_bytes, motion))
        return {"status": "queued", "training_iteration": self.training_iteration}

    def export_avatar_state(self, include_personalization_state: bool = False) -> bytes:
        with self._avatar_lock:
            return self.stage.export_avatar_state(include_personalization_state)

    def import_personalization_state(self, avatar_state_bytes: bytes) -> None:
        with self._avatar_lock:
            self.stage.import_personalization_state(avatar_state_bytes)
            with self._workers.lock:
                self._workers.active.set()

    def deactivate(self) -> None:
        """Stop accepting or training inputs while retaining loaded resources."""
        with self._avatar_lock:
            with self._workers.lock:
                self._workers.active.clear()
                self._workers.generation += 1
        with self._window.lock:
            self._window.frames.clear()
            self._window.motions.clear()
            self._window.generation = -1
            self._window.updated.clear()

    def close(self) -> None:
        """Stop both background threads before their worker process exits."""
        if self._workers.stopped.is_set():
            return
        self._workers.stopped.set()
        self._window.updated.set()
        self._workers.put_latest(None)
        if self._workers.producer is not None:
            self._workers.producer.join(timeout=5)
        if self._workers.trainer is not None:
            self._workers.trainer.join(timeout=5)

    def _run_producer(self) -> None:
        while True:
            item = self._workers.inputs.get()
            if item is None:
                return
            generation, frame_idx, image_bytes, motion = item
            if not self._is_active_generation(generation):
                continue
            frame, motion = self.stage.prepare_input(frame_idx, image_bytes, motion)
            with self._window.lock:
                if not self._is_active_generation(generation):
                    continue
                if self._window.generation != generation:
                    self._window.frames.clear()
                    self._window.motions.clear()
                    self._window.generation = generation
                self._window.frames.append(frame)
                self._window.motions.append(motion)
            self._window.updated.set()

    def _run_trainer(self) -> None:
        while True:
            self._window.updated.wait()
            if self._workers.stopped.is_set():
                return
            with self._window.lock:
                if len(self._window.frames) < self._window.size:
                    self._window.updated.clear()
                    continue
                frames = tuple(self._window.frames)
                motions = tuple(self._window.motions)
                generation = self._window.generation
                self._window.updated.clear()
            with self._avatar_lock:
                if not self._is_active_generation(generation):
                    continue
                self.stage.train_window(frames, motions)
            if self._on_training_completed is not None:
                self._on_training_completed(self.training_iteration)

    def _is_active_generation(self, generation: int) -> bool:
        with self._workers.lock:
            return self._workers.active.is_set() and self._workers.generation == generation
