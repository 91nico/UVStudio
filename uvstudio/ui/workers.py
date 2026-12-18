"""Hintergrund-Ausführung über QThreadPool."""
import traceback

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal


class _Signals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class Task(QRunnable):
    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()
        self.setAutoDelete(True)

    def run(self):
        try:
            res = self.fn(*self.args, **self.kwargs)
        except Exception as e:  # noqa: BLE001
            self.signals.failed.emit(f"{e}\n\n{traceback.format_exc()}")
        else:
            self.signals.finished.emit(res)


_tasks = set()


def run_async(fn, on_done, on_error, *args, **kwargs) -> Task:
    t = Task(fn, *args, **kwargs)
    _tasks.add(t.signals)

    def _done(r, s=t.signals):
        _tasks.discard(s)
        on_done(r)

    def _err(m, s=t.signals):
        _tasks.discard(s)
        on_error(m)

    t.signals.finished.connect(_done)
    t.signals.failed.connect(_err)
    QThreadPool.globalInstance().start(t)
    return t
