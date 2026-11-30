"""Fork safety of the native thread pool and process-local model state."""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
import warnings
from collections.abc import Callable

import numpy as np
import pytest

import hessboost
from conftest import regression
from hessboost import DMatrix, HessboostError
from hessboost.online import Exact, OnlineModel

pytestmark = [
    pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork is unavailable"),
    pytest.mark.skipif(
        sys.platform == "darwin", reason="forking with Metal and system frameworks loaded"
    ),
]

TIMEOUT = 60.0


def _fork(child: Callable[[], None]) -> int:
    """Forks, runs `child` in the child (exit 0 on success, 1 on an
    exception), and returns the child's pid."""
    with warnings.catch_warnings():
        # Python 3.12+ warns about forking a process with threads.
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 1
        try:
            child()
            code = 0
        finally:
            os._exit(code)
    return pid


def _wait(pid: int) -> int:
    """The child's exit code; kills it and fails after `TIMEOUT`."""
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return os.waitstatus_to_exitcode(status)
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    pytest.fail(f"the forked child hung for {TIMEOUT} s")


def test_forked_child_predicts_and_trains() -> None:
    x, y = regression(rows=4096)
    booster = hessboost.train({"max_depth": 4}, DMatrix(x, y), 10)
    expected = booster.predict(x)

    def child() -> None:
        np.testing.assert_array_equal(booster.predict(x), expected)
        hessboost.train({"max_depth": 4}, DMatrix(x, y), 3)

    assert _wait(_fork(child)) == 0
    # The parent's pool still works after the fork.
    np.testing.assert_array_equal(booster.predict(x), expected)


@pytest.mark.parametrize("updating", [False, True], ids=["idle", "updating"])
def test_forked_child_refuses_inherited_online_model(updating: bool) -> None:
    x, y = regression(rows=64)
    dtrain = DMatrix(x, y)
    params = {"max_depth": 2}
    mode = Exact()
    online = OnlineModel.train(params, dtrain, 2, mode)
    snapshot = online.model, online.data

    def child() -> None:
        recovery = "create a new online model in the forked child"
        for name in ("model", "data"):
            with pytest.raises(HessboostError, match=recovery):
                getattr(online, name)
        with pytest.raises(HessboostError, match=recovery):
            online.update(deletions=[0])
        assert online.num_row() == 64
        assert online.mode == mode

        if updating:
            fresh = OnlineModel.from_model(snapshot[0], params, snapshot[1], mode)
        else:
            fresh = OnlineModel.train(params, dtrain, 2, mode)
        fresh.update(deletions=[1])
        assert fresh.num_row() == fresh.data.num_row() == 63
        assert fresh.model.num_boosted_rounds() == 2

    if updating:
        inside, resume = threading.Event(), threading.Event()

        def callback(iteration: int) -> bool:
            if iteration == 0:
                # The update holds the state mutex until this callback returns.
                inside.set()
                assert resume.wait(2 * TIMEOUT)
            return False

        def update() -> None:
            online.update(deletions=[0], callback=callback)

        worker = threading.Thread(target=update, daemon=True)
        worker.start()
        try:
            assert inside.wait(TIMEOUT)
            assert _wait(_fork(child)) == 0
        finally:
            resume.set()
            worker.join(TIMEOUT)
        assert not worker.is_alive()
    else:
        assert _wait(_fork(child)) == 0
        online.update(deletions=[0])

    assert online.num_row() == online.data.num_row() == 63
    assert online.model.num_boosted_rounds() == 2
