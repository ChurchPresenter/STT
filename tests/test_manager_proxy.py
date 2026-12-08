"""stt/manager_proxy.py against a real Manager that has gone away."""

import multiprocessing
import threading

from stt import manager_proxy


class _PipeBusy(OSError):
    winerror = 231


def _error_from_a_dead_manager():
    manager = multiprocessing.Manager()
    shared = manager.dict()
    manager.shutdown()
    caught = []

    def read():  # a new thread has to connect, as each request thread does
        try:
            shared.get("running")
        except BaseException as e:
            caught.append(e)

    thread = threading.Thread(target=read)
    thread.start()
    thread.join(timeout=30)
    assert caught, "reading a shut-down Manager should fail"
    return caught[0]


def _raised(exc):
    try:
        raise exc
    except BaseException as e:
        return e


def test_a_dead_manager_is_expected_only_while_shutting_down():
    error = _error_from_a_dead_manager()
    assert isinstance(error, manager_proxy.PROXY_ERRORS)
    assert manager_proxy.from_proxy(error)
    assert manager_proxy.is_expected(error, shutting_down=True)
    assert not manager_proxy.is_expected(error, shutting_down=False)


def test_the_same_error_from_elsewhere_is_never_swallowed():
    error = _raised(FileNotFoundError(2, "No such file or directory"))
    assert not manager_proxy.from_proxy(error)
    assert not manager_proxy.is_expected(error, shutting_down=True)


def test_a_busy_pipe_is_not_the_manager_being_gone():
    assert manager_proxy.is_busy(_PipeBusy())
    assert isinstance(_PipeBusy(), manager_proxy.PROXY_ERRORS)
    assert not manager_proxy.is_busy(FileNotFoundError())
