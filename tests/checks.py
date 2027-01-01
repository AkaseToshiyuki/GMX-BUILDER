"""Run independent assertions against one observation, retaining every failure."""

from collections.abc import Callable


def assert_all(*checks: Callable[[], None]) -> None:
    failures = []
    for check in checks:
        try:
            check()
        except AssertionError as failure:
            failure.add_note(check.__name__)
            failures.append(failure)
    if failures:
        raise ExceptionGroup("Failed checks", failures)
