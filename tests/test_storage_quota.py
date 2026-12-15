# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

import crucible.common.storage_quota as storage_quota_module
from crucible.common.storage_quota import (
    DirectoryGrowthQuota,
    KernelQuotaBackend,
    KernelQuotaLease,
    StorageQuotaSettlementReceipt,
    StorageQuotaBackendUnavailable,
    StorageQuotaCleanupError,
    StorageQuotaExceeded,
)


_TOKEN = "a" * 43


@pytest.fixture(autouse=True)
def _without_operator_quota_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests independent of a host-installed quota helper."""

    monkeypatch.delenv("CRUCIBLE_QUOTA_HELPER", raising=False)


def test_growth_quota_allows_preexisting_baseline_and_small_growth(
    tmp_path: Path,
) -> None:
    (tmp_path / "baseline.bin").write_bytes(b"x" * 8192)

    with DirectoryGrowthQuota(
        (tmp_path,), limit_bytes=1024 * 1024, poll_seconds=0.01,
    ) as quota:
        (tmp_path / "small.bin").write_bytes(b"ok")

    assert not quota.exceeded


def test_growth_quota_trips_callback_and_raises_on_exit(tmp_path: Path) -> None:
    callbacks: list[str] = []

    with pytest.raises(StorageQuotaExceeded, match="exceeded cap"):
        with DirectoryGrowthQuota(
            (tmp_path,),
            limit_bytes=512,
            poll_seconds=0.01,
            on_exceeded=lambda: callbacks.append("kill"),
        ):
            # Filesystems allocate at least one block, so this exceeds even
            # when the apparent payload is small.
            (tmp_path / "large.bin").write_bytes(b"x" * 8192)

    assert callbacks == ["kill"]


def test_growth_quota_deduplicates_nested_roots(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()

    quota = DirectoryGrowthQuota(
        (tmp_path, nested), limit_bytes=1024, poll_seconds=0.01,
    )

    assert quota.paths == (tmp_path.resolve(),)


def test_growth_quota_reserves_and_releases_kernel_backend(tmp_path: Path) -> None:
    calls: list[tuple] = []
    guarded = tmp_path / "guarded"
    guarded.mkdir()

    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            calls.append(("reconcile",))

        def reserve(self, paths, *, limit_bytes):
            calls.append(("reserve", paths, limit_bytes))
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            calls.append(("release", lease.token))

        def retire(self, lease):
            assert not guarded.exists()
            calls.append(("retire", lease.token))

    with DirectoryGrowthQuota(
        (guarded,),
        limit_bytes=1024,
        poll_seconds=0.01,
        kernel_backend=_Backend(),
        require_kernel=True,
    ) as quota:
        with pytest.raises(
            StorageQuotaCleanupError,
            match="unproven initial release",
        ):
            quota.retire_kernel_lease()
        assert not any(call[0] == "retire" for call in calls)
    guarded.rmdir()
    settlement = quota.retire_kernel_lease()
    assert settlement is not None
    assert settlement == StorageQuotaSettlementReceipt.from_payload(
        settlement.to_payload()
    )
    assert settlement.close.kernel_release_proven is True
    assert settlement.close.require_kernel is True
    assert settlement.close.enforcement_outcome == "within_limit"
    assert settlement.close.paths == (str(guarded.resolve()),)
    assert _TOKEN not in json.dumps(settlement.to_payload())
    repeated = quota.retire_kernel_lease()
    assert repeated is not None
    assert repeated.fingerprint == settlement.fingerprint

    assert calls[0] == ("reconcile",)
    assert calls[1][0] == "reserve"
    assert calls[-3:] == [
        ("release", _TOKEN),
        ("retire", _TOKEN),
        ("retire", _TOKEN),
    ]


def test_growth_quota_distinguishes_kernel_release_failure_from_exceeded(
    tmp_path: Path,
) -> None:
    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            pass

        def reserve(self, paths, *, limit_bytes):
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            raise RuntimeError("helper unavailable during release")

        def retire(self, lease):
            pytest.fail("retirement cannot follow a failed release")

    quota = DirectoryGrowthQuota(
        (tmp_path,),
        limit_bytes=1024,
        poll_seconds=0.01,
        kernel_backend=_Backend(),
        require_kernel=True,
    )
    with pytest.raises(
        StorageQuotaCleanupError,
        match="helper unavailable during release",
    ) as caught:
        with quota:
            pass

    assert type(caught.value) is StorageQuotaCleanupError
    assert quota._close_phase is None  # noqa: SLF001 - no hidden proof retained


def test_post_workspace_retirement_failure_remains_fail_closed(
    tmp_path: Path,
) -> None:
    guarded = tmp_path / "guarded"
    guarded.mkdir()

    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            pass

        def reserve(self, paths, *, limit_bytes):
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            pass

        def retire(self, lease):
            raise RuntimeError("helper unavailable after workspace cleanup")

    with DirectoryGrowthQuota(
        (guarded,),
        limit_bytes=1024,
        poll_seconds=0.01,
        kernel_backend=_Backend(),
        require_kernel=True,
    ) as quota:
        pass
    guarded.rmdir()

    with pytest.raises(
        StorageQuotaCleanupError,
        match="helper unavailable after workspace cleanup",
    ):
        quota.retire_kernel_lease()


def test_exceeded_quota_retains_cleanup_evidence_after_retirement(
    tmp_path: Path,
) -> None:
    guarded = tmp_path / "guarded"
    guarded.mkdir()

    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            pass

        def reserve(self, paths, *, limit_bytes):
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            pass

        def retire(self, lease):
            assert not guarded.exists()

    quota = DirectoryGrowthQuota(
        (guarded,),
        limit_bytes=512,
        poll_seconds=60,
        kernel_backend=_Backend(),
        require_kernel=True,
    )
    with pytest.raises(StorageQuotaExceeded, match="exceeded cap"):
        with quota:
            (guarded / "large.bin").write_bytes(b"x" * 8192)
    (guarded / "large.bin").unlink()
    guarded.rmdir()

    settlement = quota.retire_kernel_lease()
    assert settlement is not None
    assert settlement.close.enforcement_outcome == "exceeded"


def test_scan_failure_retains_cleanup_evidence_after_retirement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crucible.common.storage_quota as quota_module

    guarded = tmp_path / "guarded"
    guarded.mkdir()

    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            pass

        def reserve(self, paths, *, limit_bytes):
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            pass

        def retire(self, lease):
            assert not guarded.exists()

    real_allocated = quota_module._allocated_bytes
    samples = 0

    def fail_final_sample(paths):
        nonlocal samples
        samples += 1
        if samples == 1:
            return real_allocated(paths)
        raise OSError("injected final scan failure")

    monkeypatch.setattr(quota_module, "_allocated_bytes", fail_final_sample)
    quota = DirectoryGrowthQuota(
        (guarded,),
        limit_bytes=1024,
        poll_seconds=60,
        kernel_backend=_Backend(),
        require_kernel=True,
    )
    quota.__enter__()
    with pytest.raises(StorageQuotaExceeded, match="scan failed closed"):
        quota.__exit__(None, None, None)
    guarded.rmdir()

    settlement = quota.retire_kernel_lease()
    assert settlement is not None
    assert settlement.close.enforcement_outcome == "scan_failed"


def test_storage_quota_settlement_parser_rejects_nonterminal_projection(
    tmp_path: Path,
) -> None:
    guarded = tmp_path / "guarded"
    guarded.mkdir()

    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            pass

        def reserve(self, paths, *, limit_bytes):
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            pass

        def retire(self, lease):
            pass

    with DirectoryGrowthQuota(
        (guarded,),
        limit_bytes=1024,
        poll_seconds=0.01,
        kernel_backend=_Backend(),
        require_kernel=True,
    ) as quota:
        pass
    guarded.rmdir()
    settlement = quota.retire_kernel_lease()
    assert settlement is not None
    payload = settlement.to_payload()
    close = payload["close"]
    assert type(close) is dict
    close["monitor_stopped"] = False
    with pytest.raises(ValueError, match="lacks sampling shutdown proof"):
        StorageQuotaSettlementReceipt.from_payload(payload)


def test_storage_quota_refuses_receipt_when_monitor_did_not_join(
    tmp_path: Path,
) -> None:
    quota = DirectoryGrowthQuota(
        (tmp_path,), limit_bytes=1024, poll_seconds=0.01,
    )
    quota.__enter__()
    real_thread = quota._thread  # noqa: SLF001 - deterministic failure injection
    assert real_thread is not None
    quota._stop.set()  # noqa: SLF001 - retire the real test monitor first
    real_thread.join(timeout=2)
    assert not real_thread.is_alive()

    class _StuckMonitor:
        def join(self, timeout):
            assert timeout == 2.0

        def is_alive(self):
            return True

    quota._thread = _StuckMonitor()  # type: ignore[assignment]  # noqa: SLF001

    with pytest.raises(StorageQuotaCleanupError, match="monitor did not stop"):
        quota.__exit__(None, None, None)
    assert quota._close_phase is None  # noqa: SLF001 - no hidden proof retained


def test_storage_quota_refuses_receipt_after_unexpected_monitor_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crucible.common.storage_quota as quota_module

    guarded = tmp_path / "guarded"
    guarded.mkdir()

    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            pass

        def reserve(self, paths, *, limit_bytes):
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            pass

        def retire(self, lease):
            pytest.fail("retirement cannot follow monitor failure")

    baseline_sampled = threading.Event()
    fail_monitor = threading.Event()
    real_allocated = quota_module._allocated_bytes

    def fail_background_sample(paths, should_stop=None):
        if threading.current_thread().name == "crucible-storage-quota":
            baseline_sampled.set()
            assert fail_monitor.wait(timeout=2)
            raise RuntimeError("injected unexpected monitor failure")
        return real_allocated(paths)

    monkeypatch.setattr(quota_module, "_allocated_bytes", fail_background_sample)
    quota = DirectoryGrowthQuota(
        (guarded,),
        limit_bytes=1024,
        poll_seconds=0.01,
        kernel_backend=_Backend(),
        require_kernel=True,
    )
    quota.__enter__()
    assert baseline_sampled.wait(timeout=2)
    fail_monitor.set()

    with pytest.raises(
        StorageQuotaCleanupError,
        match="unexpected monitor failure",
    ):
        quota.__exit__(None, None, None)

    assert quota._close_phase is None  # noqa: SLF001 - no hidden proof retained


def test_monitor_join_failure_still_attempts_release_and_preserves_both(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            pass

        def reserve(self, paths, *, limit_bytes):
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            calls.append("release")
            raise RuntimeError("injected release failure")

        def retire(self, lease):
            pytest.fail("retirement cannot follow an unsettled close")

    quota = DirectoryGrowthQuota(
        (tmp_path,),
        limit_bytes=1024,
        poll_seconds=0.01,
        kernel_backend=_Backend(),
        require_kernel=True,
    )
    quota.__enter__()
    real_thread = quota._thread  # noqa: SLF001 - deterministic failure injection
    assert real_thread is not None
    quota._stop.set()  # noqa: SLF001 - retire the real test monitor first
    real_thread.join(timeout=2)

    class _FailedJoin:
        def join(self, timeout):
            raise RuntimeError("injected monitor join failure")

        def is_alive(self):
            pytest.fail("join failure has no liveness proof")

    quota._thread = _FailedJoin()  # type: ignore[assignment]  # noqa: SLF001

    with pytest.raises(
        StorageQuotaCleanupError,
        match="injected monitor join failure",
    ) as caught:
        quota.__exit__(None, None, None)

    assert calls == ["release"]
    assert any("release also failed" in note for note in caught.value.__notes__)
    assert quota._close_phase is None  # noqa: SLF001 - no hidden proof retained


def test_retirement_rechecks_backend_binding_after_helper_proof(
    tmp_path: Path,
) -> None:
    guarded = tmp_path / "guarded"
    guarded.mkdir()

    class _Backend:
        command = ("quota-helper",)

        def reconcile(self):
            pass

        def reserve(self, paths, *, limit_bytes):
            return KernelQuotaLease(_TOKEN)

        def release(self, lease):
            pass

        def retire(self, lease):
            self.command = ("substituted-helper",)

    with DirectoryGrowthQuota(
        (guarded,),
        limit_bytes=1024,
        poll_seconds=0.01,
        kernel_backend=_Backend(),
        require_kernel=True,
    ) as quota:
        pass
    guarded.rmdir()

    with pytest.raises(StorageQuotaCleanupError, match="changed during proof"):
        quota.retire_kernel_lease()


def test_kernel_quota_helper_protocol_is_exact_owner_and_recoverable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crucible.common.storage_quota as quota_module

    calls: list[list[str]] = []

    def run(args, **kwargs):
        calls.append(list(args))
        # Leading '-' is valid in an opaque URL-safe token and must not be
        # mistaken for another CLI option during release.
        stdout = (b"-" + b"a" * 42 + b"\n") if "reserve" in args else b""
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr=b"")

    monkeypatch.setattr(quota_module, "run_process_tree", run)
    backend = KernelQuotaBackend(("quota-helper",))

    backend.reconcile()
    lease = backend.reserve((tmp_path,), limit_bytes=4096)
    backend.release(lease)
    backend.retire(lease)

    assert calls[0] == [
        "quota-helper", "reconcile", "--owner-host", socket.gethostname(),
    ]
    reserve = calls[1]
    assert reserve[:2] == ["quota-helper", "reserve"]
    assert reserve[reserve.index("--owner-host") + 1] == socket.gethostname()
    assert reserve[reserve.index("--owner-pid") + 1] == str(os.getpid())
    assert int(reserve[reserve.index("--owner-start-token") + 1]) > 0
    assert reserve[-2:] == ["--path", str(tmp_path)]
    token = "-" + "a" * 42
    assert calls[2] == [
        "quota-helper", "release", f"--token={token}",
    ]
    assert calls[3] == [
        "quota-helper", "retire", f"--token={token}",
    ]


def test_kernel_quota_helper_release_failure_has_cleanup_error_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crucible.common.storage_quota as quota_module

    def run(args, **kwargs):
        return subprocess.CompletedProcess(
            args, 2, stdout=b"", stderr=b"release rejected",
        )

    monkeypatch.setattr(quota_module, "run_process_tree", run)

    with pytest.raises(
        StorageQuotaCleanupError,
        match="release rejected",
    ):
        KernelQuotaBackend(("quota-helper",)).release(
            KernelQuotaLease(_TOKEN)
        )


@pytest.mark.parametrize(
    ("operation", "stdout", "stderr", "error_type"),
    (
        ("reconcile", b"unexpected\n", b"", StorageQuotaBackendUnavailable),
        ("reconcile", b"", b"warning\n", StorageQuotaBackendUnavailable),
        ("release", b"unexpected\n", b"", StorageQuotaCleanupError),
        ("release", b"", b"warning\n", StorageQuotaCleanupError),
    ),
)
def test_kernel_quota_silent_operations_reject_noisy_success(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    stdout: bytes,
    stderr: bytes,
    error_type: type[Exception],
) -> None:
    import crucible.common.storage_quota as quota_module

    def run(args, **kwargs):
        return subprocess.CompletedProcess(
            args, 0, stdout=stdout, stderr=stderr,
        )

    monkeypatch.setattr(quota_module, "run_process_tree", run)
    backend = KernelQuotaBackend(("quota-helper",))

    with pytest.raises(error_type, match="unexpected output"):
        if operation == "reconcile":
            backend.reconcile()
        else:
            backend.release(KernelQuotaLease(_TOKEN))


@pytest.mark.parametrize(
    ("stdout", "stderr"),
    (
        (b"", b""),
        (b"a" * 43, b""),
        (b"a" * 42 + b"\n", b""),
        (b"a" * 43 + b"\nextra\n", b""),
        (b"\xff" * 43 + b"\n", b""),
        (b"a" * 43 + b"\n", b"warning\n"),
    ),
)
def test_kernel_quota_reserve_rejects_noncanonical_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout: bytes,
    stderr: bytes,
) -> None:
    import crucible.common.storage_quota as quota_module

    def run(args, **kwargs):
        return subprocess.CompletedProcess(
            args, 0, stdout=stdout, stderr=stderr,
        )

    monkeypatch.setattr(quota_module, "run_process_tree", run)

    with pytest.raises(StorageQuotaBackendUnavailable):
        KernelQuotaBackend(("quota-helper",)).reserve(
            (tmp_path,), limit_bytes=4096,
        )


def test_kernel_quota_helper_retirement_failure_has_cleanup_error_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crucible.common.storage_quota as quota_module

    def run(args, **kwargs):
        return subprocess.CompletedProcess(
            args, 2, stdout=b"", stderr=b"retirement not yet proven",
        )

    monkeypatch.setattr(quota_module, "run_process_tree", run)

    with pytest.raises(
        StorageQuotaCleanupError,
        match="retirement not yet proven",
    ):
        KernelQuotaBackend(("quota-helper",)).retire(
            KernelQuotaLease(_TOKEN)
        )


@pytest.mark.parametrize(
    ("stdout", "stderr"),
    ((b"unexpected\n", b""), (b"", b"warning\n")),
)
def test_kernel_quota_retirement_rejects_noisy_success(
    monkeypatch: pytest.MonkeyPatch,
    stdout: bytes,
    stderr: bytes,
) -> None:
    import crucible.common.storage_quota as quota_module

    def run(args, **kwargs):
        return subprocess.CompletedProcess(
            args, 0, stdout=stdout, stderr=stderr,
        )

    monkeypatch.setattr(quota_module, "run_process_tree", run)

    with pytest.raises(StorageQuotaCleanupError, match="unexpected output"):
        KernelQuotaBackend(("quota-helper",)).retire(
            KernelQuotaLease(_TOKEN)
        )


def test_growth_quota_fails_when_kernel_is_required_without_helper(
    tmp_path: Path, monkeypatch,
) -> None:
    monkeypatch.delenv("CRUCIBLE_QUOTA_HELPER", raising=False)
    with pytest.raises(StorageQuotaBackendUnavailable, match="required"):
        DirectoryGrowthQuota(
            (tmp_path,), limit_bytes=1024, require_kernel=True,
        )


def _helper_taking(seconds: float, calls: list[tuple[list[str], dict]]):
    """Fake process runner: a helper that needs ``seconds`` of fake time.

    No real time passes. The fake honours the caller's bound exactly as
    ``run_process_tree`` does: past the bound it raises ``TimeoutExpired``.
    """

    def run(args, **kwargs):
        calls.append((list(args), dict(kwargs)))
        timeout = kwargs["timeout"]
        if "reserve" in args and seconds > timeout:
            raise subprocess.TimeoutExpired(list(args), timeout)
        stdout = (_TOKEN.encode("ascii") + b"\n") if "reserve" in args else b""
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr=b"")

    return run


def test_kernel_quota_reserve_bound_admits_a_helper_slower_than_thirty_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crucible.common.storage_quota as quota_module

    calls: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(quota_module, "run_process_tree", _helper_taking(45.0, calls))

    lease = KernelQuotaBackend(("quota-helper",)).reserve(
        (tmp_path,), limit_bytes=4096,
    )

    assert lease == KernelQuotaLease(_TOKEN)
    assert calls[0][1] == {"timeout": 600}


def test_kernel_quota_reserve_bound_stays_finite_with_its_typed_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crucible.common.storage_quota as quota_module

    assert quota_module.KERNEL_QUOTA_RESERVE_TIMEOUT_SECONDS == 600
    calls: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(quota_module, "run_process_tree", _helper_taking(601.0, calls))

    with pytest.raises(
        StorageQuotaBackendUnavailable,
        match="failed to start: .*timed out after 600 seconds",
    ) as raised:
        KernelQuotaBackend(("quota-helper",)).reserve(
            (tmp_path,), limit_bytes=4096,
        )

    assert type(raised.value) is StorageQuotaBackendUnavailable
    assert len(calls) == 1


def test_kernel_quota_helper_calls_differ_only_in_the_reserve_bound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import crucible.common.storage_quota as quota_module

    calls: list[tuple[list[str], dict]] = []
    monkeypatch.setattr(quota_module, "run_process_tree", _helper_taking(1.0, calls))
    backend = KernelQuotaBackend(("quota-helper", "--config", "helper.json"))

    backend.reconcile()
    lease = backend.reserve((tmp_path, tmp_path / "logs"), limit_bytes=4096)
    backend.release(lease)
    backend.retire(lease)

    owner_start = quota_module._process_start_token(os.getpid())
    assert calls == [
        (
            [
                "quota-helper", "--config", "helper.json", "reconcile",
                "--owner-host", socket.gethostname(),
            ],
            {"timeout": 30},
        ),
        (
            [
                "quota-helper", "--config", "helper.json", "reserve",
                "--owner-host", socket.gethostname(),
                "--owner-pid", str(os.getpid()),
                "--owner-start-token", owner_start,
                "--limit-bytes", "4096",
                "--path", str(tmp_path),
                "--path", str(tmp_path / "logs"),
            ],
            {"timeout": 600},
        ),
        (
            [
                "quota-helper", "--config", "helper.json", "release",
                f"--token={_TOKEN}",
            ],
            {"timeout": 30},
        ),
        (
            [
                "quota-helper", "--config", "helper.json", "retire",
                f"--token={_TOKEN}",
            ],
            {"timeout": 30},
        ),
    ]


# --- The monitor's walk, its rest between samples, and its stop at exit ---

_MONITOR_THREAD = "crucible-storage-quota"


@pytest.fixture
def _monitors_stopped_after_test(monkeypatch: pytest.MonkeyPatch):
    """Stop every monitor the test started, even when an assertion failed.

    A quota left entered by a failing test would keep its monitor thread
    running into later tests, which identify the monitor by thread name.
    """

    entered: list[tuple[DirectoryGrowthQuota, threading.Thread | None]] = []
    real_enter = DirectoryGrowthQuota.__enter__

    def recording_enter(self):
        result = real_enter(self)
        entered.append((self, self._thread))  # noqa: SLF001
        return result

    monkeypatch.setattr(DirectoryGrowthQuota, "__enter__", recording_enter)
    yield
    for quota, thread in entered:
        quota._stop.set()  # noqa: SLF001
        if thread is not None:
            thread.join(timeout=10)


def _reference_allocated_bytes(paths) -> int:
    """Frozen copy of the walk before the one-lstat change (test oracle)."""

    seen: set[tuple[int, int]] = set()
    total = 0
    stack = list(paths)
    while stack:
        path = stack.pop()
        try:
            stat = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        inode = (stat.st_dev, stat.st_ino)
        if inode in seen:
            continue
        seen.add(inode)
        total += stat.st_blocks * 512
        if not path.is_dir() or path.is_symlink():
            continue
        try:
            with os.scandir(path) as entries:
                stack.extend(Path(entry.path) for entry in entries)
        except FileNotFoundError:
            continue
    return total


def _lstat_sum(*roots: Path) -> int:
    """Allocated bytes of distinct inodes reached without following links."""

    seen: set[tuple[int, int]] = set()
    total = 0
    for root in roots:
        for top, dirs, files in os.walk(root):
            for name in [None, *dirs, *files]:
                path = top if name is None else os.path.join(top, name)
                stat = os.lstat(path)
                if (stat.st_dev, stat.st_ino) in seen:
                    continue
                seen.add((stat.st_dev, stat.st_ino))
                total += stat.st_blocks * 512
    return total


def _entry_count(root: Path) -> int:
    return 1 + sum(len(dirs) + len(files) for _, dirs, files in os.walk(root))


def _populate(root: Path) -> None:
    (root / "a" / "b").mkdir(parents=True)
    (root / "top.bin").write_bytes(b"x" * 5000)
    (root / "a" / "mid.bin").write_bytes(b"y" * 9000)
    (root / "a" / "b" / "deep.bin").write_bytes(b"z" * 20000)
    with (root / "a" / "sparse.bin").open("wb") as handle:
        handle.truncate(1024 * 1024)
        handle.seek(4096)
        handle.write(b"1")


def _walk(*roots: Path) -> int:
    return storage_quota_module._allocated_bytes(tuple(roots))


def test_walk_matches_reference_on_files_directories_and_sparse_file(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    _populate(root)

    total = _walk(root)

    assert total == _reference_allocated_bytes((root,)) == _lstat_sum(root)
    assert total < 1024 * 1024


def test_walk_counts_hard_linked_inode_once(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _populate(root)
    os.link(root / "top.bin", root / "top-again.bin")
    os.link(root / "top.bin", root / "a" / "b" / "top-nested.bin")

    total = _walk(root)

    assert total == _reference_allocated_bytes((root,)) == _lstat_sum(root)


def test_walk_never_counts_or_descends_behind_symbolic_links(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "big.bin").write_bytes(b"o" * 65536)
    (root / "to-file").symlink_to(root / "top.bin")
    (root / "to-outside").symlink_to(outside, target_is_directory=True)
    (root / "to-inside").symlink_to(root / "a", target_is_directory=True)
    (root / "dangling").symlink_to(tmp_path / "missing")

    total = _walk(root)

    assert total == _reference_allocated_bytes((root,)) == _lstat_sum(root)


def test_walk_deduplicates_nested_and_repeated_roots(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _populate(root)

    assert _walk(root, root / "a") == _lstat_sum(root)
    assert _walk(root, root) == _reference_allocated_bytes((root, root))
    assert _walk(root / "a", root) == _reference_allocated_bytes(
        (root / "a", root)
    )


def test_walk_does_not_descend_a_root_replaced_by_a_symbolic_link(
    tmp_path: Path,
) -> None:
    root = tmp_path / "guarded"
    root.mkdir()
    quota = DirectoryGrowthQuota((root,), limit_bytes=1024, poll_seconds=60)
    populated = tmp_path / "populated"
    _populate(populated)
    root.rmdir()
    root.symlink_to(populated, target_is_directory=True)

    total = storage_quota_module._allocated_bytes(quota.paths)

    assert total == _reference_allocated_bytes(quota.paths)
    assert total == os.lstat(root).st_blocks * 512


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_walk_raises_for_an_unlistable_directory_and_exit_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    locked = os.fspath(root / "a")
    real_scandir = os.scandir

    def scandir(path):
        if isinstance(path, (str, Path)) and os.fspath(path) == locked:
            raise PermissionError(13, "listing denied", locked)
        return real_scandir(path)

    quota = DirectoryGrowthQuota((root,), limit_bytes=1 << 30, poll_seconds=60)
    quota.__enter__()
    monkeypatch.setattr(os, "scandir", scandir)
    with pytest.raises(PermissionError):
        _walk(root)
    with pytest.raises(StorageQuotaExceeded, match="scan failed closed"):
        quota.__exit__(None, None, None)
    assert quota._close_phase is not None  # noqa: SLF001
    assert quota._close_phase.enforcement_outcome == "scan_failed"  # noqa: SLF001


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="permission bits do not bind the superuser",
)
def test_walk_raises_for_a_real_unlistable_directory(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _populate(root)
    (root / "a").chmod(0)
    try:
        with pytest.raises(PermissionError):
            _walk(root)
    finally:
        (root / "a").chmod(0o700)


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_monitor_trips_once_when_an_entry_cannot_be_examined(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    target = os.fspath(root / "a" / "mid.bin")
    real_lstat = os.lstat
    callbacks: list[str] = []
    tripped = threading.Event()

    def lstat(path, *args, **kwargs):
        if (
            threading.current_thread().name == _MONITOR_THREAD
            and isinstance(path, str)
            and path == target
        ):
            raise PermissionError(13, "examination denied", target)
        return real_lstat(path, *args, **kwargs)

    def on_exceeded() -> None:
        callbacks.append("kill")
        tripped.set()

    quota = DirectoryGrowthQuota(
        (root,), limit_bytes=1 << 30, poll_seconds=0.01, on_exceeded=on_exceeded,
    )
    quota.__enter__()
    monkeypatch.setattr(os, "lstat", lstat)
    assert tripped.wait(timeout=10)
    with pytest.raises(StorageQuotaExceeded, match="scan failed closed"):
        quota.__exit__(None, None, None)
    assert callbacks == ["kill"]


def test_walk_never_looks_behind_a_link(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / "to-outside").symlink_to(outside, target_is_directory=True)
    expected = _lstat_sum(root)

    def stat(*args, **kwargs):
        raise PermissionError(13, "following a link is not allowed here")

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", stat)
        total = _walk(root)

    assert total == expected


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="permission bits do not bind the superuser",
)
def test_walk_ignores_an_unreadable_target_behind_a_link(tmp_path: Path) -> None:
    root = tmp_path / "root"
    _populate(root)
    locked = tmp_path / "outside" / "locked"
    (locked / "inner").mkdir(parents=True)
    (root / "into-locked").symlink_to(locked / "inner", target_is_directory=True)
    expected = _lstat_sum(root)
    locked.chmod(0)
    try:
        with pytest.raises(PermissionError):
            _reference_allocated_bytes((root,))
        assert _walk(root) == expected
    finally:
        locked.chmod(0o700)


def test_walk_makes_one_lstat_per_entry_and_never_follows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    os.link(root / "top.bin", root / "a" / "top-again.bin")
    (root / "to-file").symlink_to(root / "top.bin")
    (root / "to-inside").symlink_to(root / "a", target_is_directory=True)
    (root / "dangling").symlink_to(tmp_path / "missing")
    entries = _entry_count(root)
    expected = _lstat_sum(root)
    lstat_calls: list[str] = []
    stat_calls: list[object] = []
    real_lstat = os.lstat
    real_stat = os.stat

    def lstat(path, *args, **kwargs):
        lstat_calls.append(os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    def stat(path, *args, **kwargs):
        stat_calls.append(path)
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", lstat)
        patch.setattr(os, "stat", stat)
        total = _walk(root)

    assert total == expected
    assert len(lstat_calls) == entries
    assert stat_calls == []


def test_walk_skips_a_file_removed_before_its_lstat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    victim = os.fspath(root / "a" / "mid.bin")
    real_lstat = os.lstat
    removed: list[str] = []

    def lstat(path, *args, **kwargs):
        if isinstance(path, str) and path == victim and not removed:
            removed.append(path)
            os.unlink(victim)
        return real_lstat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", lstat)
        total = _walk(root)

    assert removed == [victim]
    assert total == _lstat_sum(root)


def test_walk_skips_a_directory_removed_before_its_listing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    victim = root / "a" / "b"
    victim_bytes = os.lstat(victim).st_blocks * 512
    real_scandir = os.scandir

    def scandir(path):
        if isinstance(path, (str, Path)) and os.fspath(path) == os.fspath(victim):
            (victim / "deep.bin").unlink()
            victim.rmdir()
        return real_scandir(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scandir)
        total = _walk(root)

    assert total == _lstat_sum(root) + victim_bytes


def test_walk_fails_closed_for_a_directory_replaced_after_its_lstat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    victim = root / "a" / "b"
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        result = real_lstat(path, *args, **kwargs)
        if isinstance(path, str) and path == os.fspath(victim):
            (victim / "deep.bin").unlink()
            victim.rmdir()
            victim.write_bytes(b"now a file")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", lstat)
        with pytest.raises(NotADirectoryError):
            _walk(root)


def test_monitor_rest_rule() -> None:
    rest = storage_quota_module._monitor_rest_seconds

    assert storage_quota_module._MONITOR_REST_FACTOR == 4
    assert rest(0.25, 0.01) == 0.25
    assert rest(0.25, 0.0625) == 0.25
    assert rest(0.25, 1.0) == 4.0


class _FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class _CountingStop(threading.Event):
    """Records each wait; answers "not stopped" a fixed number of times."""

    def __init__(self, false_waits: int, gate: threading.Event | None = None):
        super().__init__()
        self.waits: list[float | None] = []
        self._false_waits = false_waits
        self._gate = gate

    def wait(self, timeout=None):
        if self.is_set():
            return True
        if self._gate is not None:
            self._gate.wait(timeout=10)
        self.waits.append(timeout)
        if len(self.waits) > self._false_waits:
            self.set()
            return True
        return False


def _timed_monitor_walks(
    monkeypatch: pytest.MonkeyPatch, clock: _FakeClock, durations: list[float],
) -> None:
    """Each monitor walk advances the fake clock by the next duration."""

    real = storage_quota_module._allocated_bytes

    def walk(paths, *rest):
        if threading.current_thread().name == _MONITOR_THREAD and durations:
            clock.now += durations.pop(0)
        return real(paths, *rest)

    monkeypatch.setattr(storage_quota_module, "_monotonic", clock)
    monkeypatch.setattr(storage_quota_module, "_allocated_bytes", walk)


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_monitor_rest_grows_with_the_walk_and_returns_to_the_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock()
    _timed_monitor_walks(monkeypatch, clock, [2.0, 2.0, 0.01, 0.01])
    quota = DirectoryGrowthQuota((tmp_path,), limit_bytes=1 << 30, poll_seconds=0.25)
    stop = _CountingStop(false_waits=4)
    quota._stop = stop  # noqa: SLF001 - record the monitor's rests

    quota.__enter__()
    assert quota._monitor_finished.wait(timeout=10)  # noqa: SLF001
    quota.__exit__(None, None, None)

    assert stop.waits == [0.25, 8.0, 8.0, 0.25, 0.25]


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_monitor_rest_ignores_the_time_of_the_exceeded_callback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock()
    monkeypatch.setattr(storage_quota_module, "_monotonic", clock)
    callbacks: list[str] = []

    def on_exceeded() -> None:
        callbacks.append("kill")
        clock.now += 100.0

    gate = threading.Event()
    quota = DirectoryGrowthQuota(
        (tmp_path,), limit_bytes=512, poll_seconds=0.25, on_exceeded=on_exceeded,
    )
    stop = _CountingStop(false_waits=2, gate=gate)
    quota._stop = stop  # noqa: SLF001 - record the monitor's rests

    quota.__enter__()
    (tmp_path / "large.bin").write_bytes(b"x" * 8192)
    gate.set()
    assert quota._monitor_finished.wait(timeout=10)  # noqa: SLF001
    with pytest.raises(StorageQuotaExceeded, match="exceeded cap"):
        quota.__exit__(None, None, None)

    assert callbacks == ["kill"]
    assert stop.waits == [0.25, 0.25, 0.25]


class _LongRestStop(threading.Event):
    """Signals once the monitor starts a rest of at least ``long_rest``."""

    def __init__(self, long_rest: float):
        super().__init__()
        self.long_rest = long_rest
        self.resting = threading.Event()

    def wait(self, timeout=None):
        if timeout is not None and timeout >= self.long_rest:
            self.resting.set()
        return super().wait(timeout)


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_exit_interrupts_a_long_rest_promptly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock()
    _timed_monitor_walks(monkeypatch, clock, [1000.0])
    quota = DirectoryGrowthQuota((tmp_path,), limit_bytes=1 << 30, poll_seconds=0.01)
    stop = _LongRestStop(4000.0)
    quota._stop = stop  # noqa: SLF001 - observe the monitor's rest

    quota.__enter__()
    assert stop.resting.wait(timeout=10)
    started = time.monotonic()
    quota.__exit__(None, None, None)

    # Below the exit's 2 s join: a rest the stop did not end would instead
    # fail the join with the monitor cleanup error.
    assert time.monotonic() - started < 2.0
    assert not quota.exceeded


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_exit_sample_still_decides_during_a_long_rest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = _FakeClock()
    _timed_monitor_walks(monkeypatch, clock, [1000.0])
    callbacks: list[str] = []
    quota = DirectoryGrowthQuota(
        (tmp_path,),
        limit_bytes=512,
        poll_seconds=0.01,
        on_exceeded=lambda: callbacks.append("kill"),
    )
    stop = _LongRestStop(4000.0)
    quota._stop = stop  # noqa: SLF001 - observe the monitor's rest

    quota.__enter__()
    assert stop.resting.wait(timeout=10)
    (tmp_path / "large.bin").write_bytes(b"x" * 8192)
    started = time.monotonic()
    with pytest.raises(StorageQuotaExceeded, match="exceeded cap"):
        quota.__exit__(None, None, None)

    # Below the exit's 2 s join: a rest the stop did not end would instead
    # fail the join with the monitor cleanup error.
    assert time.monotonic() - started < 2.0
    assert quota.peak_growth_bytes > 512
    assert callbacks == ["kill"]


class _GatedStop(threading.Event):
    """A stop whose waits block until the test wakes the monitor."""

    def __init__(self) -> None:
        super().__init__()
        self.wake = threading.Event()
        self.stopped = threading.Event()

    def wait(self, timeout=None):
        if not self.is_set():
            self.wake.wait(timeout=5)
        return self.is_set()

    def set(self) -> None:
        super().set()
        self.stopped.set()
        self.wake.set()


class _WatchedLock:
    """Sample lock that reports when the monitor starts waiting for it."""

    def __init__(self, hold_monitor_until: threading.Event | None = None):
        self._lock = threading.Lock()
        self.monitor_waiting = threading.Event()
        self._hold_monitor_until = hold_monitor_until

    def __enter__(self):
        monitor = threading.current_thread().name == _MONITOR_THREAD
        if monitor:
            self.monitor_waiting.set()
        self._lock.acquire()
        if monitor and self._hold_monitor_until is not None:
            self._hold_monitor_until.wait(timeout=10)
        return self

    def __exit__(self, *exc_info) -> bool:
        self._lock.release()
        return False


def _exit_while_the_monitor_waits_for_the_lock(
    quota: DirectoryGrowthQuota,
    monkeypatch: pytest.MonkeyPatch,
    *,
    hold_monitor_until_stop: bool = False,
) -> tuple[float, list[int]]:
    """Exit while the monitor waits for the lock held by the final sample.

    Returns the exit's wall time and one item per walk the monitor started.
    """

    stop = _GatedStop()
    lock = _WatchedLock(stop.stopped if hold_monitor_until_stop else None)
    quota._stop = stop  # noqa: SLF001 - order the race deterministically
    quota._sample_lock = lock  # type: ignore[assignment]  # noqa: SLF001
    real = storage_quota_module._allocated_bytes
    exiting = threading.Event()
    monitor_walks: list[int] = []

    def walk(paths, *rest):
        if threading.current_thread().name == _MONITOR_THREAD:
            monitor_walks.append(1)
        elif exiting.is_set():
            stop.wake.set()
            assert lock.monitor_waiting.wait(timeout=10)
        return real(paths, *rest)

    monkeypatch.setattr(storage_quota_module, "_allocated_bytes", walk)
    quota.__enter__()
    exiting.set()
    started = time.monotonic()
    quota.__exit__(None, None, None)
    return time.monotonic() - started, monitor_walks


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_exit_stops_a_slow_monitor_walk_promptly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    for index in range(150):
        (root / f"d{index:03d}").mkdir(parents=True)
        (root / f"d{index:03d}" / "f.bin").write_bytes(b"x")
    real_scandir = os.scandir
    monitor_listings: list[str] = []

    def slow_monitor_scandir(path):
        if threading.current_thread().name == _MONITOR_THREAD:
            monitor_listings.append(os.fspath(path))
            time.sleep(0.02)
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", slow_monitor_scandir)
    quota = DirectoryGrowthQuota((root,), limit_bytes=1 << 30, poll_seconds=0.01)

    # A whole monitor walk lists the root and its 150 directories (about 3 s
    # here); exit returning without a cleanup error and with fewer listings
    # shows the walk gave up at the stop rather than running to its end.
    _exit_while_the_monitor_waits_for_the_lock(quota, monkeypatch)

    assert len(monitor_listings) < 151
    assert quota._close_phase is not None  # noqa: SLF001
    assert quota._close_phase.enforcement_outcome == "within_limit"  # noqa: SLF001


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_monitor_starts_no_walk_after_the_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    quota = DirectoryGrowthQuota((root,), limit_bytes=1 << 30, poll_seconds=0.01)

    _, monitor_walks = _exit_while_the_monitor_waits_for_the_lock(
        quota, monkeypatch, hold_monitor_until_stop=True,
    )

    assert monitor_walks == []
    assert quota._monitor_finished.is_set()  # noqa: SLF001


@pytest.mark.parametrize("stop_after_checks", [0, 1])
def test_abandoned_monitor_sample_records_nothing(
    tmp_path: Path, stop_after_checks: int,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    callbacks: list[str] = []
    quota = DirectoryGrowthQuota(
        (root,),
        limit_bytes=512,
        poll_seconds=60,
        on_exceeded=lambda: callbacks.append("kill"),
    )
    checks: list[int] = []

    def should_stop() -> bool:
        checks.append(1)
        return len(checks) > stop_after_checks

    with pytest.raises(storage_quota_module._MonitorWalkStopped):
        quota._sample(should_stop)  # noqa: SLF001 - one cancellable sample

    assert len(checks) == stop_after_checks + 1
    assert quota.peak_growth_bytes == 0
    assert not quota.exceeded
    assert callbacks == []
    assert quota._scan_error is None  # noqa: SLF001


def test_monitor_walk_stops_inside_one_large_flat_directory(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    for index in range(600):
        (root / f"f{index:03d}.bin").write_bytes(b"x")
    callbacks: list[str] = []
    quota = DirectoryGrowthQuota(
        (root,),
        limit_bytes=512,
        poll_seconds=60,
        on_exceeded=lambda: callbacks.append("kill"),
    )
    checks: list[int] = []

    def should_stop() -> bool:
        # The check before the walk and the root's listing answer no; only the
        # periodic check between the root's entries can stop the walk.
        checks.append(1)
        return len(checks) > 2

    with pytest.raises(storage_quota_module._MonitorWalkStopped):
        quota._sample(should_stop)  # noqa: SLF001 - one cancellable sample

    assert len(checks) == 3
    assert quota.peak_growth_bytes == 0
    assert not quota.exceeded
    assert callbacks == []
    assert quota._scan_error is None  # noqa: SLF001


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_monitor_scan_error_before_the_stop_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "root"
    _populate(root)
    real_scandir = os.scandir
    tripped = threading.Event()
    callbacks: list[str] = []

    def scandir(path):
        if threading.current_thread().name == _MONITOR_THREAD:
            raise PermissionError(13, "listing denied")
        return real_scandir(path)

    def on_exceeded() -> None:
        callbacks.append("kill")
        tripped.set()

    quota = DirectoryGrowthQuota(
        (root,), limit_bytes=1 << 30, poll_seconds=0.01, on_exceeded=on_exceeded,
    )
    quota.__enter__()
    monkeypatch.setattr(os, "scandir", scandir)
    assert tripped.wait(timeout=10)
    with pytest.raises(StorageQuotaExceeded, match="scan failed closed"):
        quota.__exit__(None, None, None)

    assert isinstance(quota._scan_error, PermissionError)  # noqa: SLF001
    assert quota._close_phase is not None  # noqa: SLF001
    assert quota._close_phase.enforcement_outcome == "scan_failed"  # noqa: SLF001
    assert callbacks == ["kill"]


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_growth_seen_only_by_the_exit_sample_still_raises(tmp_path: Path) -> None:
    callbacks: list[str] = []
    quota = DirectoryGrowthQuota(
        (tmp_path,),
        limit_bytes=512,
        poll_seconds=60,
        on_exceeded=lambda: callbacks.append("kill"),
    )

    with pytest.raises(StorageQuotaExceeded, match="exceeded cap"):
        with quota:
            (tmp_path / "large.bin").write_bytes(b"x" * 8192)

    assert callbacks == ["kill"]
    assert quota.peak_growth_bytes > 512


class _ShortJoin:
    """Joins the real monitor briefly and records the requested timeout."""

    def __init__(self, thread: threading.Thread) -> None:
        self.thread = thread
        self.timeouts: list[float | None] = []

    def join(self, timeout=None) -> None:
        self.timeouts.append(timeout)
        self.thread.join(timeout=0.2)

    def is_alive(self) -> bool:
        return self.thread.is_alive()


@pytest.mark.usefixtures("_monitors_stopped_after_test")
def test_monitor_that_ignores_the_stop_still_fails_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = storage_quota_module._allocated_bytes
    walking = threading.Event()
    release = threading.Event()

    def walk_ignoring_stop(paths, *rest):
        if threading.current_thread().name == _MONITOR_THREAD:
            walking.set()
            release.wait(timeout=5)
        return real(paths)

    class _NoLock:
        def __enter__(self):
            return self

        def __exit__(self, *exc_info) -> bool:
            return False

    monkeypatch.setattr(storage_quota_module, "_allocated_bytes", walk_ignoring_stop)
    quota = DirectoryGrowthQuota((tmp_path,), limit_bytes=1 << 30, poll_seconds=0.01)
    quota._sample_lock = _NoLock()  # type: ignore[assignment]  # noqa: SLF001
    quota.__enter__()
    assert walking.wait(timeout=10)
    real_thread = quota._thread  # noqa: SLF001
    assert real_thread is not None
    short_join = _ShortJoin(real_thread)
    quota._thread = short_join  # type: ignore[assignment]  # noqa: SLF001
    try:
        with pytest.raises(StorageQuotaCleanupError, match="monitor did not stop"):
            quota.__exit__(None, None, None)
    finally:
        release.set()
        real_thread.join(timeout=10)

    assert short_join.timeouts == [2.0]
    assert quota._close_phase is None  # noqa: SLF001
