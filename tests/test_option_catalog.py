"""UI snapshots reuse validation, never grant production admission."""

import threading
import time
from types import SimpleNamespace

import pytest

from gmxbuilder.web.server_parts import option_catalog as catalog
from tests.test_v4_construction import pair  # noqa: F401
from tests.test_v4_reuse import reusable  # noqa: F401


class Library:
    def __init__(self, root):
        self.roots = [root]
        self.calls = 0

    def _candidate_dirs(self, name, force_field, lipid_ff):
        return [self.roots[0] / "family" / name]

    def inspect(self, name, force_field, lipid_ff):
        self.calls += 1
        directory = self._candidate_dirs(name, force_field, lipid_ff)[0]
        if (directory / "metadata.json").read_text() != "valid":
            return None
        if not (directory / "conf_0001.npz").is_file():
            return None
        return SimpleNamespace(
            path=directory,
            metadata={
                "v4_protocol": {"sha256": "policy"},
                "n_conformations": 20,
                "lipid_ff": "lipid21",
                "equilibration_host": None,
                "huge_evidence": "must not remain in display cache",
            },
        )


def setup(monkeypatch, tmp_path):
    directory = tmp_path / "family" / "POPC"
    directory.mkdir(parents=True)
    (directory / "metadata.json").write_text("valid")
    (directory / "conf_0001.npz").write_bytes(b"coordinate")
    library = Library(tmp_path)
    epoch = [0]

    def refresh(*, library, write):
        assert not write
        entry = library.inspect("POPC", "amber14sb", "lipid21")
        return {"library_version": 4, "entries": [{"ready": entry is not None}]}

    monkeypatch.setattr(catalog, "refresh_availability_list", refresh)
    monkeypatch.setattr(catalog, "build_ui_options", lambda **kw: {"lipids": []})
    service = catalog.OptionCatalog(library, dependencies=lambda: epoch[0])
    return service, library, directory, epoch


def test_unchanged_inventory_reuses_compact_result_and_detects_inplace_edit(monkeypatch, tmp_path):
    service, library, directory, _ = setup(monkeypatch, tmp_path)
    service.refresh()
    service.refresh()
    assert library.calls == 1
    assert "huge_evidence" not in next(iter(service.index.records.values()))[1].metadata
    (directory / "metadata.json").write_text("wrong")
    service.refresh()
    assert library.calls == 2
    assert not service.availability["entries"][0]["ready"]


def test_conformer_deletion_and_policy_change_invalidate(monkeypatch, tmp_path):
    service, library, directory, epoch = setup(monkeypatch, tmp_path)
    service.refresh()
    epoch[0] += 1
    service.refresh()
    assert library.calls == 2
    (directory / "conf_0001.npz").unlink()
    service.refresh()
    assert library.calls == 3
    assert not service.availability["entries"][0]["ready"]


def test_publication_during_validation_is_not_advertised(monkeypatch, tmp_path):
    service, library, directory, _ = setup(monkeypatch, tmp_path)
    original = library.inspect

    def inspect(*args):
        result = original(*args)
        (directory / "metadata.json").write_text("wrong")
        return result

    monkeypatch.setattr(library, "inspect", inspect)
    service.refresh()
    assert service.availability["status"] == "checking"
    assert service.signature is None
    monkeypatch.setattr(library, "inspect", original)
    service.refresh()
    assert not service.availability["entries"][0]["ready"]


def test_many_readers_start_only_one_worker_and_do_not_wait_for_validation(monkeypatch, tmp_path):
    service, _, _, _ = setup(monkeypatch, tmp_path)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def blocked():
        calls.append(1)
        entered.set()
        release.wait(5)

    monkeypatch.setattr(service, "refresh", blocked)
    try:
        for _ in range(20):
            assert service.read()["status"] == "checking"
        assert entered.wait(1)
        assert len(calls) == 1
    finally:
        release.set()
        service.close()


def test_base_options_available_while_inventory_is_blocked(monkeypatch, tmp_path):
    service, _, _, _ = setup(monkeypatch, tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = service.index.inventory

    def blocked_inventory():
        entered.set()
        assert release.wait(5)
        return original()

    monkeypatch.setattr(service.index, "inventory", blocked_inventory)
    monkeypatch.setattr(
        catalog, "build_ui_options", lambda **kw: {"lipids": [{"parameter_sources": ["lipid21"]}]}
    )
    try:
        service.start()
        assert entered.wait(2)
        options = service.read(options=True)
        assert options["status"] == "ready"
        assert options["lipids"][0]["parameter_sources"] == ["lipid21"]
        assert options["lipids"][0]["parameterizations"] == []
        assert options["availability"]["status"] == "checking"
        assert service.read()["entries"] == []
    finally:
        release.set()
        service.close()


def test_stalled_watcher_hides_previously_ready_entries(monkeypatch, tmp_path):
    service, _, _, _ = setup(monkeypatch, tmp_path)
    service.refresh()
    monkeypatch.setattr(service, "start", lambda: None)
    service.checked_at = time.monotonic() - 60
    assert service.read()["entries"] == []


def test_unchanged_entries_are_not_revalidated_when_another_is_published(monkeypatch, tmp_path):
    service, library, _, _ = setup(monkeypatch, tmp_path)
    service.refresh()
    another = tmp_path / "family" / "POPE"
    another.mkdir()
    (another / "metadata.json").write_text("valid")
    service.refresh()
    assert library.calls == 1


def test_same_size_replacement_changes_stamp(tmp_path):
    path = tmp_path / "parameter.itp"
    path.write_text("aaa")
    first = catalog.tree_stamp(tmp_path)
    replacement = tmp_path / "other"
    replacement.write_text("bbb")
    replacement.replace(path)
    assert catalog.tree_stamp(tmp_path) != first


def test_real_strict_reader_revokes_cached_publication(reusable, monkeypatch):  # noqa: F811
    from gmxbuilder.modules.membrane import equilibrated_library

    root, _, _ = reusable
    library = catalog.display_library(root / "library")
    monkeypatch.setattr(
        equilibrated_library,
        "_assembled_admission",
        lambda *args: pytest.fail("UI scan retained the raw JSON in the production LRU"),
    )
    service = catalog.OptionCatalog(library, dependencies=lambda: 0)
    monkeypatch.setattr(catalog, "build_ui_options", lambda **kwargs: {"lipids": []})
    service.refresh()

    def ready():
        return next(
            r["ready"]
            for r in service.availability["entries"]
            if r["lipid_name"] == "POPC" and r["lipid_ff"] == "charmm36m"
        )

    assert ready()
    conformer = next((root / "library/charmm36m-lipid/POPC").glob("conf_*.npz"))
    conformer.unlink()
    service.refresh()
    assert not ready()


def test_cold_batches_fail_closed_and_retry_unresolved_keys(tmp_path, monkeypatch):
    from gmxbuilder.web.server_parts import catalog_scan

    index = catalog.EntryIndex(catalog.display_library(tmp_path))
    names = ["POPC", "POPE", "DOPC", "DPPC"]
    for name in names:
        directory = tmp_path / "charmm36m-lipid" / name
        directory.mkdir(parents=True)
        (directory / "metadata.json").write_text('{"status":"ready"}')
    index.prepare(index.inventory(), catalog.dependency_stamp())
    monkeypatch.setattr(catalog_scan, "configured_task_threads", lambda: 2)
    monkeypatch.setattr(catalog_scan, "available_cpu_ids", lambda: (0, 1))
    keys = {(name, "charmm36m", "charmm36m") for name in names}
    # Real spawned readers must not accept a forged ready flag.
    catalog_scan.prevalidate(index)
    assert set(index.records) == keys
    assert all(entry is None for _, entry in index.records.values())
    index.records.clear()

    def interrupted(*args):
        raise EOFError

    monkeypatch.setattr(catalog_scan, "_batches", interrupted)
    catalog_scan.prevalidate(index)
    assert not index.records
    assert all(index.inspect(*key) is None for key in keys)
    assert set(index.records) == keys


def test_disk_checkpoint_reuses_only_matching_evidence(monkeypatch, tmp_path):
    service, library, entry, epoch = setup(monkeypatch, tmp_path)
    path = tmp_path / "private" / "ui.json"

    def restart():
        worker = catalog.OptionCatalog(library, dependencies=lambda: epoch[0], checkpoint=path)
        worker.refresh()
        return worker.availability["entries"][0]["ready"]

    assert restart() and restart()
    assert library.calls == 1
    epoch[0] += 1
    assert restart() and library.calls == 2
    path.write_text("{")
    assert restart() and library.calls == 3
    (entry / "metadata.json").write_text("invalid")
    assert not restart() and library.calls == 4
    (entry / "metadata.json").write_text("valid")
    assert restart()
    (entry / "conf_0001.npz").unlink()
    assert not restart()


def test_conditional_catalog_preserves_state_and_copies(monkeypatch, tmp_path):
    service, _, _, _ = setup(monkeypatch, tmp_path)
    monkeypatch.setattr(service, "start", lambda: None)
    first = service.read(http=True)
    service.refresh()
    current = service.read(http=True, validator=first.headers["etag"])
    assert current.status_code == 200
    tag = current.headers["etag"]
    assert service.read(http=True, validator=tag).status_code == 304
    import json

    options = json.loads(service.read(http=True, options=True).body)
    assert options["availability_etag"] == tag
    assert options["availability"] == json.loads(current.body)
    service.read()["entries"].clear()
    assert service.read(http=True).body is current.body
    service.checked_at -= 1000
    stale = service.read(http=True, validator=tag)
    assert stale.status_code == 200 and json.loads(stale.body)["status"] == "checking"


def test_gaff_changes_invalidate_only_dependent_display_records(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("GMXBUILDER_GAFF_CACHE", str(cache))
    root = tmp_path / "library"
    path = tmp_path / "catalog.json"
    index = catalog.EntryIndex(catalog.display_library(root))
    target = ("POPE", "amber14sb", "gaff2")
    host = ("POPC", "amber14sb", "gaff2")
    other = ("DOPC", "amber14sb", "gaff2")
    native = ("POPC", "amber14sb", "lipid21")
    files = {}
    for key in (target, host, other, native):
        dirs = index._candidate_dirs(*key)
        dirs[0].mkdir(parents=True)
        metadata = {"equilibration_host": {"lipid_name": "POPC"} if key == target else None}
        index.records[key] = (
            index.watched_inputs(dirs, key, metadata),
            catalog.LibraryEntry(dirs[0], metadata, validation_summary={}),
        )
        if key != native:
            files[key] = cache / (key[0] + "-" + "a" * 20) / "molecule.itp"
            files[key].parent.mkdir(parents=True)
            files[key].write_text("original")
    index.stamps = index.inventory()
    catalog.catalog_checkpoint.save(path, index, None, index.stamps)
    original = index.records.copy()

    def check(remaining):
        stamps = index.inventory()
        memory = catalog.EntryIndex(index.library)
        memory.records, memory.stamps = original.copy(), index.stamps
        memory.prepare(stamps, None)
        assert set(memory.records) == remaining
        disk = catalog.EntryIndex(index.library)
        catalog.catalog_checkpoint.restore(path, disk, None, stamps)
        assert set(disk.records) == remaining

    check(set(original))
    files[other].write_text("modified")
    check({host, target, native})
    files[host].unlink()
    check({native})
    (cache / "unknown.json").write_text("{}")
    check(set())


def test_gaff_fast_path_requires_strict_evidence_and_availability(monkeypatch):
    from gmxbuilder.web.server_parts import web_options

    checked = []
    monkeypatch.setattr(web_options, "gaff_available", lambda: True)

    def capability(name):
        checked.append(name)
        return False, "held"

    monkeypatch.setattr(web_options, "gaff_lipid_capability", capability)
    row = {"lipid_name": "POPC", "lipid_ff": "gaff2", "ready": True, "amber_mixed_ready": False}

    def choices(verified):
        checked.clear()
        data = web_options.build_ui_options(
            availability={"entries": [row]}, verified_gaff=frozenset(verified)
        )
        return next(item for item in data["lipids"] if item["name"] == "POPC")

    assert choices([])["gaff2_unavailable_reason"] == "held" and "POPC" in checked
    assert "gaff2" in choices(["POPC"])["parameterizations"] and "POPC" not in checked
    row["ready"] = False
    assert "gaff2" not in choices(["POPC"])["parameterizations"] and "POPC" in checked
