import pytest

from openpi.training import checkpoints


def test_initialize_checkpoint_dir_default_keeps_all(tmp_path):
    manager, resuming = checkpoints.initialize_checkpoint_dir(
        tmp_path / "checkpoints",
        max_to_keep=None,
        keep_period=5000,
        overwrite=False,
        resume=False,
    )

    assert resuming is False
    assert manager.options.max_to_keep is None
    assert manager.options.keep_period == 5000
    manager.close()


def test_get_save_concurrent_gb_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB", raising=False)
    assert checkpoints._get_save_concurrent_gb() == 3  # noqa: SLF001


def test_get_save_concurrent_gb_from_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB", "4")
    assert checkpoints._get_save_concurrent_gb() == 4  # noqa: SLF001


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_get_save_concurrent_gb_invalid(monkeypatch: pytest.MonkeyPatch, value: str):
    monkeypatch.setenv("OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB", value)
    with pytest.raises(ValueError, match="OPENPI_CHECKPOINT_SAVE_CONCURRENT_GB"):
        checkpoints._get_save_concurrent_gb()  # noqa: SLF001
