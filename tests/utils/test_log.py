import logging

import pytest

from seqmoe.utils.log import get_logging_file_paths, setup_logging


@pytest.fixture(autouse=True)
def restore_root_logger():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)


def test_setup_logging_replaces_the_handlers(tmp_path):
    setup_logging(str(tmp_path / "old.log"))
    setup_logging(str(tmp_path / "new.log"))
    logging.getLogger("seqmoe.test").info("hello")

    assert get_logging_file_paths() == [str(tmp_path / "new.log")]
    assert "| INFO | seqmoe.test |" in (tmp_path / "new.log").read_text()
    assert (tmp_path / "old.log").read_text() == ""
