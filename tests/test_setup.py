from cvpipe import __version__
from cvpipe.config import PROJECT_ROOT, load_config
from cvpipe.utils import set_seed


def test_project_structure() -> None:
    directories = [
        "notebooks",
        "src",
        "configs",
        "data/raw",
        "data/interim",
        "data/processed",
        "models",
        "tests",
    ]

    for directory in directories:
        assert (PROJECT_ROOT / directory).exists(), f"Missing directory: {directory}"


def test_load_config() -> None:
    config = load_config()

    assert config["project"]["name"] == "cv-interview-project"
    assert isinstance(config["project"]["seed"], int)


def test_set_seed() -> None:
    set_seed(42)


def test_version() -> None:
    assert __version__ == "0.1.0"
