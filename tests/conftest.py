import gzip
from pathlib import Path

import pytest

GAMES = Path(__file__).resolve().parents[1] / "data" / "games.txt.gz"


@pytest.fixture(scope="session")
def game_file(tmp_path_factory):
    """The first 40 games of the real data set, as a small game file."""
    path = tmp_path_factory.mktemp("games") / "games.txt"
    with gzip.open(GAMES, "rt") as f:
        lines = [next(f) for _ in range(41)]
    path.write_text("".join(lines))
    return path
