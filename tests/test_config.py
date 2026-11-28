from pathlib import Path

import pytest
from pydantic import ValidationError

from oseanid.config import DomainConfig, load_config


def test_load_config_resolves_relative_paths(config_file: Path):
    cfg = load_config(config_file)
    assert cfg.name == "uji"
    assert cfg.location.land.is_absolute() and cfg.location.land.exists()
    assert cfg.bathymetry.file.is_absolute() and cfg.bathymetry.file.exists()
    assert cfg.output_dir == config_file.parent / "out"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(west=112, east=110, south=-6, north=-4, resolution=0.1),
        dict(west=110, east=112, south=-4, north=-6, resolution=0.1),
        dict(west=110, east=110.1, south=-6, north=-4, resolution=0.1),
        dict(west=110, east=112, south=-6, north=-4, resolution=0.1, open_boundaries=["north", "north"]),
        dict(west=110, east=112, south=-6, north=-4, resolution=0.1, open_boundaries=["timur"]),
    ],
)
def test_domain_config_rejects_invalid(kwargs):
    with pytest.raises(ValidationError):
        DomainConfig(**kwargs)


def test_unknown_key_rejected(tmp_path: Path, config_file: Path):
    text = config_file.read_text() + "\nsalah_ketik: 1\n"
    bad = tmp_path / "bad.yaml"
    bad.write_text(text)
    with pytest.raises(ValidationError):
        load_config(bad)


def test_example_config_is_valid():
    example = Path(__file__).parents[1] / "examples" / "laut_jawa.yaml"
    cfg = load_config(example)
    assert cfg.domain.open_boundaries == ["north", "east", "west", "south"]
