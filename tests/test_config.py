import dataclasses

import pytest

from healthtwin import config
from healthtwin.config import ConfigError, SimParams


def test_parse_env_text_handles_comments_quotes_and_export():
    text = "\n".join([
        "# a comment",
        "",
        "HEALTHTWIN_A=/some/place",
        "  HEALTHTWIN_B = 'quoted value'  ",
        'export HEALTHTWIN_C="x=y"',
    ])
    assert config.parse_env_text(text) == {
        "HEALTHTWIN_A": "/some/place", "HEALTHTWIN_B": "quoted value", "HEALTHTWIN_C": "x=y"}


def test_parse_env_text_rejects_malformed_lines():
    with pytest.raises(ConfigError):
        config.parse_env_text("this line has no equals sign")


def test_load_env_reads_file_and_environment_wins(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("HEALTHTWIN_SYNTHEA_DIR=from_file\nHEALTHTWIN_REAL_DIR=real_from_file\n")
    got = config.load_env(env_file, environ={"HEALTHTWIN_SYNTHEA_DIR": "from_environ", "HOME": "x"})
    assert got == {"HEALTHTWIN_SYNTHEA_DIR": "from_environ", "HEALTHTWIN_REAL_DIR": "real_from_file"}


def test_load_env_uses_env_file_variable(tmp_path):
    env_file = tmp_path / "custom.env"
    env_file.write_text("HEALTHTWIN_REAL_DIR=abc\n")
    got = config.load_env(environ={config.ENV_FILE_VAR: str(env_file)})
    assert got["HEALTHTWIN_REAL_DIR"] == "abc"


def test_find_env_file_walks_up(tmp_path):
    (tmp_path / ".env").write_text("HEALTHTWIN_REAL_DIR=abc\n")
    deep = tmp_path / "a" / "b"
    deep.mkdir(parents=True)
    assert config.find_env_file(deep) == (tmp_path / ".env").resolve()


def test_load_env_missing_explicit_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError):
        config.load_env(tmp_path / "nope.env", environ={})


def test_data_dir_returns_existing_folder(tmp_path):
    assert config.data_dir("HEALTHTWIN_SYNTHEA_DIR", {"HEALTHTWIN_SYNTHEA_DIR": str(tmp_path)}) == tmp_path


def test_data_dir_missing_setting_gives_a_clear_error():
    with pytest.raises(ConfigError, match="HEALTHTWIN_SYNTHEA_DIR is not set"):
        config.data_dir("HEALTHTWIN_SYNTHEA_DIR", {})


def test_data_dir_nonexistent_folder_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="existing folder"):
        config.data_dir("HEALTHTWIN_REAL_DIR", {"HEALTHTWIN_REAL_DIR": str(tmp_path / "missing")})


def test_default_params_are_the_reference_full_mode():
    p = SimParams()
    assert (p.seed, p.n_persons, p.warmup_days, p.audit_days) == (20261115, 400, 180, 1825)
    assert p.n_days == 180 + 1825 + 8
    assert p.horizons == (365, 730, 1825)
    assert p.public_lambdas == (0.05, 0.1, 0.2, 0.4, -0.05, -0.1, -0.2, -0.4)
    assert (p.alpha, p.fit_start, p.ridge, p.public_refit_days, p.private_window) == (0.05, 40, 2.0, 28, 35)
    assert (p.private_windows, p.private_primary_window) == ((35, 120), 120)


def test_package_profile_is_the_default_and_reference_profile_flips_every_switch():
    p = SimParams()
    assert (p.prf_mapping, p.clip_bpm, p.matched_init, p.population) == ("u52", 3, "stationary", "synthea")
    r = p.as_reference()
    assert (r.prf_mapping, r.clip_bpm, r.matched_init, r.population) == ("ref56", None, "zero", "reference")
    assert (r.seed, r.n_persons, r.audit_days, r.public_lambdas) == (p.seed, p.n_persons, p.audit_days, p.public_lambdas)
    with pytest.raises(ConfigError):
        SimParams(prf_mapping="u53")


def test_params_are_frozen_and_validated():
    p = SimParams()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.seed = 1
    with pytest.raises(ConfigError):
        SimParams(audit_days=730)
    with pytest.raises(ConfigError):
        SimParams(fit_start=500)


def test_load_params_reads_toml(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[sim]\nn_persons = 60\naudit_days = 730\nhorizons = [365, 730]\n\n[e1]\nbudget_bpm2 = 0.5\n")
    p, doc = config.load_params(cfg)
    assert (p.n_persons, p.audit_days, p.horizons) == (60, 730, (365, 730))
    assert doc["e1"]["budget_bpm2"] == 0.5


def test_load_params_rejects_unknown_keys(tmp_path):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[sim]\nn_person = 60\n")
    with pytest.raises(ConfigError, match="n_person"):
        config.load_params(cfg)
