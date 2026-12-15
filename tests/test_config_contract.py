"""The config file has to describe the run that produced the artefacts.

``modeling.n_splits`` was documented in config/config.yaml but ignored: the tuner
hardcoded three folds while the file advertised five. These tests pin the wiring
in both directions: the CV splitter follows the settings object, and the shipped
config states the fold count the committed artefacts were produced with.
"""
from marketlift.config import ModelingConfig, Settings
from marketlift.models.predictive import make_cv


def test_cv_follows_the_loaded_settings():
    settings = Settings.load()
    cv = make_cv(settings)

    assert cv.get_n_splits() == settings.modeling.n_splits
    assert cv.random_state == settings.modeling.seed


def test_cv_uses_a_changed_fold_count_and_seed():
    settings = Settings.load()
    settings.modeling = ModelingConfig(
        seed=7, n_splits=4, optuna_trials=1, optuna_timeout_seconds=1
    )

    cv = make_cv(settings)

    assert cv.get_n_splits() == 4
    assert cv.random_state == 7


def test_shipped_config_states_the_fold_count_used_for_the_artefacts():
    # Change this only together with a re-run of the predictive stage.
    assert Settings.load().modeling.n_splits == 3



def test_modeling_defaults_match_the_shipped_config():
    """A missing key must not silently change the run."""
    shipped = Settings.load().modeling
    defaults = ModelingConfig()

    assert defaults.seed == shipped.seed
    assert defaults.n_splits == shipped.n_splits
    assert defaults.optuna_trials == shipped.optuna_trials
    assert defaults.optuna_timeout_seconds == shipped.optuna_timeout_seconds

# A config value nothing reads is a claim, not a setting.
