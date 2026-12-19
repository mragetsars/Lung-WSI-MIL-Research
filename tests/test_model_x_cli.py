"""Check the published Model X entry point without reading real slides."""

from pathlib import Path
from unittest.mock import patch

import pytest

from lung_wsi_mil.workflows import model_x as cli


def test_model_x_uses_the_study_protocol(tmp_path):
    output = tmp_path / "study"
    cache = tmp_path / "sidecars"
    cache.mkdir()
    common = ["--output", str(output), "--cache", str(cache)]
    with patch.object(cli, "train_experiment") as fit, patch.object(cli, "run") as evaluate:
        with pytest.raises(SystemExit):
            cli.main(["--features", "clean.h5", *common])
        fit.assert_not_called()
        for key in cli.CONDITIONS:
            cli.sidecar_path(cache, key).touch()
        assert cli.main(["--features", "clean.h5", "--device", "cuda", *common]) == 0
        config = fit.call_args.kwargs["config"]
        assert config.training_views == ["Original"]
        assert config.device == "cuda"
        assert config.seeds == (2, 3, 5, 7, 11) and config.folds == 5
        training = tmp_path / "study-training"
        assert fit.call_args.kwargs["output"] == training
        evaluate.assert_called_once_with(baseline=training, cache=cache, output=output)
        fit.reset_mock()
        evaluate.reset_mock()
        training = Path("frozen")
        assert cli.main(["--training", "frozen", *common]) == 0
        fit.assert_not_called()
        evaluate.assert_called_once_with(baseline=training, cache=cache, output=output)
        with pytest.raises(SystemExit):
            cli.main(["--training", "frozen", "--device", "cuda", *common])
        output.mkdir()
        with pytest.raises(SystemExit):
            cli.main(["--features", "clean.h5", *common])
