"""Check the published Model Y entry point without reading real slides."""

from pathlib import Path
from unittest.mock import patch

import pytest

from lung_wsi_mil.workflows import model_y as cli


def test_model_y_uses_the_study_protocol(tmp_path):
    output = tmp_path / "study"
    common = ["--output", str(output)]
    with patch.object(cli, "train_experiment") as fit, patch.object(cli, "run") as evaluate:
        assert cli.main(["--features", "clean.h5", "--device", "cuda", *common]) == 0
        config = fit.call_args.kwargs["config"]
        assert config.training_views == ["Original"]
        assert config.device == "cuda"
        assert config.seeds == (2, 3, 5, 7, 11) and config.folds == 5
        assert config.dropout_rate == 0.25 and config.mc_samples == 30
        training = tmp_path / "study-training"
        assert fit.call_args.kwargs["output"] == training
        evaluate.assert_called_once_with(run_dir=training, output=output)
        fit.reset_mock()
        evaluate.reset_mock()
        training = Path("frozen")
        assert cli.main(["--training", "frozen", *common]) == 0
        fit.assert_not_called()
        evaluate.assert_called_once_with(run_dir=training, output=output)
        with pytest.raises(SystemExit):
            cli.main(["--training", "frozen", "--device", "cuda", *common])
        output.mkdir()
        with pytest.raises(SystemExit):
            cli.main(["--features", "clean.h5", *common])
