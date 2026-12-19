"""Check the published Model A entry point without reading real slides."""

from unittest.mock import patch

import pytest

from lung_wsi_mil.workflows import model_a as cli


def test_model_a_uses_the_study_protocol(tmp_path):
    output = tmp_path / "study"
    common = ["--output", str(output)]
    with (
        patch.object(cli, "train_experiment") as fit,
        patch.object(cli, "evaluate_experiment") as evaluate,
    ):
        assert cli.main(["--features", "clean.h5", "--device", "cuda", *common]) == 0
        config = fit.call_args.kwargs["config"]
        assert config.training_views == ["Original"]
        assert config.device == "cuda"
        assert config.seeds == (2, 3, 5, 7, 11) and config.folds == 5
        training = output
        assert fit.call_args.kwargs["output"] == training
        evaluate.assert_called_once_with(output=output)
        output.mkdir()
        with pytest.raises(SystemExit):
            cli.main(["--features", "clean.h5", *common])
