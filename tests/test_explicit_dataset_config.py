import pandas as pd
import pytest

from prompt_moose.runtime_config import DatasetConfig


def test_unknown_dataset_is_config_driven(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame({"review": ["a", "b", "c"], "sentiment_label": ["bad", "good", "good"]}).to_csv(path, index=False)
    cfg = DatasetConfig(name="never-registered", input_cols=["review"],
                        setup={"format": "csv", "path": {"train": str(path), "test": str(path)}},
                        tasks={"sentiment": {"task_description": "Predict sentiment", "gt_col": "sentiment_label",
                                            "output_spec": {"type": "ordinal_int", "min_val": 0, "max_val": 1},
                                            "mappings": {"bad": 0, "good": 1}, "loss": "f1"}})
    ds = cfg.build()
    ds.setup()
    assert ds.dataset_name == "never-registered"
    assert ds.task_losses == {"sentiment": "f1"}
    assert set(ds.test()["sentiment_label"]) == {0, 1}
    assert ds.task_output_specs["sentiment"].num_classes == 2


def test_hf_setup_block_and_mode_alias():
    cfg = DatasetConfig(mode="hf", name="custom", setup={"hf_id": "local/mock", "hf_config": "eng",
                        "hf_split_configs": {"test": "other"}, "require_login": True, "force_download": True})
    assert cfg.mode == "huggingface" and cfg.hf_config == "eng"
    assert cfg.require_login and cfg.force_download
    assert cfg.build().source.hf_split_configs == {"test": "other"}


def test_invalid_setup_still_fails_fast():
    with pytest.raises(ValueError, match="Invalid dataset.setup"):
        DatasetConfig(mode="file", setup={"require_login": True})
    with pytest.raises(ValueError, match="Conflicting"):
        DatasetConfig(format="csv", setup={"format": "parquet"})


def test_missing_output_spec_fails_at_build():
    cfg = DatasetConfig(name="custom", tasks={"t": {"task_description": "Predict", "gt_col": "label"}})
    with pytest.raises(ValueError, match="requires output_spec"):
        cfg.build()
