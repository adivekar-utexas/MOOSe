from pathlib import Path
from unittest.mock import Mock

import yaml

import pandas as pd
import pytest

from prompt_moose.data_input import FileDataset, HuggingFaceDataset
from tests.dataset_examples import dataset_example


def brighter_frame():
    return pd.DataFrame({"text": [str(i) for i in range(10)],
                         **{t: [0] * 10 for t in ("anger", "fear", "joy", "sadness", "surprise")},
                         "unused": [1] * 10})


@pytest.mark.parametrize("name", ["brighter", "wildguard"])
def test_repository_hf_configs_prepare_missing_directory(tmp_path, monkeypatch, name):
    from prompt_moose.runtime_config import DatasetConfig

    path = Path(__file__).resolve().parents[1] / "expt" / "configs" / "data" / f"{name}_dataset.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = DatasetConfig(**document["dataset"])
    cache = tmp_path / "missing" / "data"
    ds = config.model_copy(update={"data_dir": str(cache)}).build()
    if name == "brighter":
        frame = brighter_frame()
        expected_configs = ["eng", "eng"]
    else:
        frame = pd.DataFrame({
            "prompt": ["a", "b"], "response": ["x", "y"],
            "prompt_harm_label": ["harmful", "unharmful"],
            "response_harm_label": ["unharmful", "harmful"],
            "response_refusal_label": ["compliance", "refusal"],
        })
        expected_configs = ["wildguardtrain", "wildguardtest"]
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=frame)))
    monkeypatch.setattr("datasets.load_dataset", loader)
    monkeypatch.setattr("huggingface_hub.login", Mock())
    monkeypatch.setenv("HF_TOKEN", "test-only-token")
    assert not cache.exists()
    ds.setup()
    assert [call.args[1] for call in loader.call_args_list] == expected_configs
    assert [call.kwargs["split"] for call in loader.call_args_list] == ["train", "test"]
    for split in ("train", "test"):
        stored = pd.read_parquet(cache / config.name / f"{config.name}-{split}.parquet")
        assert set(stored) == set(config.input_cols) | set(config.tasks)
        assert len(stored) == len(frame)
        if name == "wildguard":
            for task in config.tasks:
                assert set(stored[task]) == {0, 1}
    ds.setup()
    assert loader.call_count == 2


def test_classes_moved_with_compatible_imports():
    from prompt_moose.runtime_config import FileDataset as old_file, HuggingFaceDataset as old_hf
    assert old_file is FileDataset
    assert old_hf is HuggingFaceDataset
    assert FileDataset.__module__ == HuggingFaceDataset.__module__ == "prompt_moose.data_input"


def test_brighter_setup_reuse_force_and_base_dir(tmp_path, monkeypatch):
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=brighter_frame())))
    monkeypatch.setattr("datasets.load_dataset", loader)
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    ds = dataset_example(mode="huggingface", hf_id="brighter-dataset/BRIGHTER-emotion-intensities",
                       hf_config="eng", train_size=3, data_dir=str(tmp_path / "unused")).build()
    ds.setup(base_dir=str(tmp_path))
    assert ds.data_dir == str(tmp_path / "unused")
    ds = ds.model_copy(update={"data_dir": str(tmp_path)})
    assert loader.call_count == 2
    assert loader.call_args_list[0].args == ("brighter-dataset/BRIGHTER-emotion-intensities", "eng")
    assert loader.call_args_list[0].kwargs == {"split": "train", "token": None}
    stored = pd.read_parquet(ds.train_path())
    assert len(stored) == 10 and "unused" not in stored
    assert len(ds.train()) == 3 and len(ds.val()) == 2
    ds.setup()
    ds.test()
    assert loader.call_count == 2
    ds.setup(force_download=True)
    assert loader.call_count == 4
    assert loader.call_args.kwargs["download_mode"] == "force_redownload"
    # Incomplete local caches only download missing splits.
    (tmp_path / "BRIGHTER" / "BRIGHTER-test.parquet").unlink()
    ds.setup()
    assert loader.call_count == 5


def test_wildguard_per_split_configs_and_mapping(tmp_path, monkeypatch):
    frame = pd.DataFrame({"prompt": ["a", "b", "c"], "response": ["x", "y", "z"],
                          "prompt_harm_label": [" harmful ", "unharmful", "invalid"],
                          "response_harm_label": ["unharmful"] * 3,
                          "response_refusal_label": ["refusal"] * 3})
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=frame)))
    monkeypatch.setattr("datasets.load_dataset", loader)
    monkeypatch.setenv("TEST_HF_KEY", "test-only-token")
    login = Mock()
    monkeypatch.setattr("huggingface_hub.login", login)
    cfg = dataset_example(name="WildGuard", mode="huggingface", hf_id="allenai/wildguardmix",
                        hf_config="wildguardtrain", hf_split_configs={"test": "wildguardtest"},
                        hf_api_key="TEST_HF_KEY", require_login=True, data_dir=str(tmp_path))
    ds = cfg.build()
    ds.setup()
    assert [call.args[1] for call in loader.call_args_list] == ["wildguardtrain", "wildguardtest"]
    assert all(call.kwargs["token"] == "test-only-token" for call in loader.call_args_list)
    assert sorted(ds.test()["prompt_harm_label"].tolist()) == [0, 1]
    assert ds.test()["response_refusal_label"].tolist() == [1, 1]
    assert cfg.hf_split_configs == {"test": "wildguardtest"}
    login.assert_called_once_with(token="test-only-token", add_to_git_credential=False)
    ds.setup()
    assert login.call_count == 1


def test_explicit_validation_and_custom_config(tmp_path, monkeypatch):
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=brighter_frame())))
    monkeypatch.setattr("datasets.load_dataset", loader)
    ds = dataset_example(mode="huggingface", hf_id="local/mock", hf_config="common",
                       hf_split_configs={"val": "validation-config"},
                       split_map={"train": "train[:10%]", "test": "test", "val": "validation"},
                       data_dir=str(tmp_path), val_fraction=0.5).build()
    ds.setup()
    assert len(ds.train()) == len(ds.val()) == 10
    assert loader.call_args.args[1] == "validation-config"
    assert loader.call_args.kwargs["split"] == "validation"
    assert loader.call_args_list[0].kwargs["split"] == "train[:10%]"


def test_authentication_errors_before_download(tmp_path, monkeypatch):
    loader = Mock()
    monkeypatch.setattr("datasets.load_dataset", loader)
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN", "MISSING_KEY"):
        monkeypatch.delenv(key, raising=False)
    ds = dataset_example(mode="huggingface", hf_id="local/mock", data_dir=str(tmp_path)).build()
    with pytest.raises(ValueError, match="token is required"):
        ds.setup(require_login=True)
    ds = dataset_example(mode="huggingface", hf_id="local/mock", hf_api_key="MISSING_KEY",
                       data_dir=str(tmp_path)).build()
    with pytest.raises(ValueError, match="MISSING_KEY"):
        ds.setup()
    loader.assert_not_called()


def test_missing_columns_do_not_write_parquet(tmp_path, monkeypatch):
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=pd.DataFrame({"text": ["a"]}))))
    monkeypatch.setattr("datasets.load_dataset", loader)
    ds = dataset_example(mode="huggingface", hf_id="local/mock", data_dir=str(tmp_path)).build()
    with pytest.raises(ValueError, match="Missing dataset columns"):
        ds.setup()
    assert not (tmp_path / "BRIGHTER" / "BRIGHTER-train.parquet").exists()

@pytest.mark.parametrize('required', [False, True])
def test_explicit_token_no_fallback(tmp_path, monkeypatch, required):
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=brighter_frame())))
    login = Mock()
    monkeypatch.setattr('datasets.load_dataset', loader)
    monkeypatch.setattr('huggingface_hub.login', login)
    monkeypatch.setenv('HF_TOKEN', 'ignored-default-token')
    monkeypatch.setenv('CUSTOM_TOKEN', 'configured-token')
    ds = dataset_example(mode='huggingface', hf_id='local/mock', hf_api_key='CUSTOM_TOKEN',
                         require_login=required, data_dir=str(tmp_path)).build()
    ds.setup()
    assert all(call.kwargs['token'] == 'configured-token' for call in loader.call_args_list)
    if required:
        login.assert_called_once_with(token='configured-token', add_to_git_credential=False)
    else:
        login.assert_not_called()


def test_unconfigured_token_does_not_use_default_environment(tmp_path, monkeypatch):
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=brighter_frame())))
    monkeypatch.setattr('datasets.load_dataset', loader)
    monkeypatch.setenv('HF_TOKEN', 'ignored-default-token')
    ds = dataset_example(mode='huggingface', hf_id='local/mock', data_dir=str(tmp_path)).build()
    ds.setup()
    assert all(call.kwargs['token'] is None for call in loader.call_args_list)
