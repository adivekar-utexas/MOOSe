import pytest
import yaml

import prompt_moo.algorithm
from prompt_moo.cli import main
from prompt_moo.config_generator import ALGORITHM_GENERATORS, get_config_generator
from prompt_moo.runtime_config import DatasetConfig


@pytest.mark.parametrize('mode', ['hf', 'file'])
def test_dataset_cli(tmp_path, mode):
    path = tmp_path / 'dataset.yaml'
    assert main(['gen-dataset-config', '--' + mode, '--path', str(path)]) == 0
    config = yaml.safe_load(path.read_text())
    dataset = config['dataset']
    assert set(config) == {'dataset', 'task_losses'}
    assert 'setup' in dataset and 'seed' in dataset['setup']
    assert ('require_login' in dataset['setup']) == (mode == 'hf')
    assert ('hf_id' in dataset['setup']) == (mode == 'hf')
    assert ('path' in dataset['setup']) == (mode == 'file')
    built = DatasetConfig(**dataset).build()
    assert built.gt_cols == ['target']
    assert config['task_losses'] == {'target': 'accuracy'}
    with pytest.raises(SystemExit):
        main(['gen-dataset-config', '--' + mode, '--path', str(path)])


@pytest.mark.parametrize('alias', sorted(ALGORITHM_GENERATORS))
def test_all_algorithms_generate_separate_sections(tmp_path, alias):
    prompt = tmp_path / 'prompt.yaml'
    algo = tmp_path / 'algo.yaml'
    main(['gen-prompt-config', '--' + alias, '--path', str(prompt)])
    main(['gen-algo-config', '--' + alias, '--path', str(algo),
          '--dataset-path', 'dataset.yaml', '--initial-prompt-path', 'prompt.yaml'])
    p = yaml.safe_load(prompt.read_text())
    a = yaml.safe_load(algo.read_text())
    assert set(p) == {'prompt'}
    assert set(a) == {'algorithm', 'run'}
    assert 'prompt' not in a['algorithm']
    assert a['algorithm']['dataset'] == a['algorithm']['task_losses'] == 'dataset.yaml'
    assert a['algorithm']['initial_prompt'] == 'prompt.yaml'
    assert a['algorithm']['name'] == get_config_generator(alias).algo_name
    expected = {param.key.removeprefix('algorithm.prompt.') for param in get_config_generator(alias).runtime_params()
                if param.key.startswith('algorithm.prompt.')}
    assert set(p['prompt']) == expected
    assert '# ' in prompt.read_text() and '# ' in algo.read_text()
