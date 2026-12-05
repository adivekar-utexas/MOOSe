import pytest
import yaml

import prompt_moose.algorithm
from prompt_moose.cli import main
from prompt_moose.config_generator import ALGORITHM_GENERATORS, get_config_generator
from prompt_moose.runtime_config import DatasetConfig


@pytest.mark.parametrize('mode', ['hf', 'file'])
def test_dataset_cli(tmp_path, mode):
    path = tmp_path / 'dataset.yaml'
    assert main(['init', 'dataset', '--' + mode, '--path', str(path)]) == 0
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
        main(['init', 'dataset', '--' + mode, '--path', str(path)])


@pytest.mark.parametrize('arguments', [[], ['--hf', '--file'], ['--hf']])
def test_dataset_cli_rejects_invalid_arguments(tmp_path, arguments):
    with pytest.raises(SystemExit) as exc:
        main(['init', 'dataset', *arguments])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_dataset_generation_does_not_select_algorithm(tmp_path, monkeypatch):
    from prompt_moose.config_generator import generate_dataset_config

    def reject_algorithm(*args, **kwargs):
        raise AssertionError('Dataset generation must not select an algorithm')

    monkeypatch.setattr('prompt_moose.config_generator.get_config_generator', reject_algorithm)
    path = tmp_path / 'dataset.yaml'
    generate_dataset_config(filepath=path, mode='hf')
    assert main(['init', 'dataset', '--hf', '--path', str(path), '--overwrite']) == 0
    assert 'opro' not in path.read_text()


@pytest.mark.parametrize('prefix', [[], ['init', 'dataset']])
def test_dataset_command_module_and_overwrite(tmp_path, prefix):
    from prompt_moose.cli.init_dataset import main as dataset_main

    path = tmp_path / 'nested' / 'dataset.yaml'
    assert dataset_main([*prefix, '--hf', f'--path={path}']) == 0
    assert dataset_main([*prefix, '--file', f'--path={path}', '--overwrite']) == 0
    assert yaml.safe_load(path.read_text())['dataset']['mode'] == 'file'


@pytest.mark.parametrize('error_type', [OSError, ValueError, KeyError])
def test_dataset_command_reports_generation_errors(monkeypatch, capsys, error_type):
    from prompt_moose.cli import init_dataset

    error = error_type('generation failed')

    def fail(args):
        raise error

    monkeypatch.setattr(init_dataset, 'generate', fail)
    with pytest.raises(SystemExit) as exc:
        init_dataset.main(['--hf', '--path', 'dataset.yaml'])
    assert exc.value.code == 2
    assert exc.value.__cause__ is error
    assert capsys.readouterr().err == f'moose init dataset: error: {error}\n'


@pytest.mark.parametrize('alias', sorted(ALGORITHM_GENERATORS))
def test_all_algorithms_generate_separate_sections(tmp_path, alias):
    prompt = tmp_path / 'prompt.yaml'
    algo = tmp_path / 'algo.yaml'
    main(['init', 'prompt', '--path', str(prompt)])
    # CLI selectors are kebab-case: emo_prompt is selected with --emo-prompt.
    main(['init', 'expt', '--' + alias.replace('_', '-'), '--path', str(algo),
          '--dataset-path', 'dataset.yaml', '--initial-prompt-path', 'prompt.yaml'])
    p = yaml.safe_load(prompt.read_text())
    a = yaml.safe_load(algo.read_text())
    assert set(p) == {'prompt'}
    assert set(a) == {'name', 'train', 'eval', 'infer', 'dataset', 'prompt', 'run'}
    assert a['eval']['pareto'] == {'pareto_sample_size': None, 'max_sampled_combinations': 10000,
                           'metrics': None, 'reference_point': None}
    assert a['infer'] == {'task_llm': None, 'infer_size': None, 'seed': 42}
    assert 'prompt' not in a['train']
    assert a['dataset'] == 'dataset.yaml'
    assert a['prompt'] == 'prompt.yaml'
    assert a['name'] == get_config_generator(alias).algo_name
    assert p == get_config_generator(alias).prompt_config()
    assert p['prompt']['initial_instruction'] == {0: {'target': {
        'instructions': '<Enter your instruction here for target>', 'criteria': {'0': None, '1': None}}}}
    assert a['train']['cfg_prompt_ids'] is None
    assert '# ' in prompt.read_text() and '# ' in algo.read_text()
