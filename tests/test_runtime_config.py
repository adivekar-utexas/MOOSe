import json
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

import prompt_moose.algorithm
from prompt_moose.config_generator import get_config_generator, _CommentingYamlEmitter
from prompt_moose.data_structures import TaskInstruction
from prompt_moose.prompt_template import PromptTemplate
from prompt_moose.runtime_config import DatasetConfig, LLMConfig, ReasoningLevel, is_decision_model
from tests.dataset_examples import dataset_example, runtime_example


def _instruction_texts(prompt: PromptTemplate) -> dict:
    return {name: value.instructions for name, value in prompt.instruction.items()}


@pytest.mark.parametrize('algo', ['opro', 'textgrad', 'emoprompt'])
@pytest.mark.parametrize('dataset', ['BRIGHTER', 'WildGuard'])
def test_yaml_runtime(tmp_path, algo, dataset):
    g = get_config_generator(algo)()
    config = runtime_example(g, dataset_name=dataset)
    assert 'llm' not in config and 'output' not in config and 'algo_name' not in config
    assert 'steps' not in config['run']
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    source = dataset_example(name=dataset).build()
    rows = {c: ['text', 'text', 'text', 'text', 'text'] for c in source.input_cols}
    rows.update({c: [0, 1, 0, 1, 0] for c in source.gt_cols})
    for split in ['train', 'test']:
        path = tmp_path / (split + '.csv')
        pd.DataFrame(rows).to_csv(path, index=False)
        config['dataset']['path'][split] = str(path)
    config['dataset']['format'] = 'csv'
    config['algorithm']['batch_size'] = 2
    parsed = yaml.safe_load(_CommentingYamlEmitter(g, config).render())
    pools = {r + '_model': Mock() for r in g.llm_roles}
    instance, ctx = g.instantiate(g.from_values(parsed), llms=pools)
    assert instance.steps == 8
    assert 'prompt' not in parsed
    assert 'initial_prompt' not in parsed['algorithm']
    assert 'initial_instructions' in parsed['algorithm']['prompt']
    assert ctx.initial_prompt.prefix == parsed['algorithm']['prompt']['prefix']
    assert ctx.initial_prompt.render_instructions().count(ctx.initial_prompt.prefix) == 1
    for field in ('prompt_prefix', 'evaluation_directive', 'input_col_labels', 'task_output_formats'):
        assert not hasattr(ctx.dataset, field)
    assert len(ctx.dataset.train()) == 4
    assert len(ctx.dataset.val()) == 1
    ctx.dataset.setup()
    artifact = ctx.initial_prompt.save_artifact(str(tmp_path / 'prompts'))
    loaded = PromptTemplate.load_artifact(artifact)
    assert loaded.render_instructions() == ctx.initial_prompt.render_instructions()
    assert loaded.save_artifact(str(tmp_path / 'prompts')) == artifact
    parsed['algorithm']['initial_prompt'] = [artifact] if algo == 'emoprompt' else artifact
    _, restored = g.instantiate(g.from_values(parsed), llms=pools)
    assert restored.initial_prompt.artifact() == loaded.artifact()


def test_required_models_and_single_key(monkeypatch):
    with pytest.raises(ValueError):
        LLMConfig(name='')
    for invalid in ([], ['KEY', 'KEY'], ['KEY', 'not-a-name'], 'not-a-name'):
        with pytest.raises(ValueError):
            LLMConfig(name='openai/mock', api_key_name=invalid)
    assert LLMConfig(name='openai/mock', api_key_name=['KEY']).api_key_name == 'KEY'
    with pytest.raises(ValueError):
        LLMConfig(name='openai/mock', reasoning='unsupported')
    monkeypatch.setenv('MOCK_KEY', 'secret-value')
    pool = Mock()
    factory = Mock(return_value=pool)
    monkeypatch.setattr('slowburn.create_llm', factory)
    cfg = LLMConfig(name='openai/mock', api_key_name='MOCK_KEY', reasoning='high')
    assert cfg.reasoning == ReasoningLevel.HIGH
    assert cfg.build() is pool
    assert factory.call_args.kwargs['api_base'] is None
    assert factory.call_args.kwargs['api_key'] == 'secret-value'
    assert factory.call_args.kwargs['litellm_params'] == {'reasoning_effort': 'high'}
    assert 'secret-value' not in cfg.model_dump_json()


def test_key_list_builds_one_endpoint_per_key(monkeypatch):
    """Each key is its own round-robin endpoint with private call limits; the budget stays role-wide."""
    for index in (1, 2, 3):
        monkeypatch.setenv(f'MOCK_KEY_{index}', f'secret-{index}')
    pool = Mock()
    factory = Mock(return_value=pool)
    monkeypatch.setattr('slowburn.create_llm', factory)
    cfg = LLMConfig(name='openai/mock', api_key_name=['MOCK_KEY_1', 'MOCK_KEY_2', 'MOCK_KEY_3'],
                    max_concurrent=4, max_calls_5h=100, budget_5h_usd=2.0)
    assert cfg.build() is pool
    kwargs = factory.call_args.kwargs
    assert kwargs['api_key'] is None
    endpoints = kwargs['endpoints']
    assert [e['endpoint_id'] for e in endpoints] == ['MOCK_KEY_1', 'MOCK_KEY_2', 'MOCK_KEY_3']
    assert [e['api_key'] for e in endpoints] == ['secret-1', 'secret-2', 'secret-3']
    assert all(e['limits']['concurrency'] == 4 for e in endpoints)
    assert endpoints[0]['limits']['requests'][0] is not endpoints[1]['limits']['requests'][0]
    assert len(kwargs['limits']['budget']) == 1
    assert pool._moose_model_config['api_key_name'] == ['MOCK_KEY_1', 'MOCK_KEY_2', 'MOCK_KEY_3']
    assert not any(f'secret-{i}' in cfg.model_dump_json() for i in (1, 2, 3))


def test_key_list_requires_every_key(monkeypatch):
    monkeypatch.setenv('MOCK_KEY_1', 'secret-1')
    monkeypatch.delenv('MOCK_KEY_2', raising=False)
    monkeypatch.setattr('slowburn.create_llm', Mock())
    with pytest.raises(ValueError, match='MOCK_KEY_2'):
        LLMConfig(name='openai/mock', api_key_name=['MOCK_KEY_1', 'MOCK_KEY_2']).build()


def test_deepseek_reasoning_via_extra_body(monkeypatch):
    """DeepSeek names must route reasoning_effort through extra_body.

    LiteLLM drops a top-level ``reasoning_effort`` for DeepSeek model names
    (``supports_reasoning`` is False for them and slowburn sets
    ``litellm.drop_params = True``), so the param must bypass the filter via
    ``extra_body`` to reach the endpoint.
    """
    monkeypatch.setenv('MOCK_KEY', 'secret-value')
    pool = Mock()
    factory = Mock(return_value=pool)
    monkeypatch.setattr('slowburn.create_llm', factory)
    cfg = LLMConfig(name='openai/openrouter/deepseek/deepseek-v4-flash',
                    api_key_name='MOCK_KEY', reasoning='none')
    assert cfg.build() is pool
    assert factory.call_args.kwargs['litellm_params'] == {
        'extra_body': {'reasoning_effort': 'none'}}


@pytest.mark.parametrize('model_name', ['typesafe/jev-latest', 'openrouter/typesafe/jev-1.13'])
def test_decision_model_builds_without_reasoning_effort(monkeypatch, model_name):
    """JEV builds through the same slowburn path and limits, minus chat-only params."""
    monkeypatch.setenv('MOCK_KEY', 'secret-value')
    pool = Mock()
    factory = Mock(return_value=pool)
    monkeypatch.setattr('slowburn.create_llm', factory)
    cfg = LLMConfig(name=model_name, api_key_name='MOCK_KEY',
                    api_base='https://proxy.example/typesafe', max_concurrent=7,
                    num_retries=4, max_calls_5h=100, budget_5h_usd=2.0, reasoning='high')
    assert cfg.build() is pool
    kwargs = factory.call_args.kwargs
    assert kwargs['model'] == model_name
    assert kwargs['api_key'] == 'secret-value'
    assert kwargs['api_base'] == 'https://proxy.example/typesafe'
    assert kwargs['num_retries'] == 4
    assert kwargs['limits']['concurrency'] == 7
    assert len(kwargs['limits']['requests']) == 1
    assert len(kwargs['limits']['budget']) == 1
    assert kwargs['litellm_params'] == {}
    assert pool._moose_model_config['name'] == model_name


@pytest.mark.parametrize('model_name, expected', [
    ('typesafe/jev-latest', True),
    ('openrouter/typesafe/jev-1.13', True),
    ('openrouter/openai/gpt-4o-mini', False),
    ('gpt-4o-mini', False),
    ('openai/deepseek-v4-pro-max', False),
    ('openai/mock', False),
])
def test_is_decision_model(model_name, expected):
    assert is_decision_model(model_name=model_name) is expected


def test_openrouter_jev_remains_decision_model_with_price_only_registration(monkeypatch):
    monkeypatch.setattr('litellm.get_model_info', Mock(return_value={'mode': 'chat'}))
    assert is_decision_model(model_name='openrouter/typesafe/jev-1.13') is True


def test_hf_local_mock(monkeypatch, tmp_path):
    for key in ('HF_TOKEN', 'HUGGINGFACE_HUB_TOKEN', 'HUGGING_FACE_HUB_TOKEN'):
        monkeypatch.delenv(key, raising=False)
    frame = pd.DataFrame({'text': ['a'] * 10, **{t: [0] * 10 for t in ['anger', 'fear', 'joy', 'sadness', 'surprise']}})
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=frame)))
    monkeypatch.setattr('datasets.load_dataset', loader)
    ds = dataset_example(mode='huggingface', hf_id='local/mock', data_dir=str(tmp_path)).build()
    assert len(ds.train()) == 8 and len(ds.val()) == 2
    assert loader.call_args.kwargs['token'] is None


def test_artifact_ledger(tmp_path):
    from prompt_moose.observability import ObservabilityManager
    from prompt_moose.algo_builder import AlgorithmBuilder
    prompt = AlgorithmBuilder(dataset=dataset_example().build()).get_initial_prompt()
    ledger = ObservabilityManager(output_dir=str(tmp_path))
    ledger.log_step_start(1)
    ledger.record(key='prompt', value=prompt)
    ledger.log_step_end(1)
    rows = ledger.read_run_logs(str(tmp_path))
    path = tmp_path / rows.iloc[0]['prompt_artifact']
    assert PromptTemplate.load_artifact(str(path)).artifact() == prompt.artifact()


@pytest.mark.parametrize('algo', ['opro', 'textgrad', 'emoprompt'])
@pytest.mark.parametrize('dataset', ['BRIGHTER', 'WildGuard'])
def test_generated_file_native_contract(tmp_path, algo, dataset):
    g = get_config_generator(algo)()
    path = g.generate(filepath=str(tmp_path / 'nested' / 'config.yaml'), dataset_name=dataset, echo=False)
    config = yaml.safe_load(open(path, encoding='utf-8'))
    assert config['algorithm']['name'] == algo
    expected = {entry['task_name'] for entry in config['dataset']['tasks'].values()}
    assert set(config['task_losses']) == expected
    for param in g.runtime_params():
        assert '# ' + param.comment in open(path, encoding='utf-8').read() or param.key.startswith('task_losses.')
    with pytest.raises(ValueError):
        g.load_config(path)  # unfilled required model names
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    with open(path, 'w', encoding='utf-8') as stream:
        yaml.safe_dump(config, stream)
    g.load_config(path)
    _, ctx = g.instantiate_file(path, llms={r + '_model': Mock() for r in g.llm_roles})
    assert ctx.dataset.source.name == dataset


def test_explicit_validation_and_hf_wildguard(tmp_path, monkeypatch):
    frame = pd.DataFrame({'prompt': ['a'] * 5, 'response': ['b'] * 5,
                          'prompt_harm_label': ['harmful'] * 5,
                          'response_harm_label': ['unharmful'] * 5,
                          'response_refusal_label': ['refusal'] * 5})
    loader = Mock(return_value=Mock(to_pandas=Mock(return_value=frame)))
    monkeypatch.setattr('datasets.load_dataset', loader)
    ds = dataset_example(name='WildGuard', mode='huggingface', hf_id='allenai/wildguardmix', hf_config='wildguardtrain', data_dir=str(tmp_path)).build()
    assert ds.test()['response_refusal_label'].tolist() == [1] * 5
    assert loader.call_args.args[1] == 'wildguardtest'
    paths = {}
    for split in ['train', 'val', 'test']:
        path = tmp_path / (split + '.csv')
        frame.to_csv(path, index=False)
        paths[split] = str(path)
    local = dataset_example(name='WildGuard', path=paths, format='csv').build()
    assert len(local.train()) == len(local.val()) == 5


def test_invalid_config_and_overrides():
    g = get_config_generator('opro')()
    c = runtime_example(g, )
    c = g.apply_runtime_overrides(g.from_values(c), {'algorithm.k': '7'})
    c = c.model_dump()
    assert c['algorithm']['k'] == 7
    with pytest.raises(ValueError):
        g.instantiate(g.from_values(c), llms={})
    with pytest.raises(ValueError):
        dataset_example(mode='huggingface')


@pytest.mark.parametrize('algo', ['opro', 'textgrad', 'emoprompt'])
@pytest.mark.parametrize('dataset', ['BRIGHTER', 'WildGuard'])
def test_prompt_overrides_and_prefix_roundtrip(tmp_path, algo, dataset):
    g = get_config_generator(algo)()
    config = runtime_example(g, dataset_name=dataset)
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    ds = dataset_example(name=dataset).build()
    fields = {'prefix': 'CUSTOM PREFIX', 'skeleton': 'CUSTOM SKELETON',
              'evaluation_directive': 'CUSTOM DIRECTIVE',
              'input_col_labels': {c: 'Custom ' + c for c in ds.input_cols},
              'task_output_formats': {t: 'CUSTOM FORMAT' for t in ds.gt_cols},
              'task_output_mappings': {ds.gt_cols[0]: {'custom': 0}}}
    config = g.apply_runtime_overrides(g.from_values(config), {'algorithm.prompt.' + k: v for k, v in fields.items()})
    config = config.model_dump()
    _, ctx = g.instantiate(g.from_values(config), llms={r + '_model': Mock() for r in g.llm_roles})
    prompt = ctx.initial_prompt
    for key, value in fields.items():
        assert getattr(prompt, key) == value
    rendered = prompt.render_instructions()
    for text in ('CUSTOM PREFIX', 'CUSTOM SKELETON', 'CUSTOM DIRECTIVE'):
        assert rendered.count(text) == 1
    assert rendered.count('## Output format') == 1
    assert rendered.count('0 = custom') == 1
    loaded = PromptTemplate.load_artifact(prompt.save_artifact(str(tmp_path)))
    assert loaded.model_dump() == prompt.model_dump()
    assert loaded.render_instructions() == rendered
    assert PromptTemplate(**prompt.model_dump()).prefix == 'CUSTOM PREFIX'
    assert all(t.task_instruction == '' for t in ctx.dataset.tasks)


def test_minimal_dataset_has_no_prompt_requirements():
    from prompt_moose.data_input import Dataset
    from prompt_moose.data_structures import Task
    assert Task(task_name='x', task_description='Target', gt_col='x').task_instruction == ''
    for field in ('prompt_prefix', 'evaluation_directive', 'input_col_labels', 'task_output_formats'):
        assert field not in Dataset.__annotations__
        assert field not in DatasetConfig.model_fields


def test_optimizer_preserves_prompt_structure_offline():
    from prompt_moose.algo_builder import AlgorithmBuilder
    from prompt_moose.prompt_optimizer import LLMBasedOptimizer
    prompt = AlgorithmBuilder(dataset=dataset_example(name='WildGuard').build()).get_initial_prompt()
    pool = Mock()
    pool._prompt_suffix = ''
    pool.call_llm_batch.return_value.result.return_value = [
        {t.task_name: TaskInstruction(instructions='Updated instruction') for t in prompt.tasks}
    ]
    result = LLMBasedOptimizer().optimize(gradients={}, current_prompt=prompt,
                                        tasks=prompt.tasks, llm_pool=pool)
    for field in ('prefix', 'evaluation_directive', 'skeleton', 'input_col_labels',
                  'task_output_formats', 'task_output_mappings'):
        assert getattr(result.new_prompt, field) == getattr(prompt, field)
    assert result.new_prompt.render_instructions().count(prompt.prefix) == 1


def test_prompt_population_defaults_without_experiment_imports():
    from prompt_moose.algo_builder import AlgorithmBuilder
    for name in ('BRIGHTER', 'WildGuard'):
        builder = AlgorithmBuilder(dataset=dataset_example(name=name).build())
        population = builder.initialize_prompt_population(n=6)
        assert len(population) == 6
        assert population[0].instruction != population[1].instruction
        assert population[0].prefix == builder.get_initial_prompt().prefix
        assert population[0].task_output_mappings == builder.get_initial_prompt().task_output_mappings


@pytest.mark.parametrize('algo', ['opro', 'textgrad', 'emoprompt'])
@pytest.mark.parametrize('dataset', ['BRIGHTER', 'WildGuard'])
def test_yaml_tasks_are_1_to_1_dicts(algo, dataset):
    g = get_config_generator(algo)()
    config = runtime_example(g, dataset_name=dataset)
    tasks = config['dataset']['tasks']
    assert isinstance(tasks, dict)
    task_names = list(tasks)
    for name, entry in tasks.items():
        assert {'task_name', 'task_description', 'gt_col', 'output_spec'}.issubset(entry)
        assert entry['task_name'] == name
        assert entry['gt_col'] == name
        assert entry['task_description']
    instructions = config['algorithm']['prompt']['initial_instructions']
    assert isinstance(instructions, list) and len(instructions) == 1
    assert set(instructions[0]) == set(task_names)
    for name in task_names:
        assert instructions[0][name] == f'<Enter your instruction here for {name}>'
    ds = dataset_example(name=dataset, tasks=tasks).build()
    assert [t.task_name for t in ds.tasks] == task_names
    assert ds.gt_cols == task_names
    for task in ds.tasks:
        assert task.task_description


def test_dataset_task_entry_requires_all_fields():
    with pytest.raises(ValueError, match=r"dataset\.tasks\[anger\] is missing required field\(s\): gt_col"):
        DatasetConfig(tasks={'anger': {'task_name': 'anger', 'task_description': 'x'}})
    with pytest.raises(ValueError, match=r"dataset\.tasks\[1\] must be a mapping"):
        DatasetConfig(tasks=[{'task_name': 'anger', 'task_description': 'x', 'gt_col': 'anger'}, 42])
    # task_name missing from the entry is auto-filled from the mapping key.
    entries = DatasetConfig(tasks={'anger': {'task_description': 'x', 'gt_col': 'anger'}}).task_entries()
    assert entries == [{'task_name': 'anger', 'task_description': 'x', 'gt_col': 'anger'}]


def test_instruction_validation_points_at_missing_tasks():
    g = get_config_generator('textgrad')()
    config = runtime_example(g, dataset_name='BRIGHTER')
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    config['algorithm']['prompt']['initial_instructions'] = {'anger': 'Rate anger.'}
    with pytest.raises(ValueError, match=r"algorithm\.prompt\.initial_instructions: missing instruction for task\(s\): fear, joy, sadness, surprise"):
        g.validate_runtime(g.from_values(config))
    config['algorithm']['prompt']['initial_instructions'] = {'anger': 'a', 'fear': 'f', 'joy': 'j',
                                                             'sadness': 's', 'surprise': 'u', 'nope': 'x'}
    with pytest.raises(ValueError, match=r"unexpected task\(s\): nope"):
        g.validate_runtime(g.from_values(config))


def test_instruction_list_seed_index_and_emoprompt_contract():
    g = get_config_generator('emoprompt')()
    config = runtime_example(g, dataset_name='BRIGHTER')
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    config['algorithm']['prompt']['initial_instructions'] = [
        {'anger': 'a1', 'fear': 'f1', 'joy': 'j1', 'sadness': 's1', 'surprise': 'u1'},
        {'anger': 'a2', 'fear': 'f2', 'joy': 'j2', 'nope': 'x'},
    ]
    with pytest.raises(ValueError, match=r"algorithm\.prompt\.initial_instructions\[1\]: missing instruction for task\(s\): sadness, surprise; unexpected task\(s\): nope"):
        g.validate_runtime(g.from_values(config))
    # A list of instruction maps is only meaningful for EmoPrompt.
    other = get_config_generator('textgrad')()
    other_config = runtime_example(other, dataset_name='BRIGHTER')
    for role in other.llm_roles:
        other_config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    other_config['algorithm']['prompt']['initial_instructions'] = [
        {t: f'seed{i} {t}' for t in ('anger', 'fear', 'joy', 'sadness', 'surprise')}
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="only valid for EmoPrompt"):
        other.instantiate(other.from_values(other_config), llms={})
    # A list holding a single map is fine for non-EmoPrompt algorithms.
    other_config['algorithm']['prompt']['initial_instructions'] = [
        {t: f'single {t}' for t in ('anger', 'fear', 'joy', 'sadness', 'surprise')}
    ]
    other_config = other.validate_runtime(other.from_values(other_config)).model_dump()


def test_emoprompt_instruction_maps_seed_population():
    g = get_config_generator('emoprompt')()
    config = runtime_example(g, dataset_name='BRIGHTER')
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    maps = [
        {t: f'seed0 {t}' for t in ('anger', 'fear', 'joy', 'sadness', 'surprise')},
        {t: f'seed1 {t}' for t in ('anger', 'fear', 'joy', 'sadness', 'surprise')},
    ]
    config = g.apply_runtime_overrides(g.from_values(config), {'algorithm.prompt.initial_instructions': maps})
    config = config.model_dump()
    _, ctx = g.instantiate(g.from_values(config), llms={r + '_model': Mock() for r in g.llm_roles})
    assert len(ctx.initial_prompts) == 2
    assert _instruction_texts(ctx.initial_prompt) == maps[0]
    assert _instruction_texts(ctx.initial_prompts[1]) == maps[1]


def test_single_instruction_map_applied_when_deriving_prompt():
    g = get_config_generator('textgrad')()
    config = runtime_example(g, dataset_name='WildGuard')
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    override = {'prompt_harm_label': 'Custom prompt harm instruction.'}
    config = g.apply_runtime_overrides(g.from_values(config), {'algorithm.prompt.initial_instructions': override})
    config = config.model_dump()
    with pytest.raises(ValueError, match="missing instruction for task\\(s\\): response_harm_label, response_refusal_label"):
        g.validate_runtime(g.from_values(config))
    complete = {
        'prompt_harm_label': 'Custom prompt harm instruction.',
        'response_harm_label': 'Custom response harm instruction.',
        'response_refusal_label': 'Custom refusal instruction.',
    }
    config = g.apply_runtime_overrides(g.from_values(config), {'algorithm.prompt.initial_instructions': complete})
    config = config.model_dump()
    _, ctx = g.instantiate(g.from_values(config), llms={r + '_model': Mock() for r in g.llm_roles})
    assert _instruction_texts(ctx.initial_prompt) == complete


def _wildguard_config_with(instructions: dict):
    g = get_config_generator('textgrad')()
    config = runtime_example(g, dataset_name='WildGuard')
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    config['algorithm']['prompt']['task_output_mappings'] = {
        name: entry['mappings'] for name, entry in config['dataset']['tasks'].items()
    }
    config = g.apply_runtime_overrides(g.from_values(config), {'algorithm.prompt.initial_instructions': instructions})
    return g, config.model_dump()


def test_structured_and_string_instructions_mix_with_frozen_label_order():
    g, config = _wildguard_config_with({
        'prompt_harm_label': {
            'instructions': 'Label the user prompt.',
            'criteria': {'unharmful': None, 'harmful': 'Seeks concrete harmful steps.'},
        },
        'response_harm_label': 'Classify the response.',
        'response_refusal_label': {'instructions': 'Classify refusal.'},
    })
    _, ctx = g.instantiate(g.from_values(config), llms={r + '_model': Mock() for r in g.llm_roles})
    harm = ctx.initial_prompt.instruction['prompt_harm_label']
    assert harm.instructions == 'Label the user prompt.'
    assert list(harm.criteria.items()) == [('harmful', 'Seeks concrete harmful steps.'), ('unharmful', None)]
    assert ctx.initial_prompt.instruction['response_harm_label'].instructions == 'Classify the response.'


def test_structured_instruction_unknown_label_names_frozen_labels():
    g, config = _wildguard_config_with({
        'prompt_harm_label': {'instructions': 'x', 'criteria': {'dangerous': 'y'}},
        'response_harm_label': 'r',
        'response_refusal_label': 'f',
    })
    with pytest.raises(ValueError, match="'dangerous'.*Frozen labels"):
        g.instantiate(g.from_values(config), llms={r + '_model': Mock() for r in g.llm_roles})


def test_structured_instruction_rejects_unknown_keys():
    g, config = _wildguard_config_with({
        'prompt_harm_label': {'instructions': 'x', 'type': 'choice'},
        'response_harm_label': 'r',
        'response_refusal_label': 'f',
    })
    with pytest.raises(ValueError, match=r"prompt_harm_label\]: expected keys \['instructions', 'criteria'\]"):
        g.validate_runtime(g.from_values(config))


def test_emoprompt_single_map_seeds_population():
    g = get_config_generator('emoprompt')()
    config = runtime_example(g, dataset_name='BRIGHTER')
    for role in g.llm_roles:
        config['algorithm'][role + '_llm']['name'] = 'openai/mock'
    single = {t: f'only {t}' for t in ('anger', 'fear', 'joy', 'sadness', 'surprise')}
    config = g.apply_runtime_overrides(g.from_values(config), {'algorithm.prompt.initial_instructions': [single]})
    config = config.model_dump()
    _, ctx = g.instantiate(g.from_values(config), llms={r + '_model': Mock() for r in g.llm_roles})
    assert len(ctx.initial_prompts) == (config['algorithm']['seed_population_size'] or config['algorithm']['population_size'])
    assert all(_instruction_texts(s) == single for s in ctx.initial_prompts)
