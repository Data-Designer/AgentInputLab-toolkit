"""Local provider bindings must not initialize a second public API client."""
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from workers.official_arenas.providers.toolsandbox import _intervened_agent, _tracked_user


@pytest.mark.parametrize("timeouts", [{}, {"agent_timeout_seconds": 31, "environment_timeout_seconds": 73.5}])
def test_local_agent_and_simulator_do_not_need_global_openai_credentials(timeouts):
    class DefaultClientRole:
        def __init__(self):
            raise AssertionError('unused upstream default client must not initialize')

    clients=[]
    def client(**kwargs):
        clients.append(kwargs)
        return SimpleNamespace(**kwargs)
    modules={name:ModuleType(name) for name in (
        'openai','tool_sandbox','tool_sandbox.common','tool_sandbox.roles',
        'tool_sandbox.common.execution_context','tool_sandbox.common.message_conversion',
        'tool_sandbox.roles.openai_api_agent','tool_sandbox.roles.openai_api_user')}
    modules['openai'].OpenAI=client
    modules['tool_sandbox.common.execution_context'].RoleType=SimpleNamespace()
    modules['tool_sandbox.common.message_conversion'].Message=object
    modules['tool_sandbox.roles.openai_api_agent'].OpenAIAPIAgent=DefaultClientRole
    modules['tool_sandbox.roles.openai_api_user'].OpenAIAPIUser=DefaultClientRole
    config={'agent_model':'local-agent','agent_base_url':'http://127.0.0.1:9001/v1',
        'agent_key_env':'LOCAL_ONLY_KEY','user_model':'local-user',
        'user_base_url':'http://127.0.0.1:9002/v1','user_key_env':'LOCAL_ONLY_KEY', **timeouts}
    with patch.dict('sys.modules',modules), patch.dict('os.environ',{'LOCAL_ONLY_KEY':'local-dummy'},clear=True):
        agent=_intervened_agent({},config,seed=17,budget={})
        user=_tracked_user(config,seed=17,budget={})
    assert len(clients)==2
    assert [c['base_url'] for c in clients]==[config['agent_base_url'],config['user_base_url']]
    assert all(c['max_retries']==0 and c['api_key']=='local-dummy' for c in clients)
    assert agent.openai_client.base_url!=user.openai_client.base_url
    if timeouts:
        assert [c['timeout'] for c in clients] == [31, 73.5]
    else:
        assert all('timeout' not in c for c in clients)


def test_live_history_optimizer_and_agent_share_one_budget_and_usage():
    from copy import deepcopy

    requests = []
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    def create(**kwargs):
        requests.append(kwargs)
        return response

    class Transform:
        def transform(self, messages, **kwargs):
            assert kwargs["remaining_budget"] == {"max_model_calls": 8, "max_output_tokens": 4096}
            return {"messages": messages, "usage": {"model_calls": 1, "output_tokens": 4}}

    modules = {name: ModuleType(name) for name in (
        'openai', 'tool_sandbox', 'tool_sandbox.common', 'tool_sandbox.roles',
        'tool_sandbox.common.execution_context', 'tool_sandbox.common.message_conversion',
        'tool_sandbox.roles.openai_api_agent')}
    modules['openai'].OpenAI = lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    modules['tool_sandbox.common.execution_context'].RoleType = SimpleNamespace()
    modules['tool_sandbox.common.message_conversion'].Message = object
    modules['tool_sandbox.roles.openai_api_agent'].OpenAIAPIAgent = object
    config = {'agent_model': 'local-agent', 'agent_base_url': 'http://127.0.0.1:9001/v1',
              'agent_key_env': 'LOCAL_ONLY_KEY'}
    budget = {'model_calls': 0, 'output_tokens': 0, 'max_model_calls': 8,
              'max_output_tokens': 4096, 'max_output_tokens_per_call': 512,
              'max_tool_calls': 8, 'tool_calls': 0, 'hard_stops': 0}
    messages = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'query'}]
    original = deepcopy(messages)
    with patch.dict('sys.modules', modules), patch.dict('os.environ', {'LOCAL_ONLY_KEY': 'fixture'}, clear=True):
        agent = _intervened_agent({'query': 'query'}, config, seed=17, budget=budget, history_transform=Transform())
        assert agent.model_inference(messages, []) is response
    assert messages == original
    assert budget['model_calls'] == agent.usage['model_calls'] == 2
    assert budget['output_tokens'] == agent.usage['output_tokens'] == 9
    assert len(requests) == 1 and requests[0]['max_tokens'] == 512


@pytest.mark.parametrize('options', [{}, {'agent_extra_body': {'top_p': 0.9},
    'environment_extra_body': {'top_p': 0.8, 'chat_template_kwargs': {'enable_thinking': True}}},
    {'agent_extra_body_mode': 'replace', 'environment_extra_body_mode': 'replace'},
    {'agent_extra_body_mode': 'replace', 'agent_extra_body': {'thinking': {'type': 'disabled'}},
     'environment_extra_body_mode': 'replace', 'environment_extra_body': {'top_p': 0.8}}])
def test_agent_and_user_normalize_opaque_ids_without_new_calls_or_budget_changes(options):
    from copy import deepcopy

    requests = []
    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            tool_calls=[SimpleNamespace(id='chatcmpl-tool-abc', type='function',
                function=SimpleNamespace(name='get_cellular_service_status', arguments='{}'))]))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))

    modules = {name: ModuleType(name) for name in (
        'openai', 'tool_sandbox', 'tool_sandbox.common', 'tool_sandbox.roles',
        'tool_sandbox.common.execution_context', 'tool_sandbox.common.message_conversion',
        'tool_sandbox.roles.openai_api_agent', 'tool_sandbox.roles.openai_api_user')}
    modules['openai'].OpenAI = lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    modules['tool_sandbox.common.execution_context'].RoleType = SimpleNamespace()
    modules['tool_sandbox.common.message_conversion'].Message = object
    modules['tool_sandbox.roles.openai_api_agent'].OpenAIAPIAgent = object
    modules['tool_sandbox.roles.openai_api_user'].OpenAIAPIUser = object
    config = {'agent_model': 'agent', 'agent_base_url': 'http://127.0.0.1:9001/v1',
        'agent_key_env': 'LOCAL_ONLY_KEY', 'user_model': 'user',
        'user_base_url': 'http://127.0.0.1:9002/v1', 'user_key_env': 'LOCAL_ONLY_KEY', **options}
    original_budget = {'model_calls': 0, 'output_tokens': 0, 'max_model_calls': 8,
        'max_output_tokens': 4096, 'max_output_tokens_per_call': 512,
        'max_tool_calls': 8, 'tool_calls': 0, 'hard_stops': 0}
    agent_budget = deepcopy(original_budget)
    user_budget = deepcopy(original_budget)
    tools = [{'type': 'function', 'function': {'name': 'get_cellular_service_status'}}]
    with patch.dict('sys.modules', modules), patch.dict('os.environ', {'LOCAL_ONLY_KEY': 'fixture'}, clear=True):
        agent = _intervened_agent({'query': 'query'}, config, seed=17, budget=agent_budget)
        user = _tracked_user(config, seed=1000017, budget=user_budget)
        for role in (agent, user):
            response = role.model_inference([{'role': 'user', 'content': 'query'}], tools)
            assert response.choices[0].message.tool_calls[0].id.isidentifier()
            assert role.compatibility_repairs[0]['original_id'] == 'chatcmpl-tool-abc'
            assert role.usage['model_calls'] == 1 and role.usage['output_tokens'] == 5
    assert len(requests) == 2
    assert [request['seed'] for request in requests] == [17, 1000017]
    assert all(request['max_tokens'] == 512 for request in requests)
    for request, field in zip(requests, ('agent_extra_body', 'environment_extra_body'), strict=True):
        inherited = {} if options.get(field + '_mode') == 'replace' else {
            'chat_template_kwargs': {'enable_thinking': False}}
        assert request['extra_body'] == {**inherited, **options.get(field, {})}
    assert agent_budget['model_calls'] == user_budget['model_calls'] == 1
    assert agent_budget['output_tokens'] == user_budget['output_tokens'] == 5
    assert agent_budget['tool_calls'] == 1 and user_budget['tool_calls'] == 0


@pytest.mark.parametrize("role_name", ["agent", "user"])
@pytest.mark.parametrize("has_usage", [True, False])
def test_received_response_is_charged_even_if_local_tool_id_conversion_fails(monkeypatch, role_name, has_usage):
    from workers.official_arenas.providers import toolsandbox as provider

    class ConversionError(Exception):
        pass

    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=None))],
        usage=SimpleNamespace(prompt_tokens=13, completion_tokens=9) if has_usage else None,
    )
    received = []

    def create(**kwargs):
        received.append(kwargs)
        return response

    def conversion(value):
        assert value is response
        raise ConversionError("post-response ToolSandbox conversion failed")

    monkeypatch.setattr(provider, "_normalize_tool_call_ids", conversion)
    modules = {name: ModuleType(name) for name in (
        'openai', 'tool_sandbox', 'tool_sandbox.common', 'tool_sandbox.roles',
        'tool_sandbox.common.execution_context', 'tool_sandbox.common.message_conversion',
        'tool_sandbox.roles.openai_api_agent', 'tool_sandbox.roles.openai_api_user')}
    modules['openai'].OpenAI = lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    modules['tool_sandbox.common.execution_context'].RoleType = SimpleNamespace()
    modules['tool_sandbox.common.message_conversion'].Message = object
    modules['tool_sandbox.roles.openai_api_agent'].OpenAIAPIAgent = object
    modules['tool_sandbox.roles.openai_api_user'].OpenAIAPIUser = object
    config = {f'{role_name}_model': role_name,
        f'{role_name}_base_url': 'http://127.0.0.1:9001/v1', f'{role_name}_key_env': 'LOCAL_ONLY_KEY'}
    budget = {'model_calls': 0, 'output_tokens': 0, 'max_model_calls': 8,
        'max_output_tokens': 4096, 'max_output_tokens_per_call': 512,
        'max_tool_calls': 8, 'tool_calls': 0, 'hard_stops': 0}
    messages = [{'role': 'user', 'content': 'fixture'}]
    with patch.dict('sys.modules', modules), patch.dict('os.environ', {'LOCAL_ONLY_KEY': 'fixture'}, clear=True):
        bind = _intervened_agent if role_name == 'agent' else _tracked_user
        args = ({'query': 'fixture'}, config) if role_name == 'agent' else (config,)
        role = bind(*args, seed=17, budget=budget)
        with pytest.raises(ConversionError):
            role.model_inference(messages, [])
    assert len(received) == budget['model_calls'] == role.usage['model_calls'] == 1
    assert role.usage['unpriced_model_calls'] == (not has_usage)
    assert role.usage['input_tokens'] == (13 if has_usage else 0)
    assert budget['output_tokens'] == role.usage['output_tokens'] == (9 if has_usage else 0)


def test_user_protocol_failure_does_not_echo_tool_name_or_arguments():
    from workers.official_arenas.protocol import OfficialArenaError

    name = "private_fixture_value"
    arguments = '{"text":"synthetic confidential task data"}'
    calls = [SimpleNamespace(id="fixture_1", function=SimpleNamespace(name=name, arguments=arguments))]
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=calls))],
                               usage=SimpleNamespace(prompt_tokens=20, completion_tokens=6))
    requests = []

    def create(**kwargs):
        requests.append(kwargs)
        return response

    class NativeUser:
        def respond(self, ending_index=None):
            result = self.model_inference([{'role': 'user', 'content': 'fixture'}], None)
            assert not result.choices[0].message.tool_calls

    modules = {name: ModuleType(name) for name in (
        'openai', 'tool_sandbox', 'tool_sandbox.common', 'tool_sandbox.roles',
        'tool_sandbox.common.execution_context', 'tool_sandbox.common.message_conversion',
        'tool_sandbox.roles.openai_api_user')}
    modules['openai'].OpenAI = lambda **kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    modules['tool_sandbox.common.execution_context'].RoleType = SimpleNamespace()
    modules['tool_sandbox.common.message_conversion'].Message = object
    modules['tool_sandbox.roles.openai_api_user'].OpenAIAPIUser = NativeUser
    config = {'user_model': 'user', 'user_base_url': 'http://127.0.0.1:9002/v1', 'user_key_env': 'LOCAL_ONLY_KEY'}
    budget = {'model_calls': 0, 'output_tokens': 0, 'max_model_calls': 8,
              'max_output_tokens': 4096, 'max_output_tokens_per_call': 512, 'hard_stops': 0}
    with patch.dict('sys.modules', modules), patch.dict('os.environ', {'LOCAL_ONLY_KEY': 'fixture'}, clear=True):
        user = _tracked_user(config, seed=1000017, budget=budget)
        with pytest.raises(OfficialArenaError, match="unsupported tools without an advertised schema") as exc:
            user.respond()
    assert name not in str(exc.value) and "confidential task data" not in str(exc.value)
    assert len(requests) == user.usage["model_calls"] == 1
    assert user.usage["input_tokens"] == 20 and user.usage["output_tokens"] == 6
    assert not user.compatibility_repairs and budget["hard_stops"] == 0
    assert calls[0].function.name == name and calls[0].function.arguments == arguments
