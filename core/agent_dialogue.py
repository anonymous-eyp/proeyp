"""Enterprise agent with Selective knowledge retrieval and optional web-only mode."""
import json
import os
from uuid import uuid4
from utils.config_loader import Settings

class AgentDialogue:
    def __init__(self, agent_id, is_knowledge_base=True, is_web_search=False,
                 llm_provider='deepseek', llm_override=None, vector_db_override=None,
                 retrieval_observer=None, as_of=None, settings=None):
        self.settings = settings or Settings.from_env()
        with self.settings.agent_file.open(encoding='utf-8') as stream:
            agents = json.load(stream)
        if agent_id not in agents:
            raise ValueError('Unknown agent_id; register the agent or edit agent.json')
        info = agents[agent_id]
        self.agent_id = agent_id
        self.company_name = info['company_name']
        self.system_prompt = info['agent_init_prompt']
        self.thread_id = str(uuid4())
        self._policy_view = None
        self.llm = llm_override if llm_override is not None else self._model(llm_provider)
        from langchain.tools import tool
        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver
        self.memory = InMemorySaver()
        self.tools = []
        if is_knowledge_base:
            if vector_db_override is not None:
                self.vector_db = vector_db_override
            else:
                from knowledge.knowledge_updater import SelectiveKnowledgeBase
                self._policy_view = SelectiveKnowledgeBase(settings=self.settings).view(self.company_name, as_of=as_of)
                self.vector_db = self._policy_view
            @tool(response_format='content_and_artifact')
            def retrieve_context(query: str):
                """Retrieve enterprise information relevant to the current question."""
                docs = self.vector_db.similarity_search(query, k=self.settings.top_k)
                serialized = '\n\n'.join(f'Source: {d.metadata}\nContent: {d.page_content}' for d in docs)
                if retrieval_observer is not None:
                    retrieval_observer(query, docs, serialized)
                return serialized, docs
            self.tools.append(retrieve_context)
        elif is_web_search:
            from langchain_community.tools import BraveSearch
            secret = os.getenv('BRAVESEARCH_API_KEY') or os.getenv('BraveSearch_API_KEY')
            if not secret:
                raise ValueError('Set BRAVESEARCH_API_KEY for web-only mode')
            brave = BraveSearch.from_api_key(api_key=secret, search_kwargs={'count': 10})
            counter = {'n': 0}
            @tool
            def brave_search(query: str):
                """Search public information with a maximum of one call per question."""
                counter['n'] += 1
                if counter['n'] > 1:
                    return [{'title': '[搜索预算超支]', 'link': '', 'snippet': '请使用已取得的搜索结果回答。'}]
                raw = brave.invoke(query)
                data = json.loads(raw) if isinstance(raw, str) else raw
                return [{'title': r.get('title', ''), 'link': r.get('link', r.get('url', '')),
                         'snippet': r.get('snippet', r.get('description', ''))} for r in data]
            self._web_counter = counter
            self.tools.append(brave_search)
        self.agent = create_agent(model=self.llm, tools=self.tools, system_prompt=self.system_prompt,
                                  checkpointer=self.memory)

    def _model(self, provider):
        if provider == 'deepseek':
            from langchain_deepseek import ChatDeepSeek
            key = os.getenv('DEEPSEEK_API_KEY')
            if not key:
                raise ValueError('Set DEEPSEEK_API_KEY in .env')
            return ChatDeepSeek(model=self.settings.model, api_key=key, api_base=self.settings.api_base,
                                temperature=self.settings.temperature, max_tokens=self.settings.answer_max_tokens,
                                timeout=120, max_retries=0)
        if provider == 'openai':
            from langchain_openai import ChatOpenAI
            if not os.getenv('OPENAI_MODEL') or not os.getenv('OPENAI_API_KEY'):
                raise ValueError('Set OPENAI_MODEL and OPENAI_API_KEY for this optional provider')
            return ChatOpenAI(model=os.environ['OPENAI_MODEL'], api_key=os.environ['OPENAI_API_KEY'],
                              base_url=os.getenv('OPENAI_BASE_URL') or 'https://api.openai.com/v1',
                              timeout=120, max_retries=0)
        if provider == 'zhipuai':
            from langchain_community.chat_models import ChatZhipuAI
            if not os.getenv('GLM_MODEL') or not os.getenv('GLM_API_KEY'):
                raise ValueError('Set GLM_MODEL and GLM_API_KEY for this optional provider')
            return ChatZhipuAI(model=os.environ['GLM_MODEL'], api_key=os.environ['GLM_API_KEY'])
        raise ValueError('Unsupported provider: ' + provider)

    def get_response(self, user_message, thread_id=None):
        if isinstance(user_message, str):
            question = user_message
            payload = {'messages': [{'role': 'user', 'content': question}]}
        else:
            payload = user_message if isinstance(user_message, dict) else {'messages': user_message}
            question = ''
            for message in reversed(payload['messages']):
                role = message.get('role') if isinstance(message, dict) else getattr(message, 'type', None)
                if role in ['user', 'human']:
                    question = message['content'] if isinstance(message, dict) else message.content
                    break
        if self._policy_view is not None:
            self._policy_view.set_question(question)
        elif hasattr(self.vector_db if hasattr(self, 'vector_db') else None, 'set_question'):
            self.vector_db.set_question(question)
        if hasattr(self, '_web_counter'):
            self._web_counter['n'] = 0
        return self.agent.invoke(payload, config={'configurable': {'thread_id': thread_id or self.thread_id},
                                                  'recursion_limit': 25})

    def ask(self, question, thread_id=None):
        result = self.get_response(question, thread_id=thread_id)
        return result['messages'][-1].content
