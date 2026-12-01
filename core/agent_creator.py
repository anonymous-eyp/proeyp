"""Register an enterprise agent manually or generate its prompt from a source file."""
from uuid import uuid4
from utils.config_loader import Settings
from utils.utils import stable_company_id
from knowledge.knowledge_updater import read_json, write_json

def register_agent(company_name, system_prompt, settings=None):
    settings = settings or Settings.from_env()
    if not company_name.strip() or not system_prompt.strip():
        raise ValueError('company_name and system_prompt are required')
    agents = read_json(settings.agent_file) if settings.agent_file.exists() else {}
    previous = next((a for a in agents.values() if a['company_name'] == company_name), None)
    aid = previous['agent_id'] if previous else str(uuid4())
    info = {'company_name': company_name, 'company_id': stable_company_id(company_name),
            'agent_id': aid, 'agent_init_prompt': system_prompt}
    agents[aid] = info
    write_json(settings.agent_file, agents)
    companies = read_json(settings.company_file) if settings.company_file.exists() else {}
    companies[company_name] = {'company_id': info['company_id'], 'agent_id': aid}
    write_json(settings.company_file, companies)
    return info

class AgentCreator:
    def __init__(self, prompt_generate_model_name, api_key, settings=None):
        self.model_name = prompt_generate_model_name
        self.api_key = api_key
        self.settings = settings or Settings.from_env()

    def create_agent(self, init_doc_path, company_name):
        from .prompt_generator import CompanyAgentPromptGeneratorByZhipuAI
        generator = CompanyAgentPromptGeneratorByZhipuAI(self.model_name, self.api_key, company_name)
        return register_agent(company_name, generator.generate_agent_prompt_by_txt(init_doc_path), self.settings)
