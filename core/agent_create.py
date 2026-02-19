import os
import sys
import json
from uuid import uuid4
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from core.prompt_generator import CompanyAgentPromptGeneratorByZhipuAI
from utils.utils import company_name_to_company_id

AGENT_FILE = "./agent.json"


class AgentCreator:
    def __init__(self, prompt_generate_model_name: str, api_key: str):
        self.prompt_generate_model_name = prompt_generate_model_name
        self.api_key = api_key
        self.agent_id = str(uuid4())

    def create_agent(self, init_doc_path, company_name):
        self.company_id = company_name_to_company_id(company_name)
        self.prompt_generator = CompanyAgentPromptGeneratorByZhipuAI(
            self.prompt_generate_model_name, self.api_key, company_name
        )
        init_prompt = self.prompt_generator.generate_agent_prompt_by_txt(
            init_doc_path
        )

        agent_info = {
            "company_name": company_name,
            "company_id": self.company_id,
            "agent_id": self.agent_id,
            "agent_init_prompt": init_prompt,
        }

        self._save_agent_to_file(agent_info)
        return agent_info

    def _save_agent_to_file(self, agent_info):
        if os.path.exists(AGENT_FILE):
            with open(AGENT_FILE, "r", encoding="utf-8") as f:
                agents = json.load(f)
        else:
            agents = {}

        agents[agent_info["agent_id"]] = agent_info

        with open(AGENT_FILE, "w", encoding="utf-8") as f:
            json.dump(agents, f, indent=4, ensure_ascii=False)


def agent_create_batch(
    prompt_generate_model_name: str,
    api_key: str,
    all_company_info_path="./company_info.json",
    file_company_init_knowledge_paths_root="./data",
):

    try:
        with open(all_company_info_path, "r", encoding="utf-8") as f:
            company_info = json.load(f)
    except FileNotFoundError:
        print(f"Error: Company info file not found {all_company_info_path}")
        return
    except json.JSONDecodeError:
        print(
            f"Error: Invalid JSON format in company info file {all_company_info_path}"
        )
        return

    for company_name, _ in company_info.items():
        agentcreator = AgentCreator(prompt_generate_model_name, api_key)

        print(f"\nProcessing company: {company_name}")

        file_company_init_knowledge_paths = (
            f"{file_company_init_knowledge_paths_root}/{company_name}"
        )

        if not os.path.isdir(file_company_init_knowledge_paths):
            print(
                f"Error: '{file_company_init_knowledge_paths}' is not a valid directory"
            )
        else:
            for filename in os.listdir(file_company_init_knowledge_paths):
                if filename == "official_website_info.txt":
                    company_info_path = os.path.join(
                        file_company_init_knowledge_paths, filename
                    )
                    agentcreator.create_agent(
                        company_info_path, company_name
                    )
                    break
