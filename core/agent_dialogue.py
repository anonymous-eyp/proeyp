import os
import sys
import json
from datetime import datetime
from typing import List, Dict, Any
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import convert_to_openai_messages
from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatZhipuAI
from langchain_community.tools import BraveSearch

from knowledge.vector_db_manager import VectorDBManager
from utils.utils import company_name_to_agent_id
from dotenv import load_dotenv

load_dotenv()

deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
openai_api_key = os.getenv("OPENAI_API_KEY")
zhipuai_api_key = os.getenv("GLM_API_KEY")
bravesearch_api_key = os.getenv("BraveSearch_API_KEY")

VECTORDB_SIMILARITY_SEARCH_K = 4
SEARCH_K = 10
MAX_SEARCH_CALLS = 1
RECURSION_LIMIT = 20


def save_to_jsonl(response: dict, file_path: str = "./outputs/agent_responses.jsonl"):
    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "a", encoding="utf-8") as f:
        json.dump(response, f, ensure_ascii=False)
        f.write("\n")


class AgentDialogue:
    def __init__(
        self,
        agent_id: str,
        is_knowledge_base: bool = True,
        is_web_search: bool = False,
        llm_provider: str = "deepseek",
    ):

        self.agent_id = agent_id

        with open("./agent.json", "r", encoding="utf-8") as f:
            agents = json.load(f)

        if agent_id not in agents:
            raise ValueError(f"Agent ID {agent_id} not found")

        agent_info = agents[agent_id]

        self.system_prompt = agent_info["agent_init_prompt"]
        self.company_name = agent_info["company_name"]

        if llm_provider == "deepseek":
            self.llm = ChatDeepSeek(
                model="deepseek-chat",
                api_key=deepseek_api_key,
            )
        elif llm_provider == "openai":
            self.llm = ChatOpenAI(
                model="gpt-5",
                api_key=openai_api_key,
            )
        elif llm_provider == "zhipuai":
            self.llm = ChatZhipuAI(
                model="glm-4.5",
                api_key=zhipuai_api_key,
            )
        else:
            raise ValueError("Unsupported LLM provider")

        self.memory = InMemorySaver()
        self.tools = []

        if is_knowledge_base:
            self.vector_db_manager = VectorDBManager()
            self.vector_db = self.vector_db_manager.load_existing_db(
                self.company_name
            )

            @tool(response_format="content_and_artifact")
            def retrieve_context(query: str):
                retrieved_docs = self.vector_db.similarity_search(
                    query, k=VECTORDB_SIMILARITY_SEARCH_K
                )
                serialized = "\n\n".join(
                    (
                        f"Source: {doc.metadata}\nContent: {doc.page_content}"
                    )
                    for doc in retrieved_docs
                )

                print("Retrieved content:", serialized)

                return serialized, retrieved_docs

            self.tools.append(retrieve_context)

        elif is_web_search:
            _call_counter = {"n": 0}

            @tool
            def brave_search(query: str) -> List[Dict[str, Any]]:
                _call_counter["n"] += 1
                if _call_counter["n"] > MAX_SEARCH_CALLS:
                    return [
                        {
                            "title": "[Search budget exceeded]",
                            "link": "",
                            "snippet": (
                                f"Search budget exceeded (max calls={MAX_SEARCH_CALLS}). "
                                "Do not call the search tool again. Use previous results."
                            ),
                        }
                    ]

                brave = BraveSearch.from_api_key(
                    api_key=bravesearch_api_key,
                    search_kwargs={"count": SEARCH_K},
                )

                raw = brave.invoke(query)
                data = json.loads(raw) if isinstance(raw, str) else raw

                normalized = []
                for r in data:
                    normalized.append(
                        {
                            "title": r.get("title", ""),
                            "link": r.get("link", r.get("url", "")),
                            "snippet": r.get(
                                "snippet", r.get("description", "")
                            ),
                        }
                    )
                return normalized

            self.tools.append(brave_search)

        else:
            self.tools = []

        self.agent = create_agent(
            model=self.llm,
            tools=self.tools,
            system_prompt=self.system_prompt,
            checkpointer=self.memory,
        )

    def get_response(self, user_message):
        response = self.agent.invoke(user_message)
        return response
