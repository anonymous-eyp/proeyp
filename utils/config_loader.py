"""Portable configuration; constructing settings never calls a model."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def configured_path(variable, default):
    value = Path(os.getenv(variable) or default).expanduser()
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()

@dataclass(frozen=True)
class Settings:
    runtime_dir: Path
    vector_db_dir: Path
    agent_file: Path
    company_file: Path
    embedding_model: str
    embedding_revision: str
    embedding_device: str
    model: str
    api_base: str
    temperature: float = 0.0
    answer_max_tokens: int = 512
    top_k: int = 4
    chunk_size: int = 200
    chunk_overlap: int = 30
    relation_candidates: int = 12

    @classmethod
    def from_env(cls):
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env', override=False)
        runtime = configured_path('PROEYP_RUNTIME_DIR', 'outputs/selective')
        return cls(
            runtime_dir=runtime,
            vector_db_dir=configured_path('PROEYP_VECTOR_DB_DIR', 'vector_db'),
            agent_file=configured_path('PROEYP_AGENT_FILE', 'agent.json'),
            company_file=configured_path('PROEYP_COMPANY_FILE', 'company_info.json'),
            embedding_model=os.getenv('PROEYP_EMBEDDING_MODEL') or 'sentence-transformers/all-MiniLM-L6-v2',
            embedding_revision=os.getenv('PROEYP_EMBEDDING_REVISION') or 'c9745ed1d9f207416be6d2e6f8de32d1f16199bf',
            embedding_device=os.getenv('PROEYP_EMBEDDING_DEVICE') or 'cpu',
            model=os.getenv('DEEPSEEK_MODEL') or 'deepseek-chat',
            api_base=os.getenv('DEEPSEEK_API_BASE') or os.getenv('DEEPSEEK_BASE_URL') or 'https://api.deepseek.com/v1',
        )

def load_config():
    return {'system': {'vector_db_dir': str(Settings.from_env().vector_db_dir)}}
