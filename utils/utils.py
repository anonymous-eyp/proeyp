import hashlib
import json
from .config_loader import Settings

def stable_company_id(company_name):
    if not isinstance(company_name, str) or not company_name.strip():
        raise ValueError('company_name must be a nonempty string')
    return hashlib.sha256(company_name.encode('utf-8')).hexdigest()[:32]

def company_name_to_company_id(company_name, json_file_path=None):
    path = json_file_path or Settings.from_env().company_file
    try:
        with open(path, encoding='utf-8') as stream:
            value = json.load(stream).get(company_name, {}).get('company_id')
            return value or stable_company_id(company_name)
    except FileNotFoundError:
        return stable_company_id(company_name)

def company_name_to_agent_id(company_name, json_file_path=None):
    path = json_file_path or Settings.from_env().agent_file
    with open(path, encoding='utf-8') as stream:
        return next((a['agent_id'] for a in json.load(stream).values() if a['company_name'] == company_name), None)
