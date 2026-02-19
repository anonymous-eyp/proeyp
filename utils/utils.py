import json

def company_name_to_company_id(company_name: str, json_file_path="./company_info.json"):
    try:
        with open(json_file_path, "r", encoding="utf-8") as file:
            return json.load(file).get(company_name, {}).get("company_id")
    except FileNotFoundError:
        print(f"Error: File not found {json_file_path}")
        return None
    except json.JSONDecodeError:
        print(f"Error: {json_file_path} is not a valid JSON file")
        return None
    except Exception as e:
        print(f"Unexpected error occurred: {str(e)}")
        return None

def company_name_to_agent_id(company_name, json_file_path="./agent.json"):
    try:
        with open(json_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: File not found {json_file_path}")
        return None
    except json.JSONDecodeError:
        print(f"Error: {json_file_path} is not a valid JSON file")
        return None

    for agent_info in data.values():
        if agent_info.get("company_name") == company_name:
            return agent_info.get("agent_id")

    print(f"Agent ID not found for company name {company_name}")
    return None
