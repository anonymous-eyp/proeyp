# -*- coding: utf-8 -*-
import os
import requests, uuid, json

def web_search_news_by_date(company_name:str,date_current,api_key,get_news_count):

    msg = f"收集{company_name}{date_current}日的正面新闻"

    url = "https://open.bigmodel.cn/api/paas/v4/web_search"

    request_id = str(uuid.uuid4())

    payload = {
        "search_query": msg,
        "search_engine": "search_std",
        "search_intent": False,
        "count": get_news_count,
        "search_recency_filter": "noLimit",
        "content_size": "medium",
        "request_id": request_id,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }

    response = requests.post(url, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    res = response.json()
    if "error" in res:
        print("余额不足或无可用资源包,请充值")
    else:
        search_result_list = res["search_result"]
        return search_result_list

def save_news_records(data_list, json_file_path):
    file_path = json_file_path
    os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
    
    existing_data = []
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                if not isinstance(existing_data, list):
                    existing_data = [existing_data]
        except json.JSONDecodeError:
            existing_data = []
    
    existing_data.extend(data_list)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(existing_data, f, ensure_ascii=False, indent=2)

    print(f"数据已添加到文件路径 {file_path} 本次添加{len(data_list)}个文件")

