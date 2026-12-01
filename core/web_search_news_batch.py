import json
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

from .web_search_news_single import web_search_news_by_date, save_news_records

def collect_company_news(api_key,all_company_info_path,date,get_news_count,news_save_dir_root):
    try:
        with open(all_company_info_path, 'r', encoding='utf-8') as f:
            company_info = json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(all_company_info_path)
    except json.JSONDecodeError:
        raise ValueError("Invalid company info JSON")

    for company_name, info in company_info.items():
        print(f"\n开始处理公司：{company_name}")
        try:
            news_list = web_search_news_by_date(
                company_name=company_name,
                date_current=date,
                api_key=api_key,
                get_news_count=get_news_count
            )
        except Exception as e:
            print(f"获取 {company_name} 新闻时出错：{str(e)}")
            continue

        if news_list:
            file_path = f"{news_save_dir_root}/{company_name}_新闻.json"
            try:
                save_news_records(news_list, file_path)
                logging.info(f"{company_name} 新闻处理完成")

            except Exception as e:
                logging.error(f"保存 {company_name} 新闻时出错：{str(e)}")
        else:
            logging.error(f"{company_name} 未获取到新闻数据")

    logging.info(f"所有公司{date}新闻处理完成")