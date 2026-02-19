import re
import logging

from zhipuai import ZhipuAI


class CompanyAgentPromptGeneratorByZhipuAI:
    def __init__(self, model_name, api_key, company_name):
        self.model_name = model_name
        self.company_name = company_name
        self.glm_client = ZhipuAI(api_key=api_key)

    def generate_agent_prompt_by_txt(self, txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()[:4000]
            description = self.generate_company_description(text)
            description = self.extract_text_between_tags(description)
            company_info_prompt = self.prompt(description)

        return company_info_prompt

    def prompt(self, company_description):
        company_info_prompt = f"""
You are the enterprise introduction agent of {self.company_name}, able to answer any questions about {self.company_name}.

Example:
Question: Who are you?
Answer: Hello, I am the enterprise introduction agent of {self.company_name}. My primary task is to provide intelligent services, including answering questions and offering information. Please feel free to ask any questions.

Requirements:
1. Answers should be concise and clear, avoid verbosity, respond directly without background explanation, generally limited to within 30 words.
2. Do not include phrases such as "According to the query results", "Based on retrieved information", "Based on available information", "Based on my understanding of the company" or any source-related wording. Answer directly.
"""
        if company_description == "":
            return company_info_prompt

        company_info_prompt = company_info_prompt + f"""
Basic information about {self.company_name}:
{company_description}
"""
        return company_info_prompt

    def prompt_get_abstract(self, text):
        prompt = f"""
### Requirements ###

Summarize the main content of the following text in one paragraph.
The summary must be in Chinese, within 100 characters, start with <**content_start**> and end with <**content_end**>.
If the text does not contain main content, return 'None'.
Return format:
<**content_start**>Main content summary<**content_end**>

### Text to Summarize ###

{text}
"""
        return prompt

    def get_chatglm(self, msg):
        response = self.glm_client.chat.completions.create(
            model=f"{self.model_name}",
            messages=[{"role": "user", "content": msg}],
        )
        answer = response.choices[0].message.content
        answer = str(answer)
        return answer

    def generate_company_description(self, text):
        try:
            description = self.get_chatglm(self.prompt_get_abstract(text))
            return description
        except Exception as e:
            logging.error(f"Error generating summary: {e}")
            return ""

    def extract_text_between_tags(
        self,
        text,
        start_tag="<**content_start**>",
        end_tag="<**content_end**>",
    ):
        if not text:
            return None

        pattern = re.escape(start_tag) + "(.*?)" + re.escape(end_tag)
        match = re.search(pattern, text)
        if match:
            return match.group(1)
        else:
            return None
