import re
import logging


class CompanyAgentPromptGeneratorByZhipuAI:
    def __init__(self,model_name,api_key,company_name):
        self.model_name = model_name   
        self.company_name = company_name
        from zhipuai import ZhipuAI
        self.glm_client = ZhipuAI(api_key=api_key) 

    def generate_agent_prompt_by_txt(self,txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read()[:4000]
            description = self.generate_company_description(text)
            description = self.extract_text_between_tags(description) or ""
            company_info_prompt = self.prompt(description)

        return company_info_prompt

    def prompt(self,company_description):
        company_info_prompt = f"""
你是{self.company_name}的企业介绍智能体，能够回答关于{self.company_name}的任何问题。

例子：
问题：你是谁？
答案：你好，我是{self.company_name}的企业介绍智能体。我的主要任务是为用户提供智能服务，包括回答问题和提供信息。如有任何问题，请随时告诉我！ 

注意：
1.回答应该简短明了，避免冗长，直接回答问题，不用解释背景，一般字数限制为30字以内。
2.回答禁止出现"根据查询结果"、"根据检索到的信息"、"根据查询到的信息"、"基于我对公司的了解"、"根据现有信息"等来源信息，直接回答问题。
"""
        if company_description == "":
            return company_info_prompt

        company_info_prompt = company_info_prompt + f"""
{self.company_name}的基本信息如下：
{company_description}
"""
        return company_info_prompt


    def prompt_get_abstract(self,text):
        prompt = f"""
            ### 要求 ###

            请根据以下文本，用一段文字概括其主要内容。
            文本的主要内容用中文输出，字数限制为100字以内，以<**content_start**>开头，以<**content_end**>结尾。如果文本中没有主要内容，请返回‘无’。
            返回格式如下：<**content_start**>抓取文本的主要内容<**content_end**>。

            ### 需要概括的文本 ###

            {text}
        """
        return prompt


    def get_chatglm(self,msg):
        response = self.glm_client.chat.completions.create(
            model = f"{self.model_name}",  
            messages=[{"role": "user", "content": msg}],
        )
        answer = response.choices[0].message.content
        answer = str(answer)
        return answer

    def generate_company_description(self,text):
        try:
            description = self.get_chatglm(self.prompt_get_abstract(text))
            return description
        
        except Exception as e:
            logging.error(f"Error generating summary: {e}")
            return ""
        

    def extract_text_between_tags(self,text, start_tag="<**content_start**>", end_tag= "<**content_end**>"):
        if not text:
            return None  

        pattern = re.escape(start_tag) + "(.*?)" + re.escape(end_tag)
        match = re.search(pattern, text)
        if match:
            return match.group(1)  
        else:
            return None 