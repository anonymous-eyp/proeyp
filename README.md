# ProEYP  
**From Passive Access to Proactive Interaction: Building LLM-powered Enterprise Yellow Pages at Scale**

ProEYP is a large language model (LLM)-powered enterprise yellow pages (EYP) system that reformulates enterprise information access from passive search to proactive interaction.

It enables:

- Automated construction of enterprise agents from public sources  
- Continuous updating of enterprise knowledge over time  
- Proactive interaction via multi-turn, goal-driven dialogue  
- Scalable deployment across large numbers of enterprises  

This repository contains the code and datasets used in our paper.

---

## 📌 Overview

Traditional enterprise yellow pages suffer from:

- Passive information access  
- Static enterprise information  
- Difficult to scale  

ProEYP addresses these challenges by instantiating each enterprise as an autonomous LLM-powered agent with a continuously maintained knowledge state.

The system supports:

- Single-enterprise information access  
- Dynamic knowledge updating  
- Cross-enterprise reasoning  
- User simulation evaluation  

---

---

## 📊 Benchmark

We evaluate ProEYP on a unified benchmark covering four tasks:

| Task              | Description                                         | Data Path                                |
|-------------------|-----------------------------------------------------|-------------------------------------|
| Single-Enterprise | Enterprise-specific QA                              | tasks/single-enterprise/data.json   |
| Dynamic Updating  | Incorporation of newly released enterprise information | tasks/dynamic-updating/data.json    |
| Cross-Enterprise  | Reasoning over multiple enterprises                 | tasks/cross-enterprise/data.json    |
| User Simulation   | Goal-driven interactive evaluation                  | tasks/user-simulation/data.json     |


---


## ⚙️ 环境部署

### Start MongoDB
docker compose up -d


### Agent Build

```
from core.agent_creator import AgentCreator

creator = AgentCreator()
creator.create_agent(
    name="huawei_agent",
    company="华为",
    namespace="huawei",
    doc_path="./data/huawei_intro.txt",
    knowledge_path="./data/huawei_knowledge.txt"
)
```

### Agent Update
```
from core.agent_updater import AgentUpdater

updater = AgentUpdater()
updater.regenerate_prompt("huawei_agent")  # 重新生成 Prompt
updater.refresh_knowledge("huawei_agent")  # 刷新知识库


```

### 🤖  Agent Chat
```
from core.agent_dialogue import AgentDialogue

dialogue = AgentDialogue()
response = dialogue.chat("huawei_agent", "盘古大模型的技术优势是什么？")
print(response)

```



