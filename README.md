# ProEYP  
**From Passive Access to Proactive Interaction: Building LLM-powered Enterprise Yellow Pages at Scale**

ProEYP is a large language model (LLM)-powered enterprise yellow pages (EYP) system that reformulates enterprise information access from passive search to proactive interaction. This repository contains the code and datasets used in our paper.

---

## 📌 Overview

Traditional enterprise yellow pages suffer from:

- Passive information access  
- Static enterprise information  
- Difficult to scale  

ProEYP addresses these challenges by instantiating each enterprise as an autonomous LLM-powered agent with a continuously maintained knowledge state.

The system supports:

- Single-enterprise evaluation 
- Dynamic updating evaluation
- Cross-enterprise evaluation  
- User simulation evaluation  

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

