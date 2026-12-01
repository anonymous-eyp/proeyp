# ProEYP


## Overview

ProEYP is a large language model-powered enterprise yellow 
pages system that explores the transition from passive 
information access to proactive interaction. The framework 
integrates enterprise knowledge construction, continuous 
knowledge updating, and agent-based enterprise interaction.

## Core Ideas

- **Enterprise Knowledge Construction.** ProEYP collects, 
  extracts, and organizes information from diverse public 
  sources, including official websites, business registries, 
  news, and social media. The collected information is 
  organized into an enterprise-centric knowledge representation 
  and indexed in an enterprise-specific vector store to 
  support information retrieval and question answering.

- **Enterprise Knowledge Updating.** ProEYP continuously 
  maintains enterprise knowledge by examining temporal 
  information, semantic relationships, and information scope. 
  The update process distinguishes new information, duplicate 
  records, changed facts, and conflicting information while 
  retaining relevant provenance and historical knowledge.

- **Enterprise Interaction.** The enterprise agent integrates 
  user questions, conversation history, and enterprise 
  knowledge to retrieve relevant information and generate 
  responses. It supports complex question decomposition, 
  cross-enterprise information integration, and comparative 
  analysis for scenarios such as partner discovery, supplier 
  selection, and market information access.

## Task Settings

ProEYP is evaluated across four complementary task settings:

1. **Single-enterprise Question Answering:** Evaluates the 
   ability to answer factual questions about individual 
   enterprises.

2. **Dynamic Updating:** Evaluates the ability to incorporate 
   newly released enterprise information.

3. **Cross-enterprise Reasoning:** Evaluates the ability to 
   integrate information and reason across multiple enterprises.

4. **User Simulation:** Evaluates multi-turn, goal-driven 
   enterprise information acquisition.

## Repository Contents

This repository provides the core implementation of ProEYP, 
evaluation components, and public task data.

- **Core Implementation**
  - `core/`, `knowledge/`, `utils/`
  - Enterprise agents, knowledge storage and updating, 
    information retrieval, and dialogue interaction.

- **Evaluation Components**
  - `evaluation/`
  - Evaluation metrics and rating prompts.

- **Task Data**
  - `tasks/`
  - Public data for all four task settings.
