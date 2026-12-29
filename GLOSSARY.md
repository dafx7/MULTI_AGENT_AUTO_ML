# Multi-Agent AutoML

The language for comparing different ways of choosing machine learning experiments under the same conditions.

## Language

**Task**:
One machine learning problem: its data, target, metric, constraints, allowed models and **Budget**.
_Avoid_: Problem file, dataset

**Strategy**:
The thing that decides which configuration to try next: the classical agent, the LLM-only version, the agentic AI, or random search.
_Avoid_: Agent (random search and the LLM-only version are not agents), model

**Run**:
Training and scoring one configuration, which uses one unit of **Budget**.
_Avoid_: Trial, experiment, attempt

**Budget**:
The number of **Runs** a **Strategy** may use on a **Task**.

**Experiment**:
One **Strategy** working on one **Task** with one seed, from its first decision until it finishes.
_Avoid_: Run, session

**Comparison**:
Several **Experiments** with the same **Task** and seed but different **Strategies**.
_Avoid_: Race, benchmark
