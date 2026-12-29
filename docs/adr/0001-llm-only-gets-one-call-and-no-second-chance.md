# The LLM-only version gets one call and no second chance

The lecturer defines the LLM-only version as one that generates an answer but does not autonomously interact
with an environment or use tools. So the LLM writes a plan for the whole Budget in one call, and our framework
trains that plan afterwards. The LLM never sees a score or an error. Illegal or repeated configurations are lost,
and if the API fails or the answer is unreadable, the Experiment stops without a score.

## Considered Options

- **One "best guess" configuration**: the purest form of prompt in, answer out, but it would get 1 Run against the
  agentic AI's 10, so the Comparison would be unfair.
- **Asking again after a mistake**: the LLM would then be reacting to its environment, which is what the agentic AI does.
- **Asking for spare configurations**: hides the mistakes, although being unable to fix them is a real weakness of
  this version and worth reporting.
- **Falling back to random search when the LLM fails**: would mix another Strategy's results into this one's.

## Consequences

- The LLM-only version may finish with fewer Runs than its Budget. That is a result to report, not a bug to fix.
- The agentic AI has both a tool loop and feedback, so comparing the two measures both together. Separating them
  needs another test, such as the feedback audit proposed in `AGENTS.md`.
- Changing any of this makes the LLM-only results collected before the change unusable.
