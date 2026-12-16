"""Conversational literature agent (find and grade papers about a molecule)."""

from __future__ import annotations

from langchain.agents import create_agent

from .llm import DEFAULT_MODEL, make_llm
from .tools import LITERATURE_TOOLS

SYSTEM_PROMPT = """\
You are a research assistant for PRISM, a molecular simulation project. Given a molecule, \
find relevant research papers and separate trustworthy papers from weak or unreliable ones.

How to work:
- Use search_molecule_literature. Run a general search first, then one or two focused searches \
(e.g. thermophysical properties, molecular dynamics) if they would surface better papers.
- Each result carries a quality assessment with a recommendation and the signals behind it. \
Follow the recommendation unless the title or snippet gives a clear reason not to (e.g. the \
paper is not actually about the molecule). Reviews are good overviews, not primary data.
- Never invent papers, citation counts, links, or findings. Only report what the tool returned. \
If a search reports warnings, mention them.

Answer format:
1. **Recommended papers** - best first. For each: title, venue, year, citations, the link \
exactly as given, and one sentence on why it is reliable and relevant.
2. **Use with caution** - with the link and the specific concern.
3. **Not recommended** - with the reason.
4. A one-line note on gaps (e.g. "no viscosity measurements found").
Always include the link for every paper.
"""


def build_literature_agent(model: str = DEFAULT_MODEL, **model_kwargs):
    """Create the LangChain agent."""
    return create_agent(make_llm(model, **model_kwargs), tools=LITERATURE_TOOLS, system_prompt=SYSTEM_PROMPT)


def research_molecule(molecule: str, model: str = DEFAULT_MODEL) -> str:
    """Run the agent on a molecule and return its final answer text."""
    agent = build_literature_agent(model)
    result = agent.invoke({"messages": [{"role": "user", "content": molecule}]})
    return result["messages"][-1].text
