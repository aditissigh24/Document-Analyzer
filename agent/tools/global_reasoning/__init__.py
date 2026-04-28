"""
Global Reasoning Agent tools package.

Exports GLOBAL_REASONING_AGENT_TOOLS — the complete list of tools available
to the global_reasoning subgraph for deep, multi-hop document analysis.
"""

from agent.tools.global_reasoning.chapter_tools import (
    get_chapter_entities,
    get_chapter_overview,
    get_chapter_risks,
)
from agent.tools.global_reasoning.section_tools import (
    get_section_claims_and_summary,
    get_section_entities,
    get_section_risks,
)

GLOBAL_REASONING_AGENT_TOOLS = [
    get_section_risks,
    get_section_entities,
    get_section_claims_and_summary,
    get_chapter_risks,
    get_chapter_entities,
    get_chapter_overview,
]
