"""
Session 9: an agent that looks up species records and explains recording effort.

    python code/python/09_species_agent.py --backend mock
    python code/python/09_species_agent.py --backend ollama -q "Has Bombus terrestris become more common?"
    SPECIES_SOURCE=gbif python code/python/09_species_agent.py --backend mock     (live GBIF counts)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from phd_tools import species  # noqa: E402
from phd_tools.cli import run_cli  # noqa: E402

if __name__ == "__main__":
    run_cli(__doc__, species.TOOLS, species.SYSTEM_PROMPT,
            default_question="Has the great crested newt (Triton cristatus) become more common in Sweden since 2015?",
            mock_plan=[("match_species", {"name": "Triton cristatus"}),
                       ("records_per_year", {"accepted_name": "Triturus cristatus", "first_year": 2015, "last_year": 2024})])
