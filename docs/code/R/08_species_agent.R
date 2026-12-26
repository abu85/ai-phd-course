# Session 8: an agent that looks up species records and explains recording effort.
#   Rscript code/R/08_species_agent.R --backend mock
#   Rscript code/R/08_species_agent.R --backend ollama --question "Has Bombus terrestris become more common?"
#   SPECIES_SOURCE=gbif Rscript code/R/08_species_agent.R --backend mock     (live GBIF counts)
source("code/R/agent_core.R")
source("code/R/species.R")

run_cli(
  SPECIES_TOOLS, SPECIES_SYSTEM,
  default_question = "Has the great crested newt (Triton cristatus) become more common in Sweden since 2015?",
  mock_plan = list(list(name = "match_species", args = list(name = "Triton cristatus")),
                   list(name = "records_per_year", args = list(accepted_name = "Triturus cristatus", first_year = 2015, last_year = 2024)))
)
