# =============================================================================
# species.R: species-record tools (Session 8)
# =============================================================================
# SPECIES_SOURCE=local  (default) simulated records in data/species/, works offline
# SPECIES_SOURCE=gbif   live record counts for Sweden from the public GBIF API
# The local data are simulated. Never use them as facts about real species.
# Load code/R/agent_core.R first.

GBIF <- "https://api.gbif.org/v1/"
CAVEAT <- paste("Records show where and when people reported a species, not how many animals or plants exist.",
                "Compare per_1000_records, which allows for changing recording effort.")

is_live <- function() tolower(Sys.getenv("SPECIES_SOURCE", "local")) == "gbif"

gbif <- function(path, ...) {
  request(paste0(GBIF, path)) |> req_url_query(...) |> req_timeout(30) |> req_perform() |> resp_body_json()
}

match_species <- agent_tool(
  "match_species",
  paste("Look up a species name and return the accepted scientific name. Always call this before asking for records,",
        "because old names and spelling errors are common."),
  function(name) {
    not_found <- list(found = FALSE, message = paste0("No match for '", name, "'. Check the spelling."))
    if (is_live()) {
      m <- gbif("species/match", name = name)
      if (identical(m$matchType %||% "NONE", "NONE")) return(not_found)
      return(list(found = TRUE, accepted_name = m$species %||% m$canonicalName, status = m$status, match_type = m$matchType))
    }
    names_table <- read.csv(file.path(DATA_DIR, "species", "names.csv"))
    row <- names_table[tolower(names_table$name) == tolower(trimws(name)), ]
    if (nrow(row) == 0) return(not_found)
    list(found = TRUE, accepted_name = row$accepted_name[1], status = row$status[1])
  },
  args = list(name = arg_string("scientific name, for example 'Bombus terrestris'"))
)

# Records per year for the species, and for the whole group it belongs to.
year_counts <- function(accepted_name) {
  no_species <- paste0("No accepted species called '", accepted_name, "'. Call match_species first.")
  if (is_live()) {
    m <- gbif("species/match", name = accepted_name)
    key <- m$speciesKey %||% m$usageKey
    if (is.null(key) || is.null(m$classKey)) stop(no_species)
    facet <- function(taxon_key) {
      r <- gbif("occurrence/search", taxonKey = taxon_key, country = "SE", limit = 0, facet = "year", facetLimit = 300)
      counts <- unlist(lapply(r$facets, `[[`, "counts"), recursive = FALSE)
      setNames(vapply(counts, function(x) as.numeric(x$count), 0), vapply(counts, `[[`, "", "name"))
    }
    return(list(mine = facet(key), all = facet(m$classKey),
                base = paste("all", m$class %||% "class", "records in GBIF for Sweden")))
  }
  rows <- read.csv(file.path(DATA_DIR, "species", "records_per_year.csv"))
  mine <- rows[rows$scientific_name == accepted_name, ]
  if (nrow(mine) == 0) stop(no_species)
  group <- mine$group[1]
  all <- rows[rows$scientific_name == paste("ALL", group), ]
  list(mine = setNames(mine$records, mine$year), all = setNames(all$records, all$year),
       base = paste("all", group, "records (simulated)"))
}

records_per_year <- agent_tool(
  "records_per_year",
  paste("Count records per year for one species in Sweden, with the total for its group so that changes in",
        "recording effort can be seen."),
  function(accepted_name, first_year = 2015, last_year = 2024) {
    counts <- year_counts(accepted_name)
    value <- function(x, y) { v <- unname(x[as.character(y)]); if (is.na(v)) 0 else v }
    years <- lapply(seq(first_year, last_year), function(y) {
      n <- value(counts$mine, y); total <- value(counts$all, y)
      list(year = y, records = n, group_records = total,
           per_1000_records = if (total > 0) round(1000 * n / total, 1) else NA)
    })
    list(species = accepted_name, country = "Sweden", compared_with = counts$base, years = years, caveat = CAVEAT)
  },
  args = list(accepted_name = arg_string("accepted scientific name from match_species"),
              first_year = arg_integer("first year to include (default 2015)", FALSE),
              last_year = arg_integer("last year to include (default 2024)", FALSE))
)

SPECIES_TOOLS <- list(match_species, records_per_year)

SPECIES_SYSTEM <- "You help ecologists look at species records from Sweden.
First call match_species, then records_per_year. Every number must come from a tool.
Always say whether recording effort changed. Never describe record counts as population size.
If a name has no match, say so and stop. Do not guess another species."
