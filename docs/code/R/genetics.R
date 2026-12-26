# =============================================================================
# genetics.R: a small DNA language model (session 7)
# =============================================================================
# Same model and same numbers as code/python/phd_tools/genetics.py.
# A variant is scored by how much it lowers the likelihood of the sequence:
#   score = log P(sequence with the variant) - log P(reference sequence)
# Load code/R/agent_core.R first (for DATA_DIR and OUTPUT_DIR).

GENETICS_DIR <- file.path(DATA_DIR, "genetics")
BASES <- c("A", "C", "G", "T")

read_fasta <- function(path = file.path(GENETICS_DIR, "gene_family.fasta")) {
  lines <- readLines(path, warn = FALSE)
  starts <- grepl("^>", lines)
  names_ <- sub("^>", "", lines[starts])
  group <- cumsum(starts)
  sequences <- vapply(split(lines[!starts], group[!starts]), function(x) toupper(paste(x, collapse = "")), "")
  setNames(as.list(sequences), names_)
}

read_variants <- function(path = file.path(GENETICS_DIR, "variants.csv")) read.csv(path)

# Predicts a base from the `order` bases before it. counts is a matrix with one
# row per context seen in training and one column per base. add_one smoothing
# keeps unseen combinations possible.
dna_language_model <- function(sequences, order = 4, add_one = 1) {
  contexts <- character(0); next_base <- character(0)
  for (sequence in sequences) {
    padded <- paste0(strrep("A", order), sequence)
    i <- seq_len(nchar(padded) - order)
    contexts <- c(contexts, substring(padded, i, i + order - 1))
    next_base <- c(next_base, substring(padded, i + order, i + order))
  }
  counts <- table(factor(contexts), factor(next_base, levels = BASES))
  structure(list(order = order, add_one = add_one, counts = counts,
                 totals = rowSums(counts)), class = "dna_language_model")
}

# Natural log of the probability the model gives to a whole sequence.
log_probability <- function(model, sequence) {
  padded <- paste0(strrep("A", model$order), sequence)
  i <- seq_len(nchar(padded) - model$order)
  context <- substring(padded, i, i + model$order - 1)
  base <- substring(padded, i + model$order, i + model$order)
  known <- context %in% rownames(model$counts)
  count <- ifelse(known, model$counts[cbind(context[known * seq_along(context) + !known], base)][seq_along(context)], 0)
  count[!known] <- 0
  total <- ifelse(known, model$totals[context], 0)
  total[is.na(total)] <- 0
  sum(log((count + model$add_one) / (total + model$add_one * length(BASES))))
}

# Change in log-likelihood when one base is replaced. position is 1-based.
score_variant <- function(model, sequence, position, alternative, window = 60) {
  start <- max(1, position - window)
  stop <- min(nchar(sequence), position + window)
  mutated <- paste0(substr(sequence, 1, position - 1), alternative,
                    substr(sequence, position + 1, nchar(sequence)))
  log_probability(model, substr(mutated, start, stop)) - log_probability(model, substr(sequence, start, stop))
}

# The simplest baseline: the share of the other species carrying the focal base.
conservation <- function(sequences, focal, position) {
  others <- sequences[names(sequences) != focal]
  base <- substr(sequences[[focal]], position, position)
  mean(vapply(others, function(s) substr(s, position, position) == base, TRUE))
}

# Probability that a deleterious variant scores lower than a benign one.
# 0.5 is guessing and 1.0 is perfect. Ties count as half.
auc <- function(scores, is_deleterious) {
  n_bad <- sum(is_deleterious); n_good <- length(scores) - n_bad
  if (n_bad == 0 || n_good == 0) stop("Both deleterious and benign variants are needed.")
  1 - (sum(rank(scores)[is_deleterious]) - n_bad * (n_bad + 1) / 2) / (n_bad * n_good)
}
