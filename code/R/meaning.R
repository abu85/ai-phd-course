# =============================================================================
# meaning.R: searching by meaning instead of by words (session 8, exercise 8.5)
# =============================================================================
# retrieval.R matches words, so "warnings" cannot match "forecast". This file
# cuts the passage-by-term table down to a few directions with a singular value
# decomposition, and compares passages and questions in that smaller space.
# Modern systems use a neural network for the vectors; the idea and the cost
# are the same. Load code/R/agent_core.R and code/R/retrieval.R first.

COMPONENTS <- 16 # how many directions to keep; exercise 8.5 asks you to change it

unit_rows <- function(m) m / pmax(sqrt(rowSums(m^2)), 1e-12)

build_meaning_index <- function(index = INDEX, components = COMPONENTS) {
  vocabulary <- sort(unique(unlist(lapply(index$vectors, names))))
  table <- matrix(0, nrow = nrow(index$passages), ncol = length(vocabulary),
                  dimnames = list(NULL, vocabulary))
  for (row in seq_along(index$vectors)) {
    v <- index$vectors[[row]]
    table[row, names(v)] <- as.numeric(v)
  }
  decomposition <- svd(table)
  k <- min(components, length(decomposition$d))
  list(index = index, vocabulary = vocabulary, k = k,
       directions = t(decomposition$v[, seq_len(k), drop = FALSE]),
       passages = unit_rows(decomposition$u[, seq_len(k), drop = FALSE] *
                              rep(decomposition$d[seq_len(k)], each = nrow(table))))
}

search_meaning <- function(meaning_index, question, k = 3) {
  query <- setNames(numeric(length(meaning_index$vocabulary)), meaning_index$vocabulary)
  weights <- meaning_index$index$weigh(table(terms(question)))
  shared <- intersect(names(weights), meaning_index$vocabulary)
  query[shared] <- weights[shared]
  reduced <- as.numeric(meaning_index$directions %*% query)
  score <- as.numeric(meaning_index$passages %*% (reduced / max(sqrt(sum(reduced^2)), 1e-12)))
  passages <- meaning_index$index$passages
  o <- order(-round(score, 10), passages$source, method = "radix")[seq_len(k)]
  cbind(passages[o, ], score = score[o])
}
