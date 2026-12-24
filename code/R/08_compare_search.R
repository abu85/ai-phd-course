# Session 8, exercise 8.5: does searching by meaning beat searching by words?
#   Rscript code/R/08_compare_search.R
#   Rscript code/R/08_compare_search.R --components 4 --cut-off 0.4
# A question counts as answered when the expected paragraph passes the cut-off,
# and an unanswerable question counts as answered when nothing passes it.
source("code/R/agent_core.R")
source("code/R/retrieval.R")
source("code/R/meaning.R")

a <- commandArgs(trailingOnly = TRUE)
option <- function(flag, default) { i <- match(flag, a); if (is.na(i)) default else a[i + 1] }
components <- as.integer(option("--components", COMPONENTS))
cut_off <- as.numeric(option("--cut-off", MIN_SCORE))

questions <- read.csv(file.path(DATA_DIR, "docs", "questions.csv"))
meaning_index <- build_meaning_index(INDEX, components)

answered <- function(hits, expected) {
  found <- hits$source[hits$score >= cut_off]
  if (nzchar(expected)) expected %in% found else length(found) == 0
}
results <- lapply(seq_len(nrow(questions)), function(i) {
  q <- questions[i, ]
  c(words = answered(search_index(INDEX, q$question), q$expected_source),
    meaning = answered(search_meaning(meaning_index, q$question), q$expected_source))
})
results <- cbind(questions["type"], do.call(rbind, lapply(results, as.data.frame.list)))

cat(sprintf("cut-off %s, %d components\n\n", cut_off, components))
cat(sprintf("%-16s%10s%12s\n", "question type", "by words", "by meaning"))
for (kind in c("direct", "paraphrase", "unanswerable")) {
  g <- results[results$type == kind, ]
  cat(sprintf("%-16s%10s%12s\n", kind, sprintf("%d/%d", sum(g$words), nrow(g)),
              sprintf("%d/%d", sum(g$meaning), nrow(g))))
}

cat("\nWhere the two disagree:\n")
for (i in seq_len(nrow(questions))) {
  q <- questions[i, ]
  w <- search_index(INDEX, q$question, 1)
  m <- search_meaning(meaning_index, q$question, 1)
  if (w$source != m$source) {
    cat(sprintf("  %s %-54s words %s (%.2f)   meaning %s (%.2f)   expected %s\n", q$id,
                substr(q$question, 1, 52), w$source, w$score, m$source, m$score,
                if (nzchar(q$expected_source)) q$expected_source else "nothing"))
  }
}
