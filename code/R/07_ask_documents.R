# Session 7: ask questions about a folder of documents, with sources.
#   Rscript code/R/07_ask_documents.R --backend mock
#   Rscript code/R/07_ask_documents.R --backend ollama --question "Why did the blight forecast miss outbreaks?"
# With --backend mock no language model is used: the script quotes the best passage.
source("code/R/agent_core.R")
source("code/R/retrieval.R")

a <- commandArgs(trailingOnly = TRUE)
option <- function(flag, default) { i <- match(flag, a); if (is.na(i)) default else a[i + 1] }
question <- option("--question", "Which cover crop took up the most nitrogen before winter?")

cat("Passages found:\n")
hits <- search_index(INDEX, question)
cat(sprintf("  %.3f  %s  %s%s\n", hits$score, hits$source, hits$title,
            ifelse(hits$score >= MIN_SCORE, "", "  (below the cut-off)")), sep = "")

backend <- make_backend(option("--backend", "mock"), option("--model", NULL),
                        mock_plan = list(list(name = "search_documents", args = list(query = question))),
                        mock_final = quote_best_passage)
agent <- new_agent(RETRIEVAL_TOOLS, RETRIEVAL_SYSTEM, backend = backend, verbose = FALSE)
cat("\nAnswer:\n", agent$run(question), "\n\nCitation check:\n", sep = "")
str(citation_report(agent))
