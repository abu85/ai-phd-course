# Session 10: test the document agent on questions with known answers.
#   Rscript code/R/10_evaluate.R --backend mock
#   Rscript code/R/10_evaluate.R --backend ollama --repeats 3
# retrieved: the right paragraph was among the passages the agent received
# correct:   the answer contains the expected value, or says the documents do not answer
# cited:     every source label in the answer was really retrieved
source("code/R/agent_core.R")
source("code/R/retrieval.R")

a <- commandArgs(trailingOnly = TRUE)
option <- function(flag, default) { i <- match(flag, a); if (is.na(i)) default else a[i + 1] }
backend_name <- option("--backend", "mock")
questions <- read.csv(option("--questions", file.path(DATA_DIR, "docs", "questions.csv")))
repeats <- as.integer(option("--repeats", "1"))

one_run <- function(q, rep) {
  backend <- make_backend(backend_name, option("--model", NULL),
                          mock_plan = list(list(name = "search_documents", args = list(query = q$question))),
                          mock_final = quote_best_passage)
  agent <- new_agent(RETRIEVAL_TOOLS, RETRIEVAL_SYSTEM, backend = backend, verbose = FALSE)
  answer <- agent$run(q$question)
  results <- Filter(function(e) e$kind == "tool_result", agent$trace)
  received <- paste(vapply(results, `[[`, "", "content"), collapse = " ")
  correct <- grepl(q$answer_regex, answer, ignore.case = TRUE, perl = TRUE)
  cat(sprintf("%s %s %-13s %s\n", if (correct) "ok  " else "MISS", q$id, q$type, substr(answer, 1, 80)))
  data.frame(id = q$id, type = q$type, rep = rep,
             retrieved = if (nzchar(q$expected_source)) grepl(paste0('"', q$expected_source, '"'), received, fixed = TRUE) else NA,
             correct = correct, cited = length(citation_report(agent)$never_retrieved) == 0, answer = answer)
}

runs <- expand.grid(rep = seq_len(repeats), i = seq_len(nrow(questions)))
rows <- do.call(rbind, Map(function(i, rep) one_run(questions[i, ], rep), runs$i, runs$rep))
out <- file.path(OUTPUT_DIR, paste0("evaluation_", backend_name, "_R.csv"))
write.csv(rows, out, row.names = FALSE)

cat("\n")
for (type in unique(rows$type)) {
  g <- rows[rows$type == type, ]
  cat(sprintf("%-14s correct %d/%d   retrieved %s\n", type, sum(g$correct), nrow(g),
              if (all(is.na(g$retrieved))) "-" else sprintf("%d/%d", sum(g$retrieved), nrow(g))))
}
cat("Saved", out, "\n")
