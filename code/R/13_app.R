# Workshop: the document agent as a small web app.
#   Rscript code/R/13_app.R
# Without a language model the app quotes the best passage. To use a local model:
#   APP_BACKEND=ollama Rscript code/R/13_app.R
library(shiny)
source("code/R/agent_core.R")
source("code/R/retrieval.R")

BACKEND <- Sys.getenv("APP_BACKEND", "mock")
LOG <- file.path(OUTPUT_DIR, "app_feedback_R.csv")

# All the logic is here, so it can be tested without the web page.
ask <- function(question) {
  backend <- make_backend(BACKEND, mock_plan = list(list(name = "search_documents", args = list(query = question))),
                          mock_final = quote_best_passage)
  agent <- new_agent(RETRIEVAL_TOOLS, RETRIEVAL_SYSTEM, backend = backend, verbose = FALSE)
  answer <- agent$run(question)
  passages <- search_index(INDEX, question)
  list(question = question, answer = answer, check = citation_report(agent),
       passages = passages[passages$score >= MIN_SCORE, ])
}

save_feedback <- function(result, verdict) {
  row <- data.frame(time = format(Sys.time(), "%Y-%m-%dT%H:%M:%S"), backend = BACKEND, question = result$question,
                    answer = result$answer, verdict = verdict)
  is_new <- !file.exists(LOG)
  write.table(row, LOG, sep = ",", row.names = FALSE, col.names = is_new, append = !is_new, qmethod = "double")
}

ui <- fluidPage(
  titlePanel("Ask the field reports"),
  p("Answers come from 12 simulated research reports. Check the passages before you use an answer."),
  if (BACKEND == "mock") p(em("No language model is connected. The app quotes the best matching passage.")),
  textInput("question", "Your question", placeholder = "How many sprays did the forecast fields receive?", width = "100%"),
  actionButton("go", "Ask"),
  uiOutput("result")
)

server <- function(input, output, session) {
  result <- reactiveVal(NULL)
  observeEvent(input$go, {
    req(nzchar(trimws(input$question)))
    result(tryCatch(ask(trimws(input$question)), error = function(e) {
      showNotification("The language model did not answer. Is it running?", type = "error")
      NULL
    }))
  })
  output$result <- renderUI({
    r <- req(result())
    warning_text <- if (length(r$check$never_retrieved)) {
      paste("The answer names a source that was not found:", paste(r$check$never_retrieved, collapse = ", "))
    } else if (nrow(r$passages) && !r$check$has_citation) "The answer has no source label. Read the passages below."
    tagList(
      h3("Answer"), p(r$answer), if (!is.null(warning_text)) strong(warning_text),
      h3("Passages"),
      if (nrow(r$passages) == 0) p("No passage matched your question well enough."),
      lapply(seq_len(nrow(r$passages)), function(i) with(r$passages[i, ], tags$details(
        tags$summary(sprintf("%s · %s · score %.2f", source, title, score)), p(text)))),
      p("Was this answer correct?"),
      actionButton("yes", "Yes, correct"), actionButton("no", "No, wrong")
    )
  })
  observeEvent(input$yes, { save_feedback(result(), "correct"); showNotification("Saved.") })
  observeEvent(input$no, { save_feedback(result(), "wrong"); showNotification("Saved.") })
}

app <- shinyApp(ui, server)
if (sys.nframe() == 0) runApp(app, launch.browser = interactive())
