# =============================================================================
# agent_core.R: a small, readable agent framework for teaching (R version)
# =============================================================================
#
# An *agent* is an LLM placed in a loop:
#   1. send the conversation + a list of tools to the model
#   2. if the model asks for tool calls -> run them, append results, go to 1
#   3. if the model answers in plain text -> stop and return the answer
#
# Backends (same as the Python version):
#   "anthropic"  Claude via the Anthropic API         (ANTHROPIC_API_KEY)
#   "openai"     OpenAI or any OpenAI-compatible API  (OPENAI_API_KEY)
#   "ollama"     local open-weight models, free       (Ollama running locally)
#   "mock"       scripted stand-in, no network/key    (for learning the mechanics)
#
# Only two packages are needed: httr2 (HTTP) and jsonlite (JSON).
# For real projects in R, use the ellmer package (see code/R/ellmer/): it does
# all of this with more features. Writing it once yourself shows there is no magic.
#
# Run scripts from the repository root, e.g.  Rscript code/R/04_popgen_agent.R
# (or open agentic-ai-agribio.Rproj in RStudio/Positron).
# =============================================================================

suppressPackageStartupMessages({
  library(httr2)
  library(jsonlite)
})
if (!exists("%||%", baseenv())) `%||%` <- function(x, y) if (is.null(x)) y else x # base R >= 4.4 has this

# ---- paths ------------------------------------------------------------------
repo_root <- function(start = getwd()) {
  d <- normalizePath(start)
  while (!file.exists(file.path(d, "_quarto.yml"))) {
    parent <- dirname(d)
    if (parent == d) stop("Could not find the repository root (_quarto.yml). Run scripts from inside the repo.")
    d <- parent
  }
  d
}
DATA_DIR <- Sys.getenv("AGRIBIO_DATA", file.path(repo_root(), "data"))
OUTPUT_DIR <- Sys.getenv("AGRIBIO_OUTPUT", file.path(repo_root(), "outputs"))
dir.create(OUTPUT_DIR, showWarnings = FALSE)

# ---- tools --------------------------------------------------------------------
# Argument specifications (the JSON Schema the model sees)
arg_string  <- function(description, required = TRUE) list(type = "string",  description = description, required = required)
arg_number  <- function(description, required = TRUE) list(type = "number",  description = description, required = required)
arg_integer <- function(description, required = TRUE) list(type = "integer", description = description, required = required)
arg_boolean <- function(description, required = TRUE) list(type = "boolean", description = description, required = required)
arg_array   <- function(description, required = TRUE) list(type = "array", items = list(type = "string"), description = description, required = required)

#' Turn an R function into a tool the model can call.
#' The description and argument descriptions are ALL the model knows about it.
agent_tool <- function(name, description, fun, args = list(), requires_approval = FALSE) {
  structure(list(name = name, description = description, fun = fun, args = args,
                 requires_approval = requires_approval), class = "agent_tool")
}

print.agent_tool <- function(x, ...) {
  cat("<agent_tool>", x$name, "\n ", x$description, "\n")
  for (a in names(x$args)) cat("   -", a, paste0("(", x$args[[a]]$type, ")"), x$args[[a]]$description, "\n")
  invisible(x)
}

empty_object <- function() setNames(list(), character(0)) # serialises to {} not []

tool_schema <- function(t) {
  props <- lapply(t$args, function(a) { a$required <- NULL; a })
  if (length(props) == 0) props <- empty_object()
  required <- names(Filter(function(a) isTRUE(a$required), t$args))
  list(type = "object", properties = props, required = as.list(required))
}

to_json <- function(x) {
  if (is.character(x) && length(x) == 1) return(x)
  as.character(toJSON(x, auto_unbox = TRUE, pretty = TRUE, digits = NA, na = "null", null = "null"))
}

# ---- backends -------------------------------------------------------------------
# Each backend is a list with $model and $complete(system, messages, tools)
# returning list(text = "...", tool_calls = list(list(id, name, arguments)), usage = list(...)).
#
# Provider-neutral messages:
#   list(role = "user", content = "...")
#   list(role = "assistant", content = "...", tool_calls = list(...))
#   list(role = "tool", tool_call_id = "...", name = "...", content = "...")

anthropic_backend <- function(model = Sys.getenv("AGENT_MODEL", "claude-haiku-5-5"), max_tokens = 2048) {
  key <- Sys.getenv("ANTHROPIC_API_KEY")
  if (key == "") stop("Set ANTHROPIC_API_KEY (e.g. in ~/.Renviron).")
  complete <- function(system, messages, tools) {
    api <- list()
    for (m in messages) {
      if (m$role == "user") {
        api[[length(api) + 1]] <- list(role = "user", content = m$content)
      } else if (m$role == "assistant") {
        blocks <- list()
        if (nzchar(m$content %||% "")) blocks[[length(blocks) + 1]] <- list(type = "text", text = m$content)
        for (tc in m$tool_calls) blocks[[length(blocks) + 1]] <- list(type = "tool_use", id = tc$id, name = tc$name, input = tc$arguments)
        if (length(blocks) == 0) blocks <- list(list(type = "text", text = "(no text)"))
        api[[length(api) + 1]] <- list(role = "assistant", content = blocks)
      } else if (m$role == "tool") {
        block <- list(type = "tool_result", tool_use_id = m$tool_call_id, content = m$content)
        n <- length(api)
        if (n > 0 && api[[n]]$role == "user" && is.list(api[[n]]$content)) {
          api[[n]]$content[[length(api[[n]]$content) + 1]] <- block # merge consecutive results
        } else {
          api[[n + 1]] <- list(role = "user", content = list(block))
        }
      }
    }
    body <- list(model = model, max_tokens = max_tokens, system = system, messages = api)
    if (length(tools)) body$tools <- lapply(unname(tools), function(t) list(name = t$name, description = t$description, input_schema = tool_schema(t)))
    base <- sub("/$", "", Sys.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com"))
    resp <- request(paste0(base, "/v1/messages")) |>
      req_headers(`x-api-key` = key, `anthropic-version` = "2023-06-01") |>
      req_body_json(body, auto_unbox = TRUE, null = "null") |>
      req_timeout(180) |>
      req_retry(max_tries = 3) |>
      req_perform() |>
      resp_body_json(simplifyVector = FALSE)
    out <- list(text = "", tool_calls = list(),
                usage = list(input_tokens = resp$usage$input_tokens, output_tokens = resp$usage$output_tokens))
    for (b in resp$content) {
      if (b$type == "text") out$text <- paste0(out$text, b$text)
      if (b$type == "tool_use") out$tool_calls[[length(out$tool_calls) + 1]] <- list(id = b$id, name = b$name, arguments = b$input)
    }
    out
  }
  list(model = model, complete = complete)
}

openai_backend <- function(model = Sys.getenv("AGENT_MODEL", "gpt-4.1-mini"),
                           base_url = Sys.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                           api_key = Sys.getenv("OPENAI_API_KEY", "not-needed")) {
  complete <- function(system, messages, tools) {
    api <- list(list(role = "system", content = system))
    for (m in messages) {
      if (m$role == "assistant") {
        msg <- list(role = "assistant", content = if (nzchar(m$content %||% "")) m$content else NULL)
        if (length(m$tool_calls)) {
          msg$tool_calls <- lapply(m$tool_calls, function(tc) list(id = tc$id, type = "function",
            `function` = list(name = tc$name, arguments = as.character(toJSON(tc$arguments, auto_unbox = TRUE)))))
        }
        api[[length(api) + 1]] <- msg
      } else if (m$role == "tool") {
        api[[length(api) + 1]] <- list(role = "tool", tool_call_id = m$tool_call_id, content = m$content)
      } else {
        api[[length(api) + 1]] <- list(role = "user", content = m$content)
      }
    }
    body <- list(model = model, messages = api)
    if (length(tools)) body$tools <- lapply(unname(tools), function(t) list(type = "function",
      `function` = list(name = t$name, description = t$description, parameters = tool_schema(t))))
    resp <- request(paste0(sub("/$", "", base_url), "/chat/completions")) |>
      req_auth_bearer_token(api_key) |>
      req_body_json(body, auto_unbox = TRUE, null = "null") |>
      req_timeout(300) |>
      req_retry(max_tries = 3) |>
      req_perform() |>
      resp_body_json(simplifyVector = FALSE)
    msg <- resp$choices[[1]]$message
    out <- list(text = msg$content %||% "", tool_calls = list(),
                usage = list(input_tokens = resp$usage$prompt_tokens %||% 0, output_tokens = resp$usage$completion_tokens %||% 0))
    for (tc in msg$tool_calls) {
      args <- tryCatch(fromJSON(tc$`function`$arguments %||% "{}", simplifyVector = FALSE), error = function(e) empty_object())
      out$tool_calls[[length(out$tool_calls) + 1]] <- list(id = tc$id, name = tc$`function`$name, arguments = args)
    }
    out
  }
  list(model = model, complete = complete)
}

ollama_backend <- function(model = Sys.getenv("AGENT_MODEL", "qwen3:8b")) {
  openai_backend(model, base_url = Sys.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), api_key = "ollama")
}

#' A scripted "model" for offline teaching. It does NOT read your question:
#' it requests the tool calls in `plan` one per turn, then pastes the results.
#' plan: list(list(name = "tool_name", args = list(...)), ...)
mock_backend <- function(plan = list(), final = NULL) {
  complete <- function(system, messages, tools) {
    roles <- vapply(messages, `[[`, "", "role")
    last_user <- max(which(roles == "user"))
    n_done <- sum(roles[last_user:length(roles)] == "tool")
    if (n_done < length(plan)) {
      step <- plan[[n_done + 1]]
      return(list(text = paste0("(mock) I will call `", step$name, "`."), usage = list(),
                  tool_calls = list(list(id = paste0("mock_", n_done), name = step$name, arguments = step$args %||% empty_object()))))
    }
    if (is.function(final)) return(list(text = final(messages), tool_calls = list(), usage = list()))
    results <- vapply(Filter(function(m) m$role == "tool", messages[last_user:length(messages)]), `[[`, "", "content")
    body <- if (length(results)) paste0("Result ", seq_along(results), ":\n", results, collapse = "\n\n") else "No tools were called."
    list(text = paste0("[MOCK ANSWER - a real model would interpret these results]\n\n", body), tool_calls = list(), usage = list())
  }
  list(model = "mock", complete = complete)
}

#' Choose a backend: AGENT_BACKEND env var -> anthropic (key set) -> openai (key set) -> mock
make_backend <- function(name = Sys.getenv("AGENT_BACKEND"), model = NULL, mock_plan = list(), mock_final = NULL) {
  if (is.null(name) || name == "") {
    name <- if (nzchar(Sys.getenv("ANTHROPIC_API_KEY"))) "anthropic" else if (nzchar(Sys.getenv("OPENAI_API_KEY"))) "openai" else "mock"
  }
  m <- function(default) if (is.null(model)) default else model
  switch(tolower(name),
    anthropic = anthropic_backend(m(Sys.getenv("AGENT_MODEL", "claude-haiku-5-5"))),
    openai    = openai_backend(m(Sys.getenv("AGENT_MODEL", "gpt-4.1-mini"))),
    ollama    = ollama_backend(m(Sys.getenv("AGENT_MODEL", "qwen3:8b"))),
    mock      = mock_backend(mock_plan, mock_final),
    stop("Unknown backend '", name, "'. Use anthropic, openai, ollama or mock.")
  )
}

# ---- the agent --------------------------------------------------------------------
ask_human <- function(call) {
  cat("\n!! The agent wants to run `", call$name, "` with arguments:\n", to_json(call$arguments), "\n", sep = "")
  if (!interactive()) {
    cat("Allow? [y/N] ")
    ans <- readLines(file("stdin"), n = 1)
  } else {
    ans <- readline("Allow? [y/N] ")
  }
  tolower(trimws(ans)) %in% c("y", "yes")
}

new_agent <- function(tools, system = "You are a careful scientific assistant.", backend = make_backend(),
                      max_steps = 10, verbose = TRUE, approve = ask_human) {
  self <- new.env()
  self$tools <- setNames(tools, vapply(tools, `[[`, "", "name"))
  self$system <- system
  self$backend <- backend
  self$messages <- list()
  self$trace <- list()

  log_event <- function(kind, ...) {
    ev <- c(list(t = as.numeric(Sys.time()), kind = kind), list(...))
    self$trace[[length(self$trace) + 1]] <- ev
    if (verbose) {
      if (kind == "tool_call") cat("  [tool] ", ev$name, "(", as.character(toJSON(ev$arguments, auto_unbox = TRUE)), ")\n", sep = "")
      if (kind == "tool_result") {
        p <- gsub("\n", " ", substr(ev$content, 1, 300))
        cat("     -> ", p, if (nchar(ev$content) > 300) "...", "\n", sep = "")
      }
      if (kind == "thought" && nzchar(trimws(ev$text))) cat("  [model] ", substr(trimws(ev$text), 1, 300), "\n", sep = "")
    }
  }

  run_tool <- function(call) {
    t <- self$tools[[call$name]]
    if (is.null(t)) return(paste0("ERROR: unknown tool '", call$name, "'. Available: ", paste(names(self$tools), collapse = ", ")))
    if (isTRUE(t$requires_approval) && !approve(call)) {
      return("The human reviewer declined this action. Choose another approach or explain what you would do.")
    }
    res <- tryCatch(do.call(t$fun, call$arguments), # errors go back to the model so it can recover
                    error = function(e) paste0("ERROR while running ", call$name, ": ", conditionMessage(e)))
    to_json(res)
  }

  self$run <- function(question) {
    if (verbose) cat("\n[user] ", question, "\n[agent] model=", self$backend$model, "\n", sep = "")
    self$messages[[length(self$messages) + 1]] <- list(role = "user", content = question)
    log_event("user", text = question)
    for (step in seq_len(max_steps)) {
      reply <- self$backend$complete(self$system, self$messages, self$tools)
      do.call(log_event, c(list("usage", step = step), reply$usage))
      self$messages[[length(self$messages) + 1]] <- list(role = "assistant", content = reply$text, tool_calls = reply$tool_calls)
      if (length(reply$tool_calls) == 0) {
        log_event("answer", text = reply$text)
        return(reply$text)
      }
      log_event("thought", text = reply$text)
      for (call in reply$tool_calls) {
        if (length(call$arguments) == 0) call$arguments <- empty_object()
        log_event("tool_call", name = call$name, arguments = call$arguments)
        result <- run_tool(call)
        log_event("tool_result", name = call$name, content = result)
        self$messages[[length(self$messages) + 1]] <- list(role = "tool", tool_call_id = call$id, name = call$name, content = result)
      }
    }
    msg <- paste("Stopped after", max_steps, "steps without a final answer.")
    log_event("answer", text = msg)
    msg
  }

  self$save_trace <- function(path) {
    write_json(list(system = self$system, model = self$backend$model, trace = self$trace),
               path, auto_unbox = TRUE, pretty = TRUE, null = "null", digits = NA)
  }
  self
}

# ---- command line helper for the module scripts -----------------------------------
#   Rscript code/R/04_popgen_agent.R --backend mock --question "..." --trace out.json
run_cli <- function(tools, system, default_question, mock_plan = list(), max_steps = 12) {
  a <- commandArgs(trailingOnly = TRUE)
  get <- function(flag, default = NULL) { i <- match(flag, a); if (is.na(i) || i == length(a)) default else a[i + 1] }
  question <- get("--question", get("-q", default_question))
  backend <- make_backend(get("--backend", Sys.getenv("AGENT_BACKEND")), get("--model"), mock_plan = mock_plan)
  if (backend$model == "mock" && question != default_question) cat("NOTE: the mock backend follows a fixed script and ignores your question.\n")
  agent <- new_agent(tools, system, backend, max_steps = max_steps, verbose = !("--quiet" %in% a))
  answer <- agent$run(question)
  cat("\n", strrep("=", 70), "\nFINAL ANSWER\n", strrep("=", 70), "\n", answer, "\n", sep = "")
  if (!is.null(get("--trace"))) { agent$save_trace(get("--trace")); cat("\nTrace saved to", get("--trace"), "\n") }
  invisible(agent)
}

# ---- evaluation helpers (Module 9) ---------------------------------------------------
extract_numbers <- function(text) {
  m <- regmatches(text, gregexpr("(?<![[:alnum:]_.])-?[0-9][0-9,]*\\.?[0-9]*(e-?[0-9]+)?", text, perl = TRUE))[[1]]
  v <- suppressWarnings(as.numeric(gsub(",", "", sub("\\.$", "", m))))
  unique(formatC(v[!is.na(v)], digits = 6, format = "g"))
}

grounding_report <- function(agent, ignore_below = 10) {
  kinds <- vapply(agent$trace, `[[`, "", "kind")
  answer <- tail(Filter(Negate(is.null), lapply(agent$trace[kinds == "answer"], `[[`, "text")), 1)[[1]] %||% ""
  src <- paste(unlist(lapply(agent$trace[kinds %in% c("tool_result", "user")], function(e) e$content %||% e$text)), collapse = " ")
  allowed <- extract_numbers(src)
  rep <- extract_numbers(answer)
  rep <- rep[abs(as.numeric(rep)) >= ignore_below | grepl("\\.", rep)]
  ung <- setdiff(trimws(rep), trimws(allowed))
  list(numbers_reported = length(rep), ungrounded = ung, grounded_fraction = round(1 - length(ung) / max(length(rep), 1), 2))
}

tool_calls_made <- function(agent) {
  unlist(lapply(Filter(function(e) e$kind == "tool_call", agent$trace), `[[`, "name"))
}
