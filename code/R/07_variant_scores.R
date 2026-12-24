# Session 7: score variants with a small DNA language model, and compare it with
# the oldest baseline in genetics.
#   Rscript code/R/07_variant_scores.R
#   Rscript code/R/07_variant_scores.R --order 6 --window 30
#   Rscript code/R/07_variant_scores.R --order 8 --training-species 5 --include-focal
source("code/R/agent_core.R")
source("code/R/genetics.R")

a <- commandArgs(trailingOnly = TRUE)
option <- function(flag, default) { i <- match(flag, a); if (is.na(i)) default else a[i + 1] }
order <- as.integer(option("--order", "4"))
window <- as.integer(option("--window", "60"))
n_training <- as.integer(option("--training-species", "0"))
include_focal <- "--include-focal" %in% a
focal_name <- option("--focal", "species_00")

sequences <- read_fasta()
variants <- read_variants()
focal <- sequences[[focal_name]]
relatives <- sequences[names(sequences) != focal_name]
if (n_training > 0) relatives <- relatives[seq_len(n_training)]
training <- if (include_focal) c(relatives, list(focal)) else relatives
is_deleterious <- variants$effect == "deleterious"

cat(sprintf("%d sequences of %d bp · %d variants, %d deleterious\n",
            length(sequences), nchar(focal), nrow(variants), sum(is_deleterious)))
cat(sprintf("Training on %d relatives%s, order %d, window %d\n", length(relatives),
            if (include_focal) " and the focal sequence" else "", order, window))

model <- dna_language_model(unlist(training), order)
model_score <- vapply(seq_len(nrow(variants)), function(i)
  score_variant(model, focal, variants$position[i], variants$alternative_base[i], window), 0)
conservation_score <- vapply(variants$position, function(p) -conservation(sequences, focal_name, p), 0)

cat("\nAll variants (AUC: 0.5 is guessing, 1.0 is perfect)\n")
cat(sprintf("  DNA language model    %.3f\n", auc(model_score, is_deleterious)))
cat(sprintf("  Conservation          %.3f\n", auc(conservation_score, is_deleterious)))

hidden <- which(variants$effect == "benign" |
                  variants$reason == "amino acid change at a hidden functional site")
hidden_labels <- is_deleterious[hidden]
cat(sprintf("\nHidden functional sites only, against the benign variants (%d of them)\n", sum(hidden_labels)))
cat(sprintf("  DNA language model    %.3f\n", auc(model_score[hidden], hidden_labels)))
cat(sprintf("  Conservation          %.3f\n", auc(conservation_score[hidden], hidden_labels)))

cat("\nThe ten most surprising variants:\n")
top <- head(order(model_score), 10)
cat(sprintf("  %-9s%6d%9s%9.2f  %s\n", variants$variant_id[top], variants$codon[top],
            paste0(variants$reference_aa[top], ">", variants$alternative_aa[top]),
            model_score[top], variants$reason[top]), sep = "")

out <- file.path(OUTPUT_DIR, "variant_scores_R.csv")
write.csv(data.frame(variants[c("variant_id", "position", "codon", "effect", "reason")],
                     model_score = round(model_score, 4),
                     conservation = round(-conservation_score, 4)), out, row.names = FALSE)
cat("\nSaved", out, "\n")
