"""
Session 7: score variants with a small DNA language model, and compare it with
the oldest baseline in genetics.

    python code/python/07_variant_scores.py
    python code/python/07_variant_scores.py --order 6 --window 30
    python code/python/07_variant_scores.py --order 8 --training-species 5 --include-focal
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from phd_tools import OUTPUT_DIR, genetics  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--order", type=int, default=4, help="how many bases of context the model uses")
ap.add_argument("--window", type=int, default=60, help="bases scored on each side of the variant")
ap.add_argument("--training-species", type=int, default=0, help="use only this many relatives (0 means all)")
ap.add_argument("--include-focal", action="store_true", help="also train on the sequence being scored")
ap.add_argument("--focal", default="species_00")
args = ap.parse_args()

sequences = genetics.read_fasta()
variants = genetics.read_variants()
focal = sequences[args.focal]
relatives = [s for name, s in sequences.items() if name != args.focal]
if args.training_species:
    relatives = relatives[:args.training_species]
training = relatives + ([focal] if args.include_focal else [])
is_deleterious = [v["effect"] == "deleterious" for v in variants]

print(f"{len(sequences)} sequences of {len(focal)} bp · {len(variants)} variants, "
      f"{sum(is_deleterious)} deleterious")
print(f"Training on {len(relatives)} relatives{' and the focal sequence' if args.include_focal else ''}, "
      f"order {args.order}, window {args.window}")

model = genetics.DNALanguageModel(order=args.order).train(training)
model_score, conservation_score = [], []
for v in variants:
    position = int(v["position"])
    model_score.append(model.score_variant(focal, position, v["alternative_base"], args.window))
    conservation_score.append(-genetics.conservation(sequences, args.focal, position))

print("\nAll variants (AUC: 0.5 is guessing, 1.0 is perfect)")
print(f"  DNA language model    {genetics.auc(model_score, is_deleterious):.3f}")
print(f"  Conservation          {genetics.auc(conservation_score, is_deleterious):.3f}")

hidden = [i for i, v in enumerate(variants)
          if v["effect"] == "benign" or v["reason"] == "amino acid change at a hidden functional site"]
hidden_labels = [is_deleterious[i] for i in hidden]
print(f"\nHidden functional sites only, against the benign variants ({sum(hidden_labels)} of them)")
print(f"  DNA language model    {genetics.auc([model_score[i] for i in hidden], hidden_labels):.3f}")
print(f"  Conservation          {genetics.auc([conservation_score[i] for i in hidden], hidden_labels):.3f}")

print("\nThe ten most surprising variants:")
print(f"  {'variant':<9}{'codon':>6}{'change':>9}{'score':>9}  reason in the simulation")
for i in sorted(range(len(variants)), key=lambda i: model_score[i])[:10]:
    v = variants[i]
    print(f"  {v['variant_id']:<9}{v['codon']:>6}{v['reference_aa'] + '>' + v['alternative_aa']:>9}"
          f"{model_score[i]:>9.2f}  {v['reason']}")

out = OUTPUT_DIR / "variant_scores.csv"
with open(out, "w", encoding="utf-8", newline="") as fh:
    fh.write("variant_id,position,codon,effect,reason,model_score,conservation\n")
    for i, v in enumerate(variants):
        fh.write(f"{v['variant_id']},{v['position']},{v['codon']},{v['effect']},{v['reason']},"
                 f"{model_score[i]:.4f},{-conservation_score[i]:.4f}\n")
print("\nSaved", out)
