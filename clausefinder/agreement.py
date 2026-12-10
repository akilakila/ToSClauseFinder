"""Second-judge agreement check for the manual inspection.

The manual inspection (results/manual_inspection.csv) was labeled by one judge. This script lets a
second teammate re-label a sample of the same passages *blind* (without seeing the first judge's
answers) and then measures how often the two judges agree.

  export: write results/agreement/second_judge.csv, a labeling sheet with a stratified sample of
          passages that ToS;DR did not annotate. The first judge's labels are left out.
  score:  read the filled sheet back, join it to the first judge's labels, and report raw agreement
          and Cohen's kappa, overall and per category. Disagreements go to a separate CSV.

  apply:  after the judges settle each disagreement (final_label column in disagreements.csv),
          write the settled labels into results/manual_inspection.csv. Then rerun
          `python -m clausefinder.inspect_sample score results/manual_inspection.csv`.

  python -m clausefinder.agreement export --per-category 10
  python -m clausefinder.agreement score
  python -m clausefinder.agreement apply --dry-run
  python -m clausefinder.agreement apply

Sampling: for each category, up to half the sample comes from passages the first judge marked
relevant and the rest from passages marked not relevant, chosen at random (seed 11). Relevant
passages are rare (53 of 313), so a plain random sample would contain very few of them and kappa
would be unstable. The sheet is shuffled, so the second judge cannot tell which group a row came from.
"""
import argparse

import numpy as np
import pandas as pd

from .config import CATEGORIES, RESULTS

SOURCE = RESULTS / "manual_inspection.csv"
OUT_DIR = RESULTS / "agreement"
SHEET = OUT_DIR / "second_judge.csv"
KEY = ["category", "doc_id", "pidx"]

RUBRIC = {
    "arbitration": "Disputes must go to binding arbitration, or court/jury trial is waived. Hearing location, rules and fees are 0.",
    "class_action_waiver": "Claims limited to an individual basis, or class/representative actions barred.",
    "auto_renewal": "A paid subscription renews or a card is billed on a recurring basis. Text-alert auto-renewal is 0.",
    "reduced_claim_window": "A deadline for bringing claims.",
    "third_party_sharing_operational": "Data goes to service providers or processors that help run the service.",
    "third_party_sharing_nonessential": "Data goes to advertisers, ad networks or business partners.",
    "data_from_third_parties": "The company collects information about you from other sources.",
    "data_transfer_on_sale": "Data may be transferred in a merger, acquisition or bankruptcy.",
}


def first_judge():
    """One row per distinct passage ToS;DR did not annotate, with the first judge's 1/0 label."""
    df = pd.read_csv(SOURCE)
    if df.manual_relevant.isna().any():
        raise SystemExit(f"{SOURCE} still has unjudged rows; the first judge's labels are needed.")
    df = df[df.original_relevant == 0].drop_duplicates(KEY)
    return df.assign(manual_relevant=df.manual_relevant.astype(int))[KEY + ["manual_relevant", "text"]]


def export(per_category, seed):
    df = first_judge()
    rng = np.random.default_rng(seed)
    picks = []
    for cat, g in df.groupby("category"):
        pos, neg = g[g.manual_relevant == 1], g[g.manual_relevant == 0]
        n_pos = min(len(pos), per_category // 2)
        n_neg = min(len(neg), per_category - n_pos)
        picks.append(pos.sample(n_pos, random_state=int(rng.integers(1e9))))
        picks.append(neg.sample(n_neg, random_state=int(rng.integers(1e9))))
    sample = pd.concat(picks).sample(frac=1, random_state=seed).reset_index(drop=True)
    sheet = pd.DataFrame({
        "item": range(1, len(sample) + 1),
        "category": sample.category,
        "user_question": sample.category.map(lambda c: CATEGORIES[c]["question"]),
        "counts_as_relevant_if": sample.category.map(RUBRIC),
        "doc_id": sample.doc_id,
        "pidx": sample.pidx,
        "text": sample.text,
        "my_label": "",   # 1 = relevant, 0 = not relevant
        "my_note": "",    # optional: why, for borderline calls
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SHEET.exists():
        raise SystemExit(f"{SHEET} already exists; delete it first if you really want a new sample.")
    sheet.to_csv(SHEET, index=False)
    print(f"wrote {len(sheet)} passages to {SHEET}")
    print(sheet.category.value_counts().sort_index().to_string())
    print("\nFill my_label with 1 or 0 for every row, then run: python -m clausefinder.agreement score")


def kappa(a, b):
    """Cohen's kappa for two binary label lists: (observed - chance) / (1 - chance)."""
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def score():
    sheet = pd.read_csv(SHEET)
    bad = ~sheet.my_label.isin([0, 1, 0.0, 1.0, "0", "1"])
    if bad.any():
        raise SystemExit(f"rows without a 0/1 my_label: items {sheet.item[bad].tolist()}")
    sheet["second"] = sheet.my_label.astype(float).astype(int)
    first = first_judge().rename(columns={"manual_relevant": "first"})
    m = sheet.merge(first[KEY + ["first"]], on=KEY, how="left", validate="one_to_one")
    if m["first"].isna().any():
        raise SystemExit("some sheet rows do not match results/manual_inspection.csv")

    rows = []
    for cat, g in list(m.groupby("category")) + [("ALL", m)]:
        rows.append({
            "category": cat, "n": len(g),
            "first_relevant": int(g["first"].sum()), "second_relevant": int(g.second.sum()),
            "both_1": int(((g["first"] == 1) & (g.second == 1)).sum()),
            "both_0": int(((g["first"] == 0) & (g.second == 0)).sum()),
            "first_only": int(((g["first"] == 1) & (g.second == 0)).sum()),
            "second_only": int(((g["first"] == 0) & (g.second == 1)).sum()),
            "agreement": round((g["first"] == g.second).mean(), 3),
            "kappa": round(kappa(g["first"], g.second), 3),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "agreement_summary.csv", index=False)
    dis = m[m["first"] != m.second][["item", "category", "doc_id", "pidx", "first", "second", "my_note", "text"]]
    dis.to_csv(OUT_DIR / "disagreements.csv", index=False)

    print(summary.to_string(index=False))
    k = summary.iloc[-1].kappa
    band = ("slight" if k < 0.2 else "fair" if k < 0.4 else "moderate" if k < 0.6
            else "substantial" if k < 0.8 else "almost perfect")
    print(f"\nOverall: agreement {summary.iloc[-1].agreement:.0%}, Cohen's kappa {k:.2f} ({band}, Landis & Koch scale)")
    print(f"{len(dis)} disagreements written to {OUT_DIR / 'disagreements.csv'}")
    print("Per-category kappa rests on ~10 items each; treat it as a rough signal. "
          "Kappa is undefined (nan) when a category has only one label value.")


def apply(dry_run):
    """Copy reconciled labels from disagreements.csv (final_label column) into manual_inspection.csv.

    A passage can appear in several rows (one per method that retrieved it), so every row with the
    same category/doc_id/pidx is updated. Rows ToS;DR annotated are never touched.
    """
    dis = pd.read_csv(OUT_DIR / "disagreements.csv")
    if "final_label" not in dis.columns:
        raise SystemExit("add a final_label column (1 or 0) to disagreements.csv first")
    dis = dis[dis.final_label.notna()]
    if not dis.final_label.isin([0, 1]).all():
        raise SystemExit("final_label must be 1, 0 or blank (blank = leave the first judge's label)")
    df = pd.read_csv(SOURCE)
    changed = []
    for r in dis.itertuples():
        hit = ((df.category == r.category) & (df.doc_id == r.doc_id) & (df.pidx == r.pidx)
               & (df.original_relevant == 0))
        old = int(df.loc[hit, "manual_relevant"].iloc[0])
        if old != int(r.final_label):
            df.loc[hit, "manual_relevant"] = int(r.final_label)
            changed.append((r.item, r.category, r.doc_id, r.pidx, old, int(r.final_label), int(hit.sum())))
    for c in changed:
        print(f"item {c[0]}: {c[1]} doc {c[2]} passage {c[3]}: {c[4]} -> {c[5]} ({c[6]} rows)")
    print(f"{len(changed)} passages changed" + (" (dry run, nothing written)" if dry_run else ""))
    if changed and not dry_run:
        df.to_csv(SOURCE, index=False)
        print(f"updated {SOURCE}; now rerun: python -m clausefinder.inspect_sample score {SOURCE.relative_to(SOURCE.parents[1])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--per-category", type=int, default=10)
    e.add_argument("--seed", type=int, default=11)
    sub.add_parser("score")
    p = sub.add_parser("apply")
    p.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "export":
        export(a.per_category, a.seed)
    elif a.cmd == "score":
        score()
    else:
        apply(a.dry_run)