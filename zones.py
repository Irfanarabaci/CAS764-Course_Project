"""
Split calibrated pairs into the three zones and save each zone as its own file.
  certain duplicates        p >= upper          -> merge without asking
  uncertain pairs           lower < p < upper   -> send to the LLM
  certain non-duplicates    p <= lower          -> keep apart without asking
python zones.py calibrated_pairs.csv records_music.csv
"""
import argparse
import os
import pandas as pd

# We define the main function that takes in the paths to the pairs and records CSV files, 
# as well as optional parameters for the probability column, lower and upper thresholds, 
# and output directory. The function reads the pairs and records data, calculates the zones 
# based on the specified thresholds, and saves each zone to a separate CSV file. 
# It also prints a summary of the number of pairs in each zone and the number of true duplicates.
# Actually non_certain and certain duplicates files were not necessary for the use, but I just wanted to 
# check to if the code really works.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", help="calibrated_pairs.csv from calibrate.py")
    ap.add_argument("records")
    ap.add_argument("--prob", default="p_isotonic_cv")
    ap.add_argument("--lower", type=float, default=0.15)
    ap.add_argument("--upper", type=float, default=0.85)
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pairs = pd.read_csv(a.pairs)
    records = pd.read_csv(a.records)
    p = pairs[a.prob]
    zones = {
        "certain_duplicates": p >= a.upper,
        "uncertain_pairs": (p > a.lower) & (p < a.upper),
        "certain_non_duplicates": p <= a.lower,
    }
    rows = []
    for name, in_zone in zones.items():
        part = pairs[in_zone]
        part[["rec_a", "rec_b", "similarity", a.prob, "label"]].to_csv(
            os.path.join(a.out_dir, name + ".csv"), index=False)
        dups = int(part["label"].sum())
        if name == "certain_duplicates":
            errors = len(part) - dups          # merged, but not real duplicates
        elif name == "certain_non_duplicates":
            errors = dups                      # real duplicates we keep apart
        else:
            errors = "LLM decides"
        rows.append({"zone": name, "pairs": len(part), "share": f"{len(part) / len(pairs):.1%}",
                     "real duplicates": dups, "errors without LLM": errors})
    sizes = records.groupby("group_id").size()
    all_true = int((sizes * (sizes - 1) // 2).sum())
    never = all_true - int(pairs["label"].sum())

    print(f"candidate pairs: {len(pairs):,}   zones: <= {a.lower} | between | >= {a.upper}\n")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\ntrue duplicate pairs in total: {all_true:,}")
    print(f"never a candidate pair (lost before calibration): {never:,} ({never / all_true:.1%})")

if __name__ == "__main__":
    main()
