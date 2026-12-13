"""
Prompt levels (--prompt)
  simple  just the question
  low     + what the fields relations
  full    + definition of a duplicate and the known variations in this kind of data

python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt simple --n 100 --domain music --out-dir results\llama8b
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt low --n 100 --domain music --out-dir results\llama8b
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt full --n 100 --domain music --out-dir results\llama8b
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt simple --n 100 --domain music --out-dir results\llama8b --show-prob
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt low --n 100 --domain music --out-dir results\llama8b --show-prob
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt full --n 100 --domain music --out-dir results\llama8b --show-prob

python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt simple --n 100 --domain music --model llama3.2:3b --out-dir results\llama3b
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt low --n 100 --domain music --model llama3.2:3b --out-dir results\llama3b
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt full --n 100 --domain music --model llama3.2:3b --out-dir results\llama3b
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt simple --n 100 --domain music --model llama3.2:3b --out-dir results\llama3b --show-prob
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt low --n 100 --domain music --model llama3.2:3b --out-dir results\llama3b --show-prob
python llm_verify_v3.py uncertain_pairs.csv records_music.csv --prompt full --n 100 --domain music --model llama3.2:3b --out-dir results\llama3b --show-prob

"""
import argparse
from ast import In
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd

ANSWER_FORMAT = {
    "type": "object",
    "properties": {"same": {"type": "boolean"}, "confidence": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["same", "confidence"],
}

# In this code, we define a dictionary called DOMAINS that contains information about two domains: "music" and "publication". 
# Each domain has a set of fields, relations, known variations, and rules for determining whether two records are the same or different. 
# Note that: I get some help from GenAI to find out the variations and rules for each domain. 

DOMAINS = {
    "music": {
        "thing": "song",
        "fields": "Each record describes one song: title, artist, album, year, length and language.",
        "relations": "You may check artist name in the database if he/she is real person or band, and check the song title in the database if it is a real song.",
        "variations": [
            "the artist may appear inside the title, before or after the song name",
            "the album may appear inside the title, before or after the song name, or be missing",
            "the title may contain extra details that other records leave out (e.g. live, acoustic, featured artists)",
            "Artist name or song title may be abbreviated (e.g. 'feat.' = 'featuring', 'ft.' = 'featuring', 'vs.' = 'versus') or destructed (e.g. 'The Beatles' = 'Beatles', 'Beyoncé' = 'Beyonce')",
            "the order of words in the title may differ",
            "the year may have 1 or 4 and 2 or 4 digits (5 = 2005, 75 = 1975)",
            "the length may be in seconds or written out (219 = 3m 39sec = 3:39)",
            "the length may be miliseconds or nanoseconds (219000 = 3m 39sec = 3:39)",
            "the length should be less than 10 minutes and more than 30 seconds. Scale it between these two numbers.",
            "the length may be off by a few seconds (for example, 3:39 vs 3:41)",
            "the language may be abbreviated (Eng. = English, Fr. = French,Gre. = Greek, etc.)",
            "values may be shifted into the wrong field",
            "any field may contain typos(missing, extra, swapped or merged letters, or stray spaces)",
            "any field may be empty or missing (e.g. '', 'null', 'unknown')",
        ],
        "different": "Records are different if the song title, the artist or the album clearly "
                     "differ, even when they look similar (for example, two different songs by "
                     "the same artist, or the same song title by different artists).",
    },
    "publication": {
        "thing": "publication",
        "fields": "Each record describes one publication: title, authors, venue and year.",
        "relations": "You may check the author names in the database if they are real people, and check the title in the database if it is a real publication.",
        "variations": [
            "the title may differ in capitalization (e.g. 'The New Middleware' = 'The new middleware')",
            "the title may be shortened, or contain a subtitle or extra details that other records leave out (e.g. '(abstract)', '(panel session)', '(tutorial session)', '- Book Review', '- Guest editorial')",
            "the title may be written with or without punctuation such as colons, hyphens, question marks or quotes",
            "the order of authors may differ",
            "author names may be abbreviated or written in full (e.g. 'A. Sheth' = 'Amit P. Sheth', 'Richard T. Snodgrass' = 'Richard Thomas Snodgrass'), with or without middle names or initials",
            "author names may contain special characters written as HTML entities or with or without accents (e.g. 'Böhlen' = 'B&#246;hlen' = 'Bohlen')",
            "the author list may be incomplete, a group or company name, or a placeholder (e.g. '?')",
            "the venue may be abbreviated or written in full (e.g. 'VLDB' = 'Very Large Data Bases', 'SIGMOD Conference' = 'International Conference on Management of Data', 'VLDB J.' = 'The VLDB Journal', 'ACM Trans. Database Syst.' = 'ACM Transactions on Database Systems (TODS)')",
            "the venue may have a publisher prefix or extra description (e.g. 'SIGMOD Record' = 'ACM SIGMOD Record')",
            "generic titles (e.g. 'Editor's Notes', 'Chair's Message', 'Book reviews') may refer to different papers and need the authors, venue and year to tell apart",
            "any field may contain typos (missing, extra, swapped letters or stray spaces)",
            "any field may be empty or missing",
        ],
        "different": "Records are different if they are different papers, even by the same "
                     "authors or with similar titles (for example, a journal version and a "
                     "different follow-up paper).",
    },
}

ANSWER_LINE = ('Answer only with JSON in this form: {"same": true or false, "confidence": a whole number from 0 to 100 for how sure you are}.')

# In build_prompt function, we create a prompt for the LLM based on the specified level, domain, and record texts. 
# The prompt includes information about the fields, relations, known variations, and the rules.
# Note: It was one of the most challenging part of the code to find out the variations and rules for each domain.

def build_prompt(level, domain, text_a, text_b, prob=None):
    domain = DOMAINS[domain]
    pair = f"Record A: {text_a}\nRecord B: {text_b}"
    hint = ""
    if prob is not None:
        hint = (f"An automatic matching system estimated the probability that these two "
                f"records are the same {domain['thing']} at {prob:.0%}. This estimate can be "
                f"wrong, so make your own judgement.\n")
    if level == "simple":
        return f"{hint}Are these two records the same {domain['thing']}?\n{ANSWER_LINE}\n\n{pair}"
    if level == "low":
        return (f"{domain['fields']} The records come from different databases, so formatting can "
                f"differ.\n Here the approach that might be useful: {domain['relations']}\n{hint}Are these two records the same {domain['thing']}?\n{ANSWER_LINE}\n\n{pair}")
    rules = "\n".join(f"- {v}" for v in domain["variations"])
    return (f"{domain['fields']} The records come from different databases, so formatting can "
            f"differ.\n Here the approach that might be useful: {domain['relations']}\n{hint}Are these two records the same {domain['thing']}?\n{ANSWER_LINE}\n\n{pair}"
            f"\nKnown differences between databases that do NOT make records different:\n{rules}\n"
            f"{domain['different']}\n"
            f"{hint}Are these two records the same {domain['thing']}?\n{ANSWER_LINE}\n\n{pair}")


# In record_texts function, we create a dictionary mapping each record_id to a string representation of the record's fields.

def record_texts(records, cols):
    def one(row):
        parts = [f"{c}: {row[c]}" for c in cols if str(row[c]).strip() not in ("", "nan")]
        return " | ".join(parts) if parts else "(empty record)"
    return {rid: one(row) for rid, row in zip(records["record_id"], records.to_dict("records"))}


# In ask_ollama function, we send a request to the LLM API with the specified model, prompt, and seed, and return the response.
def ask_ollama(url, model, prompt, seed, timeout=300):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": ANSWER_FORMAT,
        "options": {"temperature": 0, "seed": seed},
    }).encode()
    request = urllib.request.Request(url.rstrip("/") + "/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())["message"]["content"]

# In parse_answer function, we parse the raw response from the LLM and extract the "same" and "confidence" values, 
# returning them along with a probability and a success flag. We first tried to use it but we couldnt handle it properly,
# so confidance is producing but not used in evaluation. Just for curiosity :) . 
def parse_answer(raw):
    try:
        a = json.loads(raw)
        same = bool(a["same"])
        conf = int(np.clip(int(a["confidence"]), 0, 100))
        p = conf / 100 if same else 1 - conf / 100
        return same, conf, p, True
    except Exception:
        return None, None, None, False

# In pick_pairs function, we randomly select a specified number of pairs from the input DataFrame,
# ensuring that the selection is balanced across probability bins.
def pick_pairs(pairs, prob, n, seed, bins=10):
    u = pairs.copy()
    p_min, p_max = u[prob].min(), u[prob].max()
    if len(u) <= n:
        return u
    edges = np.linspace(p_min, p_max, bins + 1)
    u["bin"] = np.clip(np.digitize(u[prob], edges) - 1, 0, bins - 1)
    rng = np.random.default_rng(seed)
    chosen, left = [], n
    groups = [g for _, g in u.groupby("bin")]
    for i, g in enumerate(sorted(groups, key=len)):
        take = min(len(g), left // (len(groups) - i))
        chosen.append(g.iloc[rng.choice(len(g), take, replace=False)])
        left -= take
    return pd.concat(chosen).drop(columns="bin")


# In counts_and_scores function, we calculate various metrics based on the true labels and predicted labels,
# including true positives, false positives, false negatives, true negatives, accuracy, precision, recall, and F1 score.
def counts_and_scores(y, s):
    tp = int((s & (y == 1)).sum()); fp = int((s & (y == 0)).sum())
    fn = int((~s & (y == 1)).sum()); tn = int((~s & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(y) if len(y) else 0.0
    return {"correct same (TP)": tp, "wrong merges (FP)": fp, "missed duplicates (FN)": fn,
            "correct different (TN)": tn, "accuracy": accuracy, "precision": precision,
            "recall": recall, "F1": f1}


# In compute_metrics function, we compute various metrics based on the LLM's answers, including the number of answers, unreadable answers, 
# pairs, real duplicates among answered pairs, mean seconds per answer, total minutes, and LLM accuracy metrics.
# It's only for curiosity, we mainly used the results in the Excel file.
def compute_metrics(d):
    ok = d[d["ok"]].copy()
    m = {"answers": len(d), "unreadable answers": int((~d["ok"]).sum()),
         "pairs": d[["rec_a", "rec_b"]].drop_duplicates().shape[0],
         "real duplicates among answered pairs": int(ok["label"].sum()),
         "mean seconds per answer": round(float(d["seconds"].mean()), 3),
         "total minutes": round(float(d["seconds"].sum()) / 60, 2)}
    if not len(ok):
        return m
    y = ok["label"].astype(int).values
    s = ok["same"].astype(bool).values
    for k, v in counts_and_scores(y, s).items():
        m[f"LLM {k}"] = v
    return m

# In by_probability function, we group the LLM's answers by probability bins and calculate various metrics for each bin,
# including the number of answers, real duplicate share, LLM's same answer share, LLM accuracy, SBERT accuracy, and mean LLM confidence. 
# Useful to see how the LLM performs across different probability levels. (Not broadly used in the paper because we mainly focused on the overall results, 
# but it's useful for analysis and understanding the LLM's behavior.)

def by_probability(d, lower, upper, bins=10):
    ok = d[d["ok"]].copy()
    if not len(ok):
        return pd.DataFrame()
    edges = np.linspace(lower, upper, bins + 1)
    ok["probability level"] = pd.cut(ok["p_before"], edges, include_lowest=True)
    ok["llm_right"] = ok["same"].astype(bool) == (ok["label"] == 1)
    ok["sbert_right"] = (ok["p_before"] >= 0.5) == (ok["label"] == 1)
    t = ok.groupby("probability level", observed=True).agg(
        answers=("label", "size"),
        real_duplicate_share=("label", "mean"),
        llm_says_same_share=("same", lambda x: x.astype(bool).mean()),
        llm_accuracy=("llm_right", "mean"),
        sbert_accuracy=("sbert_right", "mean"),
        mean_llm_confidence=("confidence", "mean"))
    t.index = t.index.astype(str)
    return t.reset_index()

# In summarize function, we read the LLM's answers from a CSV file, compute various metrics using the compute_metrics function, 
# and print a summary of the results
def summarize(path, settings=None):
    d = pd.read_csv(path)
    m = compute_metrics(d)
    print(f"\nsaved answers: {path}")
    print(f"answers: {m['answers']}   unreadable answers: {m['unreadable answers']}   "
          f"mean time per answer: {m['mean seconds per answer']:.2f}s")
    if "LLM accuracy" not in m:
        return
    print(f"LLM accuracy {m['LLM accuracy']:.3f}   precision {m['LLM precision']:.3f}   "
          f"recall {m['LLM recall']:.3f}   F1 {m['LLM F1']:.3f}")


# In save_excel function, we save the LLM's answers and a summary of the run to an Excel file, along with a CSV file containing all runs.
# Actually we just can handle it with one litte summary in the console, but it's nice to keep it in Excel for further analysis and comparison of different runs.
def save_excel(path, settings, lower, upper, out_dir):
    d = pd.read_csv(path)
    m = compute_metrics(d)
    xlsx = os.path.splitext(path)[0] + ".xlsx"
    summary = pd.DataFrame(
        [("SETTINGS", "")] + list(settings.items()) + [("", ""), ("RESULTS", "")] +
        [(k, round(v, 4) if isinstance(v, float) else v) for k, v in m.items()],
        columns=["item", "value"])

    run_row = {"answers file": os.path.basename(path), **settings,
               **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}}
    all_path = os.path.join(out_dir, "all_runs.xlsx")
    all_csv = os.path.join(out_dir, "all_runs.csv")
    if os.path.exists(all_csv):
        all_runs = pd.read_csv(all_csv)
        all_runs = all_runs[all_runs["answers file"] != run_row["answers file"]]
        all_runs = pd.concat([all_runs, pd.DataFrame([run_row])], ignore_index=True)
    else:
        all_runs = pd.DataFrame([run_row])
    all_runs.to_csv(all_csv, index=False)
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="summary", index=False)
        by_probability(d, lower, upper).to_excel(w, sheet_name="by_probability", index=False)
        d.to_excel(w, sheet_name="answers", index=False)
    all_runs.to_excel(all_path, index=False, engine="openpyxl")
    print(f"saved Excel: {xlsx}")
    print(f"updated comparison of all runs: {all_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs")
    ap.add_argument("records")
    ap.add_argument("--prompt", choices=["simple", "low", "full"], required=True)
    ap.add_argument("--domain", choices=list(DOMAINS), required=True)
    ap.add_argument("--model", default="llama3.1:8b-instruct-q8_0")
    ap.add_argument("--text-cols", nargs="+", default=["title", "artist", "album", "year", "length", "language"])
    ap.add_argument("--prob", default="p_isotonic_cv")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--show-prob", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    records = pd.read_csv(a.records, dtype={"record_id": str})
    pairs = pd.read_csv(a.pairs, dtype={"rec_a": str, "rec_b": str})
    group_of = records.set_index("record_id")["group_id"]
    cols = a.text_cols
    texts = record_texts(records, cols)

    # In this part of the code, we determine the minimum and maximum probabilities from the pairs DataFrame,
    # pick a sample of pairs based on the specified probability column, and prepare the output file
    # for storing the LLM's answers. We also check if any pairs have already been processed and handle the output file accordingly.
    p_min, p_max = float(pairs[a.prob].min()), float(pairs[a.prob].max())
    sample = pick_pairs(pairs, a.prob, a.n, a.seed)
    model_name = a.model.replace(":", "-").replace("/", "_")
    tag = a.prompt + ("_prob" if a.show_prob else "")
    out = os.path.join(a.out_dir, f"llm_{tag}_{model_name}_n{a.n}.csv")
    done = set()
    has_rows = os.path.exists(out) and os.path.getsize(out) > 0
    if has_rows:
        prev = pd.read_csv(out, dtype={"rec_a": str, "rec_b": str})
        wanted = {(r.rec_a, r.rec_b) for r in sample.itertuples()}
        done = set(zip(prev["rec_a"], prev["rec_b"]))
        if not done <= wanted:
            raise SystemExit(f"{out} contains pairs from a different run (other --n, --seed, "
                             f"--prob or bounds). Delete or rename it, or use --out.")
    print(f"model {a.model} | prompt {a.prompt} | probability shown: "
          f"{'yes' if a.show_prob else 'no'} | domain {a.domain} | "
          f"{len(sample)} uncertain pairs | {len(done)} already done")
    print(f"columns shown to the LLM: {cols}")
    print("\nexample prompt:\n" + "-" * 60)
    first = sample.iloc[0]
    print(build_prompt(a.prompt, a.domain, texts[first.rec_a], texts[first.rec_b],
                       getattr(first, a.prob) if a.show_prob else None))
    print("-" * 60)

    header = not has_rows
    t_start, asked = time.time(), 0
    with open(out, "a", newline="", encoding="utf-8") as f:
        for r in sample.itertuples():
            if (r.rec_a, r.rec_b) in done:
                continue
            shown = getattr(r, a.prob) if a.show_prob else None
            prompt = build_prompt(a.prompt, a.domain, texts[r.rec_a], texts[r.rec_b], shown)
            t0 = time.time()
            raw = ask_ollama(a.url, a.model, prompt, a.seed)
            same, conf, p_llm, ok = parse_answer(raw)
            row = pd.DataFrame([{
                "rec_a": r.rec_a, "rec_b": r.rec_b, "similarity": r.similarity,
                "p_before": getattr(r, a.prob),
                "label": int(group_of[r.rec_a] == group_of[r.rec_b]),
                "prob_shown": bool(a.show_prob),
                "same": same, "confidence": conf, "p_llm": p_llm, "ok": ok,
                "seconds": round(time.time() - t0, 2), "raw": raw.replace("\n", " "),
            }])
            row.to_csv(f, header=header, index=False)
            header = False
            f.flush()
            asked += 1
            if asked % 25 == 0:
                rate = asked / (time.time() - t_start)
                print(f"  {asked} answers ({rate:.2f}/s)")
    
    # Settings dictionary is created to store various parameters and settings used in the run, including model, prompt, probability shown,
    # domain, number of pairs asked, seed, probability column, records file, columns shown, and summary written time. 
    # This dictionary is then passed to the summarize and save_excel functions to generate a summary of the run and save the results 
    # in an Excel file. 
    # Important note: We mainly used this file to arrange and discuss the results of the LLM behavior. So this is important.
    
    settings = {
        "model": a.model, "prompt": a.prompt, "probability shown": "yes" if a.show_prob else "no",
        "domain": a.domain, "pairs asked (n)": len(sample),
        "seed": a.seed, "probability column": a.prob,
        "records file": a.records, "columns shown": ", ".join(cols),
        "summary written": time.strftime("%Y-%m-%d %H:%M"),
    }
    summarize(out, settings)
    save_excel(out, settings, p_min, p_max, a.out_dir)

if __name__ == "__main__":
    main()