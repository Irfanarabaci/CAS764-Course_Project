# CAS764-Course_Project

Hi,
You can see my code and my results here. The figures and tables in my paper are also in the figure documents.
Here is the general overview of the code:

The "scale_pairs.py" file first calculates semantic deduplication in the other word, using cosine similarity on the dataset. Output: pairs_<"datasetName"> Excel file.

The "calibrate.py" file performs probability transformation on the similarity scores. Output: "calibrated_pairs" Excel file.

The "Isotonic_calibration_class.py" is related to the calibration part. It contains the class we need for calibration. We must use isotonic calibration, so I added it for clarity. No output for this part.

The "zones.py" file is for zone selection. I would like to see which pairs we excluded, so it outputs 4 different Excel files. Output: "certain_non_duplicates", "certain_duplicates", "uncertain_pairs", and "zones_summary" Excel files.

The "llm_verify_v3.py" file is our LLM work: uncertainty deduplication with an LLM. The outputs are in a separate results file, with separate outputs for the 3b and 8b models. We have one overall summary file and, for detail, an LLM Excel file. Both are available in the results section.

Note: All code was written in Visual Studio Code version 1.150.0 (updated multiple times in the project timeline)

Note 2: In the code, all settings were made for the music dataset. The only differences for the publications dataset are the attributes.

LLM Summary Excel  - Output summaries of llama3B and llama8B models

Dataset Excels     - For both datasets, Excel outputs except LLM output.

Paper Figures      - Figures that were used in the paper.

Thank you for reading.
Irfan
