# Extension 1 - Line Graphs Displaying Fact Type Degradation

## 1. Overview

This extension investigates how different types of factual information are preserved, omitted, and mutated during iterative LLM summarization.

The analysis compares three models: Claude, GPT, and Llama. There are two different branches: Branch A which compresses the word limit over the ten summarization iterations, and Branch B which summarizes the article over ten iterations all at a 200 word limit. The fact types being evaluated are: numerical, temporal, spatial, causal, relational, named entity, event, and verbal.
sents eight fact types:

## 2. Requirements

The extension requires Python 3 and the libraries pandas, matplotlib, and openpyxl. 

Install the required dependencies by running:

```bash
python3 -m pip install pandas matplotlib openpyxl
```

## 3. Input Data

The script uses the following Excel workbooks:

- `pilot_judgements_t10_chat_v1.xlsx`
- `pilot_judgments_t10_claude_v1.xlsx`
- `pilot_judgements_t10_llama_v1.xlsx`

Each workbook contains two relevant sheets: Fact Judgments, New Claims, and Summaries.

## 4. Location in Project Folder

Here is the location of the code and charts in the folder.
```text
fact-half-life/
└── Strong Baseline/
    ├── Results/
    ├── Figures/
    ├── fact_half_life.py
    ├── plot_fact_judgments_by_branch.py
    ├── README_visualizations.md
    ├── pilot_judgements_t10_chat_v1.xlsx
    ├── pilot_judgments_t10_claude_v1.xlsx
    └── pilot_judgements_t10_llama_v1.xlsx
```

The code file is plot_fact_judgments_by_branch.py and the charts will generate in the Figures folder.

## 5. Running the Code

From the root directory of the repository, run:

```bash
python3 "Strong Baseline/plot_fact_judgments_by_branch.py" \
    --data-dir "Strong Baseline" \
    --output-dir "Strong Baseline/Figures"
```

## 6. Generated Visualizations

The script generates 18 line graphs, consisting of six graphs for each model.

| Branch | X-axis | Y-axis |
| --- | --- | --- |
| A | Word limit | Present facts (%) |
| A | Word limit | Absent facts (%) |
| A | Word limit | Mutated facts (%) |
| B | Iteration | Present facts (%) |
| B | Iteration | Absent facts (%) |
| B | Iteration | Mutated facts (%) |

Each line represents a different fact type. The percentage of present, absent, and mutated facts are calculated and plotted on the y-axis.

All graphs use consistent fact-type colors, a percentage
scale from 0 to 100, and a horizontal reference line at 50%.

## 7. Output Files

The generated figures follow this naming convention:

```text
<model>_A_present_by_word_limit.png
<model>_A_absent_by_word_limit.png
<model>_A_mutated_by_word_limit.png
<model>_B_present_by_iteration.png
<model>_B_absent_by_iteration.png
<model>_B_mutated_by_iteration.png
```

The script also generates three aggregated CSV files displaying the exact percentages of facts present, absent, and mutated:

```text
claude_percentages.csv
gpt_percentages.csv
llama_percentages.csv
```