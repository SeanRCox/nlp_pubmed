BERT vs. zero-shot LLM for drug–gene relations in colon cancer

This project compares two ways of labeling relations between drugs and genes in biomedical abstracts:

BiomedBERT, fine-tuned on the BioRED corpus.
Claude Sonnet 5.5, prompted zero-shot, with no training examples.

It has two parts. The first scores both systems on the BioRED dev split. The second scores both on 313 drug–gene candidate pairs from 2,000 PubMed colon cancer abstracts, using ChEMBL as the answer key.

The write-up is in report/final_paper.md. This README explains how to re-run the pipeline, what it costs and how long it takes.

Requirements
Python 3.10 or newer.
The runs for this project were done on an NVIDIA GeForce RTX 3060 Laptop GPU. 
An Anthropic API key with credit. Set it as an environment variable.
Internet access to NCBI (PubMed, PubTator), ChEMBL, and the HGNC gene table.

Step-by-step run order

Step-by-step run order

Run everything from the project root. The scripts use relative paths for data/, models/, and results/.

Part 1: BioRED benchmark
#	Command	What it does	Output
1	python phase1_process_biored.py	Parses BioRED and builds the tables.	data/processed/biored_*.csv
2	python phase2_process_families.py	Makes the family-level split (seed 6900).	data/processed/biored_split.csv
3	python phase3_finetune.py	Fine-tunes BiomedBERT with 3 seeds.	models/seed{1,2,3}.pt, models/labels.json, results/phase3_dev_log.csv
—	Check data/label_definitions.json	The nine label definitions for the zero-shot prompt. These are drafted by me from the BioRED scheme, not from the official guideline. Check them before step 4 (the dev run).	—
4	python phase4_llm_zero_shot.py	Runs Sonnet zero-shot on the dev split as one Message Batch.	results/phase4_*.jsonl, results/phase4_summary.csv

Part 2: Colon cancer application
#	Command	What it does	Output
5	python phase5_get_colon_data.py	Searches PubMed one year at a time and draws 2,000 abstracts (seed 6900).	data/colon/colon_sample.csv
6	python phase6_ground_truth.py	Builds the ChEMBL answer key for 16 drugs and tags drugs and genes with PubTator3.	data/colon/colon_candidates.csv
7	python phase7_run_models.py	Runs BiomedBERT (seed 3) and the Sonnet direct-target batch.	data/colon/colon_predictions.csv, results/colon_batch_direct_target_claude-sonnet-5-5.txt
8	python phase8_score_models.py	Computes scores, intervals, McNemar tests, and the 20-pair hand-check sample.	results/colon_scores.csv, data/colon/colon_handcheck.csv
—	python make_figures.py and python make_fig3_pr.py	Draws Figure 1 and Figure 2.	report/figures/

How long it takes and what it costs

Step	Rough time	Notes
1–2 (data prep)	minutes	Local work.
3 (BiomedBERT training, 3 seeds × 3 epochs)	many hours	The main cost in time. Depends heavily on the GPU. 
4 (dev, Sonnet batch)	under an hour to about a day	Batches usually finish within an hour. The documented window is 24 hours.
5 (PubMed sample)	tens of minutes	About 27 year-by-year searches plus fetches. NCBI rate limits slow this down.
6 (ChEMBL and PubTator)	tens of minutes	Rate-limited by the APIs.
7 (colon batch)	under an hour to about a day	Same as step 6, for 313 pairs.

Cost. The LLM calls are small. The dev batch and the colon batch together cost a few dollars at the batch rate. Total cost was under $10. 