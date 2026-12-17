# Allergen NER on TASTEset: code for the article

Code for the article "Allergen recognition in ingredient lists: a comparison of augmented transformer variants on TASTEset". The folder layout matches the working repository, so the scripts import each other without changes. Run them from this folder.

The technical report, [technical_report.md](technical_report.md), gives the details that the article leaves out: how the reference annotation was built, how often each step of the normaliser applies, the training settings and additional results.

## Data

- `data/TASTEset.csv`: the 1000 recipes of TASTEset-2.0 (github.com/taisti/TASTEset-2.0), unchanged, MIT license (Copyright (c) 2022 taisti), see `data/LICENSE-TASTEset`. The annotation files derived from it in `data/TASTEset/` and `gold_annotation/` keep this notice. When you use TASTEset, cite: Wróblewska A., Kaliska A., Pawłowski M., Wiśniewski D., Sosnowski W., Ławrynowicz A. TASTEset – Recipe Dataset and Food Entities Recognition Benchmark. arXiv, 2022. https://doi.org/10.48550/arXiv.2204.07775
- `data/TASTEset/TASTEset_for_annotation.jsonl`: the same records as annotation input (`tasteset_prepare.py`).
- `data/TASTEset/TASTEset.golden.jsonl`: the reference annotation of the article (version of 20.10.2026), with character spans. The field `source` tells where the labels of a record come from: `human:H1`, `human:adjudicated(H2+H1)` and so on, or `llm_4way` for the one record without a human annotator. H1, H2 and H3 are the first, second and third student annotators of the article; their names were replaced with these codes. Nothing else in the file was changed.
- `data/TASTEset/splits.json`: the training, validation and test sets.
- `data/TASTEset/TASTEset.llm_annotated_agent{1,2,3,4}.jsonl` and `TASTEset.llm_4way_adjudicated.jsonl`: the four LLM annotations of the full corpus and their consensus. The raw answers are in `gold_annotation/tasteset_full_series/`.
- `gold_annotation/blind_sample_texts_tasteset.json` and `blind_annotations_*_tasteset*.json`: the 100-record pilot (texts and the answers of annotators A to D).
- `data/TASTEset/test_manual_categories.tsv`: manual categories of the test fragments that the gazetteer filter removed (input `--manual` of `seeds_analysis.py`).
- `data/OpenFoodFacts_for_annotation/part_*.annotated.jsonl`: the stage A texts from Open Food Facts with the automatic gazetteer labels. Contains data from Open Food Facts (https://world.openfoodfacts.org), available under the Open Database License (ODbL) v1.0; the individual contents are under the Database Contents License (DbCL) v1.0. These files are an adapted database and are offered under the same license, see `data/OpenFoodFacts_for_annotation/LICENSE`.

The raw exports of the student annotators and the scripts that read them (`process_doccano_tasteset.py`, `build_golden_tasteset.py` and the agreement scripts for the student pairs) are not published, so `TASTEset.golden.jsonl` is given as it is.

## Results

- `results/seeds_controls/seed{0..4}/pred/`: per-record reference and predicted fragments of every model on the validation and test sets (`<variant>_{dev,test}.jsonl`). `eval/` holds the output of `safety_eval.py`; `summary/` holds the aggregate tables and the library versions (`meta.json`).
- `results/aug_split/`: the runs with only one kind of augmented copies (substitution `sub` or recombination `rec`, with and without weights): per-record predictions in `seed{0..4}/pred/`, the output of `safety_eval.py` in `seed{0..4}/eval/`, and the aggregate tables. The other variants of this notebook were evaluated again from the same models and gave files identical to those in `results/seeds_controls/`, so they are not repeated here.

To recompute the tables of the article without training:

```bash
python3 analysis/seeds_analysis.py . results/seeds_controls analysis.json --manual data/TASTEset/test_manual_categories.tsv
```

and the intervals for the runs with one kind of augmented copies (the script looks for each prediction file in the listed folders in turn):

```bash
python3 analysis/aug_split_boot.py results/aug_split,results/seeds_controls \
  "b2_unfrozen_sub_weighted b2_unfrozen_noaug_weighted" "b2_unfrozen_rec_weighted b2_unfrozen_noaug_weighted" \
  "b2_unfrozen_aug_weighted b2_unfrozen_sub_weighted" "b2_unfrozen_aug_weighted b2_unfrozen_rec_weighted"
```

Environment of the reported runs (Google Colab, Tesla T4): Python 3.13.18, spaCy 3.8.18, spacy-transformers 2.0.3, transformers 5.24.1, torch 2.14.1+cu130. Install these versions with `pip install -r requirements.txt` (Python 3.11 or newer). The analysis scripts alone need only numpy.

## Gazetteer and normaliser

- `annotate_openfoodfacts.py`: the allergen gazetteer (`ALLERGEN_TERMS`, 14 Annex II categories) and the rule-based annotator that labels the Open Food Facts texts for stage A.
- `annotate_tasteset.py`: the same annotator adapted to recipe lines.
- `normalization/`: maps a fragment to its Annex II category (`normalize_allergen`). The safety score uses it to decide the scope of a fragment.

## Data preparation

1. `openfoodfacts_prepare.py`: splits the Open Food Facts export into parts for annotation.
2. `tasteset_prepare.py`: turns `TASTEset.csv` into `data/TASTEset_for_annotation.jsonl`.
3. `ner_training/prepare_data.py`: builds the stage A sets (`train.spacy`, `dev.spacy`) from the annotated Open Food Facts parts.

## Reference annotation of TASTEset (`gold_annotation/`)

- Pilot on 100 records: `generate_blind_sample_tasteset.py`, `build_blind_prompt_tasteset.py` and `build_blind_prompt_tasteset_phrase.py` (prompts with the guideline), `clean_blind_annotations_tasteset.py` and `resolve_phrase_annotations_tasteset.py` (answers to character offsets), `agreement_analysis_4way_tasteset.py` (Fleiss' and Cohen's κ, fragment F1), `adjudicate_gold_4way_tasteset.py`.
- Full corpus: `build_annotation_series_tasteset.py` (10 prompt batches), `resolve_annotation_series_tasteset.py`, `adjudicate_llm_4way_series_tasteset.py` (union-find clustering, majority vote, gazetteer tie-break).
- `split_tasteset.py`: 70/15/15 split by the MD5 hash of the record text. `validate_tasteset.py`: span checks and counts.
- `adjudicate_gold.py`, `adjudicate_gold_4way.py` and `agreement_analysis.py` hold the shared functions that the TASTEset scripts import.
- `annotation_guidelines*.md`: the written guideline and its addenda given to all annotators.

## Training and evaluation (`ner_training/`)

- `prepare_data_tasteset.py`: TASTEset `.spacy` sets with the labels ALLERGEN, DISCLAIMER, NEGATION.
- `augment_tasteset.py`: lexical fragment substitution and line recombination.
- `weighted_ner.py`: the weighted tagger (`weighted_ner` factory, BILUO tagger with per-label weighted cross-entropy).
- `safety_eval.py`: the safety score with overlap matching, also exact matching and the annex2 scope.
- `gazetteer_fallback.py`: the gazetteer lookup without training.
- `base_config*.cfg`: stage A (`base_config_transformer.cfg`), steps B1 and B2, the CNN baseline (`base_config.cfg`).
- Notebooks, run in this order:
  1. `colab_tasteset_retrain_gold1020.ipynb`: stage A, B1, B2 and the CNN baseline with seed 0.
  2. `colab_tasteset_seeds_controls.ipynb`: seeds 0 to 4, the three control variants and per-record predictions. It writes `eval_dump.py` and the weights-1.0 config itself.
  3. `colab_tasteset_aug_split.ipynb`: runs with only substitution or only recombination copies.

  The notebooks expect the code and data packed as `tasteset_retrain_gold1020.zip` in Google Drive (`MyDrive/tasteset_transformer/`).

## Analysis (`analysis/`)

- `seeds_analysis.py`: five-seed means with overlap and exact matching, paired bootstrap intervals (10,000 resamples of records and seeds) and the counts of reference fragments removed by the gazetteer filter, from the per-record predictions of notebook 2. Run `python3 analysis/seeds_analysis.py -h` for the arguments.
- `t099_extra.py`: additional counts reported in the article; same arguments as `seeds_analysis.py`.
- `aug_split_boot.py`: bootstrap intervals for the runs of notebook 3.

Changes made for publication: absolute local paths in `tasteset_prepare.py`, `openfoodfacts_prepare.py` and `analysis/aug_split_boot.py` were replaced with relative ones, and `analysis/aug_split_boot.py` accepts several result folders separated by commas. Nothing else was changed.
