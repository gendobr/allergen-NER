# Allergen recognition in ingredient lists: technical report

Supplement to the paper "Allergen recognition in ingredient lists: a comparison of augmented transformer variants on TASTEset" (H. Dobrovolskyi, S. Sgadov). Code, data and predictions: https://github.com/gendobr/allergen-NER.

## About this report

The paper keeps only the details that its conclusions rest on. This report gives the rest: how the reference annotation of TASTEset was built, how the records were split, how the normaliser assigns categories, the technical settings of training, results that the conclusions do not use, and further details of related work, training, results and limitations (section 7). Sections 1–3 summarise the task, the data and the evaluation so that the report can be read without the paper; the text there is taken from the paper. Tables and figures are numbered as in the paper: Tables 1 and 2 are reproduced here, Table S1 with the training settings is given only in this report, and the other tables and the figures (Table 3, Fig. 1 and so on) are in the paper. Numbers in square brackets refer to the list of sources at the end.

## 1. Task and labels

The task is to find allergen mentions in an ingredient list, mark their boundaries and assign each a category from the 14 categories of Annex II of Regulation (EU) No. 1169/2011. A missed allergen is a more dangerous error than a false positive, so the models are compared mainly by a safety score that weights a miss more heavily than a false positive (Section 3).

The study uses the labels ALLERGEN, DISCLAIMER and NEGATION. The ADDITIVE label was removed during data preparation: the reference annotation contains only three ADDITIVE fragments, and the quality of their annotation was not checked separately. DISCLAIMER stays in the label space and in the weights, although the final reference annotation, as described below, has no fragment with this label. The texts come from Open Food Facts [1], a database of product labels with their ingredient lists, and from TASTEset, in which a record is the ingredient list of a recipe, one ingredient per line. The model learns first from Open Food Facts (stage A) and then from TASTEset (stage B); both stages are described in Section 4. The prepared TASTEset files are filtered to the three labels, while the Open Food Facts files of stage A keep ADDITIVE.

A gazetteer, a dictionary compiled by hand, holds 302 allergen terms in the 14 Annex II categories; "cheese", for example, is listed under milk. The gazetteer labels the Open Food Facts texts: wherever a listed term occurs in a label, it is marked. The allergen field of Open Food Facts describes a product as a whole and does not point to words, so it served only to select the records. The gazetteer also filters the reference annotation of TASTEset, as described below, and the normaliser uses it to give every ALLERGEN fragment a category before evaluation (Section 3). The gazetteer does not apply the Annex II exemptions ("soybean oil" is listed although fully refined soybean oil is exempt), so it marks fragments of a category, not the substances whose labelling is mandatory. Because the gazetteer plays all these parts, the evaluation covers only the allergens that the gazetteer names; this restriction is called the gazetteer scope below.

## 2. Reference annotation and data split

### 2.1. Annotation of TASTEset

TASTEset comes with its own labels (FOOD, QUANTITY, UNIT, PROCESS and others), which describe the recipe and include no allergen label. The labels ALLERGEN, ADDITIVE, DISCLAIMER and NEGATION were therefore annotated anew on the 1000 records of the file TASTEset.csv from the TASTEset-2.0 repository (github.com/taisti/TASTEset-2.0); the repository description gives 1000 recipes, and the paper [3] reports 700.

**LLM pilot.** A pilot on 100 records came first. Four LLM annotators, three separate runs of one ChatGPT model, GPT-5.6, and one Gemini model (A–D below), tagged the same texts with the same written guideline and without seeing each other's output. Token by token, they agreed well: Fleiss' κ is 0.819 for the four together, and Cohen's κ averages 0.820 over the pairs. On whole fragments with exact boundaries, F1 ranged from 0.758 to 0.885 over the six pairs; annotator D, whose recall was lower throughout, is in both of the weakest pairs.

**LLM consensus over the full corpus.** The same blind four-source protocol was then run over the full corpus to give every one of the 1000 records an LLM consensus label. Fragments from the four sources were merged by union-find clustering. The label of each cluster was decided by a majority vote among the sources that proposed a fragment there, and ties were broken by a gazetteer lookup, with alphabetical order as the last resort. The gazetteer lookup resolved every tie in the corpus, and alphabetical order was never needed. Because A, B and C are runs of one model, the agreement among them is not agreement between independent annotators, and that model holds three of the four votes in the LLM consensus.

**Student annotators.** Three student annotators also labelled the records with the written guideline, which they did not follow consistently. The first labelled 999 records, the second 403 and the third 289 (Table 1). Agreement on ALLERGEN was measured between the first annotator and each of the other two, who share only 15 records with each other. With the second annotator, the binary κ is 0.859 and the F1 on overlapping fragments is 0.831; with the third, agreement was much lower, at 0.676 and 0.580. On the test set, the two pairs share 63 and 30 records, with κ of 0.864 and 0.764 and F1 of 0.831 and 0.702. The guideline leaves generic words such as "flour" unmarked when no grain is named, yet the first annotator marked such a word as ALLERGEN in 82 of the 88 records with "flour", the second in 40 of 41 and the third in 9 of 19; the gazetteer filter described below removed all these fragments. The first annotator also used ADDITIVE and DISCLAIMER far more often than the other two and put them mostly on ordinary recipe ingredients such as salt and sugar, although the guideline defines ADDITIVE as an E number (the EU code of a food additive) or the name of an additive and DISCLAIMER as a warning that an allergen may be present. From the human labels, such a fragment was kept only if it matched a formal additive name or an explicit precautionary phrase, which left three ADDITIVE fragments and no DISCLAIMER fragment in the reference annotation.

**Reference annotation.** The reference annotation gives human labels precedence and keeps only the allergen fragments that the gazetteer can normalise. Where two or more people labelled a record, their fragments are clustered and voted on in the same way as in the LLM consensus above; where one person did, that person's labels stand. The LLM consensus fills in only the records that nobody labelled, which is one training record. Every fragment is then filtered: spurious matches such as "butter" in "cocoa butter" are dropped, and an ALLERGEN fragment is kept only if the normaliser maps it to one of the 14 Annex II categories. This last condition, the gazetteer filter, removed 742 of the 1655 ALLERGEN fragments left after the voting in the training set, 121 of 322 in the validation set and 127 of 284 in the test set.

A hand check of the 127 test fragments that the filter removed shows what the gazetteer scope leaves out. Of them, 46 are not regulated allergens (honey, bacon) or are stray words such as "cooked". Another 48 are regulated allergens that the gazetteer does not list, named directly or through a product of fixed composition: 32 are cereals containing gluten, such as flour and bread, 9 are mayonnaise (eggs), and the rest are milk, fish and soybeans. Unlike the guideline, this check counts bare "flour" and "bread". The other 33 are composite products such as cake mix or margarine, whose allergens depend on the recipe or brand. Implicit sources thus follow the rule of the gazetteer: a product is kept only if it is or contains a listed term and gets one category, so soy sauce counts as soybeans, not wheat.

Table 1 gives the number of fragments of each label in each set. The reference annotation has no DISCLAIMER fragment, so nothing can be learned or measured for this label. NEGATION is rare; in a line such as "dairy-free milk" the guideline tags the negation and leaves "milk" unmarked, which the reference annotation does in two of the four records with this line.

Table 1

**Records and labelled fragments in the TASTEset sets**

| Set                         | Records | One | Two | Three | ALLERGEN | DISCLAIMER | NEGATION |
|-----------------------------|---------|-----|-----|-------|----------|------------|----------|
| Training                    | 711     | 225 | 472 | 13    | 913      | 0          | 14       |
| Validation                  | 149     | 49  | 99  | 1     | 201      | 0          | 3        |
| Test                        | 140     | 48  | 91  | 1     | 157      | 0          | 4        |
| Training after augmentation | 2741    | --  | --  | --    | 5171     | 0          | 74       |

*Note.* One, Two, Three: records labelled by one, two or three human annotators.

### 2.2. Training, validation and test sets

The 1000 records are divided into a training set of 711 records, a validation set of 149 and a test set of 140 by the MD5 hash of their text. Of every 100 hash values, 70, 15 and 15 go to the three sets, so identical texts cannot land in different sets. A check on lowercased texts with collapsed whitespace found no duplicate across the sets either. Recipes that share most of their lines were searched for with the Jaccard index over the lines of two records: no validation or test record reaches 0.8 against a training record, and four reach 0.5, three in the validation set and one in the test set. Single lines do repeat: 26% of the validation and test lines, mostly short ones such as "1 teaspoon salt", also occur in the training set. The validation set is used for early stopping and for choosing the best variant. The test set took no part in training or in these choices.

Leaving out the four records with a Jaccard index of at least 0.5 changes no test score in Table 3 and moves the validation scores by at most 0.011.

### 2.3. Augmentation

Augmentation of the training set needs no new annotation. Lexical fragment substitution changes the fragment and keeps its context: if an ALLERGEN fragment normalises to an Annex II category, the record is copied with another gazetteer term of that category in its place, so "milk" in the line "milk powder" is replaced with "mozzarella", giving "mozzarella powder". Line recombination, conversely, changes the context and keeps the fragment. No fragment crosses a line boundary, so lines without fragments (filler) can be replaced with random lines from other training records and the order of the lines shuffled without touching the lines that contain fragments; a replacement line that contains a fragment brings its label with it. Each of the 506 training records with an ALLERGEN fragment gives two substitution copies, and each of the 509 records with any labelled fragment gives two recombined copies, a filler line being replaced with probability 0.7 (random seed 0). With these 1012 and 1018 copies, the augmented training set has 2741 records (the last row of Table 1), and the number of ALLERGEN fragments per record rises from 1.28 to 1.89, as records without fragments are not copied. Only the training set is augmented: the replacement lines come from training records, and the validation and test sets contain no augmented record. All variants with augmentation use the same augmented training set.

## 3. Safety score and normaliser

A predicted fragment counts as found if it shares at least one character with a reference fragment of the same label in the same record; this is the overlap criterion. The matching is one-to-one: the reference fragments are taken in text order, and each takes the first predicted fragment, also in text order, that overlaps it and is not yet matched. A long predicted fragment that covers two reference fragments therefore counts for the first of them and leaves the second as a miss, and of two predicted fragments inside one reference fragment the second is a false positive. If the model marks only "halibut" where the reference has "halibut fillets", the fish is still flagged, so a partial match counts in full. The allergen category takes no part in the matching. It only decides, before the matching and for each fragment by its own text, whether the fragment is counted at all, as described at the end of this section; a reference fragment overlapped only by a predicted fragment without a category is therefore a miss. The evaluation script also counts matches under the exact-boundary criterion, which requires both boundaries to coincide; Table 5 gives the scores under it. By the overlap criterion, the found fragments *TP~l~*, the misses *FN~l~* and the false positives *FP~l~* are counted for each label *l*.

Each miss is weighted by the risk it carries (Table 2), and each false positive costs 1.

Table 2

**Miss weights for the safety score**

| Label      | Weight of a miss, $w_{l}^{\text{FN}}$ |
|------------|---------------------------------------|
| ALLERGEN   | 10.0                                  |
| DISCLAIMER | 6.0                                   |
| NEGATION   | 1.5                                   |

Total weighted cost of errors:

$$\text{cost} = \sum_{l}^{}\left( w_{l}^{\text{FN}} \cdot FN_{l} + w_{l}^{\text{FP}} \cdot FP_{l} \right) \tag{1}$$

The total weighted number of reference entities, which also serves as the normalisation denominator:

$$\text{total} = \sum_{l}^{}w_{l}^{\text{FN}} \cdot \left( TP_{l} + FN_{l} \right) \tag{2}$$

Safety score:

$$\text{safety\_score} = 1 - \frac{\text{cost}}{\text{total}} \tag{3}$$

A missed allergen is the main hazard, so it carries the highest weight. A missed precautionary statement ("may contain traces of ...") also hides a risk, but it speaks of probability and does not name any present ingredient, so its weight is lower. A missed negation (for example, "gluten-free") is the least dangerous: the system does not learn of the declared absence of an allergen and errs on the conservative, safer side. Neither the models nor the evaluation remove an ALLERGEN mark because of a NEGATION fragment, so a false NEGATION costs a check like any other false positive. The false positive weight, $w_{l}^{\text{FP}}$, is the same for all labels and equals 1.0, taken as the price of one extra check, which was not measured. ADDITIVE has no row in Table 2: the three sets have no ADDITIVE fragment, so its miss weight in the evaluation script (3.0) is never applied, and a predicted ADDITIVE fragment is a false positive. The parser inherits ADDITIVE from stage A, and in every run each of the four parser variants predicted one such fragment on the test set and none on the validation set. All these weights are the authors' choice. They were not calibrated against clinical, regulatory or operational data, so the safety score is a research metric for comparing the variants, and a high value does not show that a model is safe for consumers.

Before counting, the normaliser gives every ALLERGEN fragment a category from the gazetteer that labelled the stage A data. It first looks for an exact match of the fragment text among the gazetteer terms, regardless of case or spaces. If there is none, it takes the longest gazetteer term that occurs in the fragment as a whole word: "mozzarella cheese" contains the term "cheese" and returns the category milk. If that fails too, it applies fuzzy matching with Python's difflib at a similarity threshold of 0.84 (difflib's ratio of matching characters, from 0 to 1), which catches a misspelt or inflected term. An ALLERGEN fragment with no match at any step has no category and is left out of the count: it is neither a miss nor a false positive. Every safety score in the tables is computed this way.

On the reference fragments, this rule removes nothing: the reference annotation was already filtered with the same normaliser, so all 157 test ALLERGEN fragments have a category. Of them, 135 are matched at the first step, 20 at the second and 2 at the third; the counts are 775, 126 and 12 in the training set and 173, 25 and 3 in the validation set. The 17 fuzzy matches were checked by hand, and three are wrong. One is "brine" in the test set: the fuzzy step matches it to the cheese name "brie", so the gazetteer filter kept this fragment in the reference annotation under milk, and every model misses it. The other two are "pie", filed twice under fish in the training set. Of the predicted test fragments, the rule leaves out 12 to 23 per run for the frozen weighted taggers and at most 14 for the other variants. If these were counted as false positives, the best variant would have a mean test score of 0.9638 instead of 0.9671 (Table 3) and would stay first among the trained variants, while the frozen weighted taggers would fall from 0.9305 to about 0.92, level with the unfrozen parsers.

## 4. Models and training

Every pipeline combines a pretrained transformer, roberta-base [7] with 125 million parameters, with an NER head that assigns labels to the tokens; Table S1 names the spaCy components. A pooling layer averages the vectors of the subwords of each token (roberta-base splits rare words into smaller pieces) into one vector and passes it to the NER head; the gradient from the NER head reaches an unfrozen transformer in full. Both NER heads, the parser and the weighted tagger, attach to this layer, and only one of them is active in a training run (Fig. 2); the plain tagger differs from the weighted one only in the loss. Fig. 2 names the three labels of this study; both NER heads also keep ADDITIVE.

A long ingredient list does not fit into the transformer at once, so it is cut into windows of 128 tokens, starting every 96 tokens. roberta-base accepts at most 512 subwords; at stage A, several examples triggered a length warning, and the subwords beyond the limit were truncated, which probably costs very little quality; this was not measured.

The parser goes through a line token by token and at each token chooses an action: begin a fragment, continue it, close it, or skip the token. In training, each predicted action is checked against an oracle, a procedure that computes the cost of every possible action from the position in the sentence and the reference annotation (the oracle cost: how far an action deviates from the correct one), and the lowest-cost action is taken as correct. This is a form of imitation learning: the model is taught to imitate the oracle and does not maximise a quality metric directly. The parser computes its gradient within its own code from the difference between the predicted and oracle action values, which leaves no place to multiply in a weight per label. Its action classifier has a hidden layer of width 64 and a maxout nonlinearity of two linear pieces (it takes the larger of two linear functions); the upper projection layer, an extra layer before the action scores, is turned off, which is the norm in spaCy when the input vectors come from a transformer.

The weighted tagger was written because of this limitation. It is a token-level BILUO tagger on the same pooling layer, without a CRF layer, and it assigns each token one of 17 tags: O, or B, I, L or U combined with ALLERGEN, DISCLAIMER, NEGATION or ADDITIVE. The cross-entropy of a token is multiplied by the weight of its true label (Table S1); in the plain tagger every weight is 1. Standard cross-entropy, like the oracle cost of the parser, treats a missed fragment the same as a spurious one, so the trade-off between precision and recall is left to the class distribution in the data. With the weights, labelling an ALLERGEN token as O costs five times as much as labelling an O token as ALLERGEN (six times for DISCLAIMER), so the tagger tends to mark uncertain fragments, at the cost of more false positives. The weights act only in training; the safety score is used only in evaluation.

The training weights start from the miss weights of Table 2 but differ from them. ALLERGEN gets 5.0, half its miss weight, and DISCLAIMER 6.0, the reverse of their order in Table 2. Both values were set by hand: DISCLAIMER was placed above ALLERGEN as the label expected to be the rarer one, while a missed allergen is still treated as the more dangerous error. NEGATION keeps its miss weight of 1.5, the lowest, in line with its lowest risk. No token in the reference annotation has the true label DISCLAIMER, so this weight never enters the loss. In effect, the weighted tagger differs from the plain one by the weight 5.0 on ALLERGEN tokens and 1.5 on NEGATION tokens.

The transformer is either frozen, so that only the NER head learns, or unfrozen, so that both learn. Freezing keeps the pretrained weights intact, so that a small training set cannot overwrite them, but the model adapts only through the NER head; unfreezing lets the transformer adapt as well, at the risk of destroying what it learned before, which is why the unfrozen runs use a lower learning rate (Table S1).

Training runs in two stages (Fig. 1). In stage A (pretraining on Open Food Facts), the model starts from the pretrained roberta-base weights with a newly initialised NER head, and both are updated on the Open Food Facts texts labelled by the gazetteer. Stage B (fine-tuning on TASTEset) has two steps. Step B1 (training the NER head on a frozen transformer) uses the original training set of 711 records and starts from the stage A model: the parser takes its transformer and NER head, while the two taggers take only the transformer and are newly initialised. Step B2 (final training, frozen or unfrozen) continues from the B1 model of the same branch, on the original or the augmented training set, so for each seed the four parser variants share one B1 model. The unfrozen taggers continue the B1 tagger. The frozen ones take from B1 only the transformer, which B1 left unchanged, so their newly initialised NER heads are in effect trained directly on the stage A transformer; their arrow from B1 in Fig. 1 stands for the transformer alone.

The training chain is shown in Fig. 1 of the paper. Ten transformer variants result, eleven with the CNN baseline. The CNN baseline is trained outside this chain (Fig. 3): it has no transformer and no stage A pretraining and learns directly from the original TASTEset training set (711 records, no augmentation). Its embedding layer hashes four token features and uses no static vectors, and a convolutional encoder works on top of it (Table S1). The standard parser then works on the output of the encoder, here with the upper projection layer turned on, because the baseline has no transformer to supply context.

Every stage B model and the CNN baseline were trained five times, with seeds from 0 to 4. Stage A was trained once and the augmented training set was generated once, so the spread between seeds does not cover them. The runs were made in Google Colab with spaCy 3.8.18 and spacy-transformers 2.0.3, the stage B transformer pipelines on a Tesla T4 GPU and the CNN baseline on a CPU. Table S1 lists the settings. The transformer pipelines use Adam with a linear schedule and a warm-up. The learning rate is 5e-5 at stage A, where the transformer is updated on the large Open Food Facts set, and in the frozen runs of stage B, where only the NER head is trained; the unfrozen B2 runs use 1e-5 so as not to destroy the weights learned before. Training stops early if the entity F1 on the validation set has not improved for 1600 steps, and the checkpoint with the highest entity F1 is kept; the safety score takes no part in this choice.

Three base configuration files cover the B2 variants: one for the parser on a frozen transformer, one for the unfrozen transformer with either NER head and one for the tagger on a frozen transformer.

Table S1

**Settings of the transformer pipelines and the CNN baseline**

| Setting                                      | Transformer pipelines                                  | CNN baseline                                               |
|----------------------------------------------|--------------------------------------------------------|------------------------------------------------------------|
| spaCy components                             | TransformerModel.v3 (spacy-transformers), strided\_spans.v1, TransformerListener (reduce\_mean, grad\_factor = 1.0) | Tok2Vec: MultiHashEmbed.v2 and MaxoutWindowEncoder.v2 (HashEmbedCNN settings), Tok2VecListener |
| NER head                                     | TransitionBasedParser.v2 (parser) or spacy.Tagger.v2 with label-weighted loss (tagger) | TransitionBasedParser.v2 (parser) |
| Token representation                         | roberta-base, windows of 128 tokens starting every 96  | hash embeddings and a convolutional encoder               |
| Embedding features                           | --                                                     | NORM, PREFIX, SUFFIX, SHAPE                                |
| Hash sizes                                   | --                                                     | 5000, 1000, 2500, 2500                                     |
| Encoder width, depth, window, maxout pieces  | --                                                     | 96, 4, 1, 3                                                |
| Parser: hidden width, maxout pieces          | 64, 2                                                  | 64, 2                                                      |
| Upper projection layer (use\_upper)          | off                                                    | on                                                         |
| Optimiser                                    | Adam, β1 = 0.9, β2 = 0.999                             | Adam, β1 = 0.9, β2 = 0.999                                 |
| L2 weight decay                              | 0.01                                                   | 0.01                                                       |
| Gradient clipping (grad\_clip)               | 1.0                                                    | 1.0                                                        |
| Learning rate                                | 5e-5 at stage A and frozen, 1e-5 unfrozen                | 0.001                                                      |
| Schedule                                     | linear, warm-up of 250 steps                           | constant, no warm-up                                       |
| Maximum steps (max\_steps)                   | 8000 at stage A, 20000 at B1 and B2                    | 20000                                                      |
| Early stopping (patience)                    | 1600 steps                                             | 1600 steps                                                 |
| Checkpoint and early-stopping metric         | ents\_f (entity F1) on the validation set             | ents\_f (entity F1) on the validation set                 |
| Evaluation (eval\_frequency)                 | every 200 steps                                        | every 200 steps                                            |
| Batcher                                      | batch\_by\_padded, size 2000, discard\_oversize = true | batch\_by\_words, size from 100 to 1000 in steps of ×1.001 |
| Dropout                                      | 0.1                                                    | 0.1                                                        |
| Loss weights by label (weighted tagger only) | ALLERGEN 5.0, DISCLAIMER 6.0, NEGATION 1.5, O 1.0      | --                                                         |

## 5. Additional results

All results follow the conventions of the paper: they are computed within the gazetteer scope, fragments are matched by the overlap criterion unless stated otherwise, every score is a mean over five seeds, and a difference between two variants is given with a 95% paired bootstrap interval (10,000 resamples of records and seeds); an effect is called detected if the interval excludes zero.

### 5.1. Preliminary runs with an earlier stage A model

Preliminary runs with an earlier stage A model, whose scores are not given here, did not demonstrate a benefit of the loss weights. In these runs, the unfrozen weighted tagger was trained on a separate rebalanced augmented set and the unfrozen parser on the ordinary one, so the data differed as well as the loss. These runs were scored on the test set.

### 5.2. Identical validation scores of the frozen taggers

The three frozen taggers have the same validation score in every run: their predictions differ in boundaries and in ALLERGEN fragments without a category, and this score counts neither difference.

### 5.3. Loss weights under the exact-boundary criterion

Under the exact-boundary criterion, the loss weights have a detected effect: on the augmented set they raise the test score of the frozen tagger by 0.065 (0.020 to 0.117), while for the unfrozen tagger no effect was detected (0.004, −0.034 to 0.040).

### 5.4. Stable misses of the frozen parser

The frozen parser without augmentation has 16.0 ALLERGEN misses on average on the test set, 13 of them in every run: "halibut fillets", "brine" and 11 milk products (sour cream, cheese, and cheese names such as parmesan, cheddar, Asiago, feta, mozzarella and pepperjack).

### 5.5. Errors counted by record and category; further normaliser errors

Counted by record and category instead of by fragment, the best variant misses nothing on the test set, with 9.2 false record-category pairs on average; the lookup also misses nothing and has 9. A hand check of the categories of all 157 test fragments found two more errors of the normaliser: "almond butter" and "soy yogurt" are filed under milk, so 93 of the 96 milk fragments are milk products. The best variant found both in every run.

## 6. Reproducibility

The repository https://github.com/gendobr/allergen-NER holds everything needed to recompute the tables of the paper without training. The per-record reference and predicted fragments of every model on the validation and test sets are in `results/seeds_controls/seed{0..4}/pred/`, and the tables are recomputed with

```bash
python3 analysis/seeds_analysis.py . results/seeds_controls analysis.json --manual data/TASTEset/test_manual_categories.tsv
```

Environment of the reported runs (Google Colab, Tesla T4): Python 3.13.18, spaCy 3.8.18, spacy-transformers 2.0.3, transformers 5.24.1, torch 2.14.1+cu130.

| What | Where in the repository |
|---|---|
| TASTEset-2.0 records, unchanged (MIT licence) | `data/TASTEset.csv` |
| Reference annotation (version of 20.10.2026), with the source of each record's labels | `data/TASTEset/TASTEset.golden.jsonl` |
| Training, validation and test sets | `data/TASTEset/splits.json`, `gold_annotation/split_tasteset.py` |
| Four LLM annotations of the full corpus and their consensus | `data/TASTEset/TASTEset.llm_annotated_agent{1,2,3,4}.jsonl`, `TASTEset.llm_4way_adjudicated.jsonl` |
| LLM pilot on 100 records | `gold_annotation/blind_*_tasteset*.json`, `agreement_analysis_4way_tasteset.py` |
| Written guideline | `gold_annotation/annotation_guidelines*.md` |
| Gazetteer and the annotator of the stage A texts | `annotate_openfoodfacts.py` (`ALLERGEN_TERMS`) |
| Stage A texts with gazetteer labels (ODbL) | `data/OpenFoodFacts_for_annotation/part_*.annotated.jsonl` |
| Normaliser | `normalization/` (`normalize_allergen`) |
| Manual categories of the test fragments removed by the gazetteer filter | `data/TASTEset/test_manual_categories.tsv` |
| Augmentation | `ner_training/augment_tasteset.py` |
| Weighted tagger | `ner_training/weighted_ner.py` |
| Safety score, overlap and exact matching | `ner_training/safety_eval.py` |
| Gazetteer lookup without training | `ner_training/gazetteer_fallback.py` |
| Training configurations | `ner_training/base_config*.cfg` |
| Training notebooks (run in order) | `colab_tasteset_retrain_gold1020.ipynb`, `colab_tasteset_seeds_controls.ipynb`, `colab_tasteset_aug_split.ipynb` |
| Bootstrap analysis | `analysis/seeds_analysis.py`, `analysis/t099_extra.py`, `analysis/aug_split_boot.py` |

The raw exports of the student annotators and the scripts that read them are not published, as they contain personal data; the reference annotation is given as it is, with the annotators replaced by the codes H1, H2 and H3.

## 7. Further details from the paper

This section keeps details that the paper leaves out because its conclusions do not rest on them. The sentences are taken from the paper; the source of each is named in the heading. Works not listed in the Sources of this report are given under "Sources of section 7".

### 7.1. Related work (paper, "Analysis of research and publications")

Few-shot NER. StructShot by Yang and Katiyar (2020) adds a structural constraint on the compatibility of neighbouring tags and outperforms contemporary meta-learning few-shot NER methods (trained on many small tasks so as to adapt quickly to a new one) by 6–16 F1 points. Few-NERD (Ding et al., 2021), a dataset built for few-shot NER, contains 188,238 sentences, and TASTEset has 1000 records in total.

Distant supervision. Meng et al. (2021) add a noise-robust loss function, a generalised cross-entropy that drops the tokens whose distant label the model finds unreliable, and self-training augmented by a language model.

Active learning. Shen et al. (2017) show that for NER active learning achieves practically the same quality with only 25% of the volume of a randomly labelled set.

Food NER corpora. The FoodBase corpus (Popovski et al., 2019) holds 1000 curated recipes with 12,844 food entity annotations, tagged with semantic tags from the Hansard corpus, and 21,790 more recipes annotated automatically. Stojanov et al. (2021) fine-tune BERT models on FoodBase, and the TASTEset authors [3] report an F1 of 0.935 for their best baseline, BERT-large, over all nine entity types. The rule-based method FoodIE (Popovski et al., 2019) reports an F1 of 96% for food entities, and a survey (Popovski et al., 2020) compares it with three ontology-based NCBO annotators on 1000 manually annotated recipes. BuTTER (Cenikj et al., 2020), a BiLSTM-CRF model, is the first food NER method trained on a corpus, FoodBase, with a macro F1 (the mean of the F1 values over the entity types) of 0.946 for its best model.

Size of TASTEset. The TASTEset training set is small by NER standards. Counted in records before augmentation (711), it is about five times smaller than the training file of WNUT-2017 (Derczynski et al., 2017) and more than twenty times smaller than that of CoNLL-2003 (Tjong Kim Sang and De Meulder, 2003); a tweet or a news sentence is shorter than a TASTEset ingredient list, but the difference remains large.

### 7.2. Training (paper, "Training")

The frozen parser without augmentation repeats its B1 run with the schedule restarted.

### 7.3. Results (paper, "Results")

Negations and the lookup. The lookup, whose patterns also mark negations and precautionary statements, found none of the 4 NEGATION fragments of the test set and 2 of the 3 of the validation set, with one false one. Augmentation raises the number of training NEGATION fragments from 14 to 74 by repeating the lines that contain them, which adds no new wording.

Milk. The two frozen parsers find 81.0 and 81.6 of the 96 test milk fragments on average, and the best variant 93.0.

Misses of the best variant. Of the 3.0 allergens that the best variant misses on average on the test set, two recur in every run ("cheese" in "low-fat parmesan cheese" and "brine" in "olive brine"). Of the other misses of the best variant, "cheddar" occurs in four runs and "mozzarella" in one.

### 7.4. Limitations (paper, "Limitations")

Open Food Facts is labelled by the gazetteer, not by people. A high score at stage A therefore shows only that the model has learned the rules of the gazetteer. The stage A model kept for stage B (model-best) reaches an entity F1 of 0.998 on the stage A validation set, which is also labelled by the gazetteer: 0.998 for ALLERGEN, 0.999 for ADDITIVE, 0.908 for DISCLAIMER and 0.963 for NEGATION. This is spaCy's entity F1 with exact boundaries, not the safety score.

For other languages, the approach could be repeated with a multilingual transformer and annotated data in that language; this was not tested.

## Sources

1. Open Food Facts. Open Food Facts Database [Data set]. 2025. URL: https://world.openfoodfacts.org/data (accessed: 10.12.2026).

3. Wróblewska A., Kaliska A., Pawłowski M., Wiśniewski D., Sosnowski W., Ławrynowicz A. TASTEset --- Recipe Dataset and Food Entities Recognition Benchmark. arXiv. 2022. DOI: 10.48550/arXiv.2204.07775.

6. Liu Y., Ott M., Goyal N., Du J., Joshi M., Chen D., Levy O., Lewis M., Zettlemoyer L., Stoyanov V. RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv. 2019. DOI: 10.48550/arXiv.1907.11692.

### Sources of section 7

Cenikj G., Popovski G., Stojanov R., Koroušić Seljak B., Eftimov T. BuTTER: BidirecTional LSTM for Food Named-Entity Recognition. 2020 IEEE International Conference on Big Data (Big Data). 2020. P. 3550--3556. DOI: 10.1109/BigData50022.2020.9378151.

Derczynski L., Nichols E., van Erp M., Limsopatham N. Results of the WNUT2017 Shared Task on Novel and Emerging Entity Recognition. Proceedings of the 3rd Workshop on Noisy User-generated Text (W-NUT 2017). 2017. P. 140--147. DOI: 10.18653/v1/W17-4418.

Ding N., Xu G., Chen Y., Wang X., Han X., Xie P., Zheng H., Liu Z. Few-NERD: A Few-shot Named Entity Recognition Dataset. Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing, Volume 1: Long Papers. 2021. P. 3198--3213. DOI: 10.18653/v1/2021.acl-long.248.

Meng Y., Zhang Y., Huang J., Wang X., Zhang Y., Ji H., Han J. Distantly-Supervised Named Entity Recognition with Noise-Robust Learning and Language Model Augmented Self-Training. Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2021. P. 10367--10378. DOI: 10.18653/v1/2021.emnlp-main.810.

Popovski G., Koroušić Seljak B., Eftimov T. FoodBase corpus: a new resource of annotated food entities. Database. 2019. Vol. 2019. Article baz121. DOI: 10.1093/database/baz121.

Popovski G., Kochev S., Koroušić Seljak B., Eftimov T. FoodIE: A Rule-based Named-entity Recognition Method for Food Information Extraction. Proceedings of the 8th International Conference on Pattern Recognition Applications and Methods (ICPRAM 2019). 2019. P. 915--922. DOI: 10.5220/0007686309150922.

Popovski G., Koroušić Seljak B., Eftimov T. A Survey of Named-Entity Recognition Methods for Food Information Extraction. IEEE Access. 2020. Vol. 8. P. 31586--31594. DOI: 10.1109/ACCESS.2020.2973502.

Shen Y., Yun H., Lipton Z.C., Kronrod Y., Anandkumar A. Deep Active Learning for Named Entity Recognition. Proceedings of the 2nd Workshop on Representation Learning for NLP. 2017. P. 252--256. DOI: 10.18653/v1/W17-2630.

Stojanov R., Popovski G., Cenikj G., Koroušić Seljak B., Eftimov T. A Fine-Tuned Bidirectional Encoder Representations From Transformers Model for Food Named-Entity Recognition: Algorithm Development and Validation. Journal of Medical Internet Research. 2021. Vol. 23, No. 8. Article e28229. DOI: 10.2196/28229.

Tjong Kim Sang E.F., De Meulder F. Introduction to the CoNLL-2003 Shared Task: Language-Independent Named Entity Recognition. Proceedings of the Seventh Conference on Natural Language Learning at HLT-NAACL 2003. 2003. P. 142--147. DOI: 10.3115/1119176.1119195.

Yang Y., Katiyar A. Simple and Effective Few-Shot Named Entity Recognition with Structured Nearest Neighbor Learning. Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP). 2020. P. 6365--6375. DOI: 10.18653/v1/2020.emnlp-main.516.
