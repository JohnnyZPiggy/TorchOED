# Phase S RQ1 — Third Prospective Pre-Registered Dataset (#2284)

Frozen **before** any feature extraction, selection, or training on `coastalcph/lex_glue` (`ledgar`).

## Dataset Selection and Skipped Candidates

Per the #2284 Issue body and the Architect ruling (2026-12-24 15:10 CET), take the **first** candidate whose Hugging Face dataset card states an open licence (CC-BY, CC-BY-SA, CC0, ODC, Apache-2.0, or MIT; no NC):

1. `community-datasets/yahoo_answers_topics` (`6652a1e7c94f7260a0bfd0c9092dd48e2d536ea1`) — **skipped**: `cardData.license: ['unknown']`, `README.md` Licensing Information says `[More Information Needed]`.
2. `fancyzhx/ag_news` (`eb185aade064a813bc0b7f42de02595523103ca4`) — **skipped**: `cardData.license: ['unknown']`, `README.md` Licensing Information says `[More Information Needed]` (and references non-commercial source corpus).
3. `SetFit/20_newsgroups` (`f1b91292074e7cfb69be58b642d583ec262f30ed`) — **skipped**: `cardData.license: None`, no license statement in `README.md`.
4. `dair-ai/emotion` (`cab853a1dbdf4c42c2b3ef2173804746df8825fe`) — **skipped**: `cardData.license: ['other']`, `README.md` says "educational and research purposes only".
5. `coastalcph/lex_glue`, config `ledgar` (`c23fdff1a6bf74e0e1a71cb86f1e781d37da888c`) — **selected**: HF dataset card API `cardData.license: ['cc-by-4.0']`, tag `license:cc-by-4.0`, YAML frontmatter lines 8–9 `license: [cc-by-4.0]` (note: README body line 828 under `### Licensing Information` still says `[More Information Needed]`).

## Dataset and Protocol

- **Dataset:** `coastalcph/lex_glue` (config `ledgar`, 100 contract-provision classes)
- **Revision SHA:** `c23fdff1a6bf74e0e1a71cb86f1e781d37da888c`
- **Card license:** `cc-by-4.0` (verified on Hugging Face dataset card API and README YAML frontmatter)
- **Model:** `HuggingFaceTB/SmolLM2-135M` @ `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`
- **Text format:** `text` field directly (single-label contract provision paragraph)
- **Split seed:** `1487`
- **Splits** (index SHA-256 computed with `benchmarks/p14/cases.py:index_record`, sorted `<i8`):
  - `pool`: 15 000 rows from `train` (60 000 total) — `randperm(60000, seed=1487)[:15000]`, sha256 `12bf185f82eb91b701e7941b85581c5590c845a89bec9a5e774097456ed870ac`
  - `validation`: 1 000 rows from `test` (10 000 total) — `randperm(10000, seed=1487)[:1000]`, sha256 `af867936d6b1c5693aba271171623f72f6cd7f9f981e7e5f219fa6e91ec5d206`
  - `held_out`: 4 500 rows from `test` (10 000 total, disjoint from `validation`) — `randperm(10000, seed=1487)[1000:5500]`, sha256 `13bd0c312ced0f35aea08d0706b4e152a2dccc18adee65d2cd221e4dd97d8020`
- **Protocol:** `benchmarks/p14/rq1.py` (`_eval_dataset`, `_train_linear_probe`, D1–D4 diagnostics, `alpha` selected on validation from `(1e-4, 1e-3, 1e-2, 1e-1)`), `k ∈ {500, 2000}`, 5 `random` seeds `(0, 1, 2, 3, 4)`, `MAX_SEQ_LEN = 32`, `SVD_DIM = 64`.

## Pre-registered Predictions (word for word from #2284)

- **P1:** at k = 500 and k = 2 000, `logdet` held-out accuracy < the mean of 5 `random` seeds.
- **P2:** at both k, the `logdet` D4 leverage ratio is ≥ 1.5 and the D3 norm ratio is ≥ 1.2.
- **P3 (warning rule):** in each cell (selector ∈ {`logdet`, `diversity`} × k), "D3 ≥ 1.2 or D4 ≥ 1.5" predicts "accuracy < random mean − 2 pp". Score hits out of 4.
