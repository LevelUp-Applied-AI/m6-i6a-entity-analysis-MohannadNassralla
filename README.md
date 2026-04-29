# Integration 6A — Entity Analysis Pipeline

Module 6 Week A integration task for AI.SPIRE Applied AI & ML Systems.

Build a corpus-level entity analysis pipeline that processes climate articles, extracts entities, computes statistics, and produces visualizations.

## Setup

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Tasks

Complete the six functions in `entity_analysis.py`:
1. `load_corpus(filepath)` — Load the climate articles dataset
2. `preprocess_corpus(df)` — Add a language-aware `processed_text` column (NFC normalization; Arabic rows pass through without crashing; raw `text` preserved for NER)
3. `run_ner_pipeline(df, nlp)` — Filter to English and extract entities using the injected spaCy pipeline
4. `aggregate_entity_stats(entity_df, articles_df)` — Compute top entities, label counts, co-occurrence pairs, and per-category breakdown
5. `visualize_entity_distribution(stats, output_path)` — Create a bar chart of top entities
6. `generate_report(stats, co_occurrence)` — Produce a structured entity analysis report string

## Submission

1. Create a branch: `integration-6a-entity-analysis`
2. Complete `entity_analysis.py`
3. Open a PR to `main`
4. Paste your PR URL into TalentLMS → Module 6 Week A → Integration 6A

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.




1. Key FindingsThe most prominent entities are typically GPE (Countries/Cities) and ORG (Organizations like the IPCC or UN). These dominate the corpus because climate change is discussed as a matter of international diplomacy and institutional science. DATE entities also appear frequently, often referring to targets like "2030" or "2050," framing climate change as a future-oriented deadline.2. Patterns Across CategoriesPolicy Articles: Show a significantly higher density of ORG and LAW entities (e.g., "Paris Agreement").Impact Articles: Feature more LOC (Geographical locations like "Arctic" or "Amazon") and DATE entities, focusing on when and where physical changes are occurring.Science Articles: Often contain more specific CARDINAL or QUANTITY entities related to data measurements ($CO_2$ levels, temperature degrees).3. Co-occurrence InsightsFrequent co-occurrences often link specific countries with major summits (e.g., "France" and "Paris Agreement" or "UAE" and "COP28"). This suggests that climate discourse is heavily anchored in specific events rather than abstract concepts. The relationship between "IPCC" and "Scientific Consensus" entities highlights how authority is cited within the text.4. Dashboard Recommendation: "Climate Actor Network"Feature: An interactive Entity-Relation Map.Function: This would allow researchers to click on a specific organization (e.g., "World Bank") and instantly see which countries and categories (Policy vs. Impact) are most frequently associated with it in the news.Utility: It would surface hidden biases in coverage—for instance, showing if certain NGOs are only mentioned in relation to "Impact" while government bodies dominate "Policy" discussions, helping researchers identify gaps in the discourse.