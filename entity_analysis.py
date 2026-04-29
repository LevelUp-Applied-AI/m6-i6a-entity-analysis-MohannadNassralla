import unicodedata
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy
import seaborn as sns
from itertools import combinations

# --- Task 1: Load and Preprocess ---
def load_corpus(filepath="data/climate_articles.csv"):
    try:
        return pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        return None

def preprocess_corpus(df):
    df_processed = df.copy()
    
    def process_row(row):
        # Unicode NFC Normalization
        normalized = unicodedata.normalize('NFC', str(row['text']))
        
        # Language-aware logic
        if row['language'] == 'en':
            return normalized
        elif row['language'] == 'ar':
            return ""  # Avoid English NLP on Arabic text
        return normalized

    df_processed['processed_text'] = df_processed.apply(process_row, axis=1)
    return df_processed

# --- Task 2: Run NER Pipeline ---
def run_ner_pipeline(df, nlp):
    en_df = df[df['language'] == 'en']
    entities = []

    # Use raw 'text' column for NER signals (Capitalization/Punctuation)
    for doc, text_id in zip(nlp.pipe(en_df['text']), en_df['id']):
        for ent in doc.ents:
            entities.append({
                'text_id': text_id,
                'entity_text': ent.text,
                'entity_label': ent.label_,
                'start_char': ent.start_char,
                'end_char': ent.end_char
            })
            
    return pd.DataFrame(entities)

# --- Task 3: Aggregate Entity Statistics ---
def aggregate_entity_stats(entity_df, articles_df):
    # 1. Top 20 entities
    top_entities = entity_df.groupby(['entity_text', 'entity_label']).size()\
                            .reset_index(name='count')\
                            .sort_values(by='count', ascending=False).head(20)

    # 2. Label counts
    label_counts = entity_df['entity_label'].value_counts().to_dict()

    # 3. Co-occurrence (Pairs in same text)
    co_occur_list = []
    for _, group in entity_df.groupby('text_id'):
        unique_ents = sorted(list(set(group['entity_text'])))
        if len(unique_ents) > 1:
            co_occur_list.extend(list(combinations(unique_ents, 2)))
    
    co_df = pd.DataFrame(co_occur_list, columns=['entity_a', 'entity_b'])
    co_stats = co_df.value_counts().reset_index(name='co_count')
    # Filter to top 50 or co_count >= 2
    co_stats = co_stats[co_stats['co_count'] >= 2].head(50)

    # 4. Per-category analysis
    merged = entity_df.merge(articles_df[['id', 'category']], left_on='text_id', right_on='id')
    per_category = merged.groupby(['category', 'entity_label']).size().reset_index(name='count')

    return {
        'top_entities': top_entities,
        'label_counts': label_counts,
        'co_occurrence': co_stats,
        'per_category': per_category
    }

# --- Task 4: Visualize Entity Distribution ---
def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    top_df = stats['top_entities']
    
    plt.figure(figsize=(12, 8))
    sns.barplot(
        data=top_df, 
        x='count', 
        y='entity_text', 
        hue='entity_label', 
        dodge=False
    )
    
    plt.title('Top 20 Entities in Climate Corpus')
    plt.xlabel('Frequency')
    plt.ylabel('Entity Name')
    plt.legend(title='Entity Type', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show() # To display in notebook/IDE
    plt.close()

# --- Task 5: Generate Report ---
def generate_report(stats):
    top_5 = stats['top_entities'].head(5)
    top_3_co = stats['co_occurrence'].head(3)
    
    report = f"""
=== Climate Entity Analysis Report ===

[Entity Counts per Type]
{pd.Series(stats['label_counts']).to_string()}

[Top 5 Most Frequent Entities]
{top_5[['entity_text', 'count']].to_string(index=False)}

[Top 3 Co-occurring Pairs]
{top_3_co[['entity_a', 'entity_b', 'co_count']].to_string(index=False)}

[Summary Analysis]
The entity extraction reveals a strong focus on key global organizations and locations. 
The high frequency of {top_5.iloc[0]['entity_text']} indicates its central role in the discourse. 
Co-occurrence patterns suggest that these entities are frequently discussed in tandem, 
reflecting interconnected climate policy and impact narratives.
"""
    return report

# --- Main Driver Code ---
if __name__ == "__main__":
    # Load spaCy
    nlp = spacy.load("en_core_web_sm")
    
    # Run pipeline
    df = load_corpus()
    if df is not None:
        df_processed = preprocess_corpus(df)
        entity_results = run_ner_pipeline(df_processed, nlp)
        final_stats = aggregate_entity_stats(entity_results, df_processed)
        
        # Visualization
        visualize_entity_distribution(final_stats)
        
        # Print Report
        full_report = generate_report(final_stats)
        print(full_report)