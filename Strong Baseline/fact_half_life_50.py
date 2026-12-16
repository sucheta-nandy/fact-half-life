"""Pooled fact retention and empirical half-life for all 50 articles."""
import json
from collections import Counter
from pathlib import Path
import pandas as pd
from plot_fact_judgments_by_branch_50 import FILES, BASE

with (BASE.parent / 'data' / 'news_2019-07.json').open(encoding='utf-8') as f:
    source = json.load(f)
out = BASE / 'Results' / 'full50'
out.mkdir(parents=True, exist_ok=True)
reference_ids = None
for model, filename in FILES.items():
    model_name = model.lower()
    excel_path = BASE / filename
    judgments = pd.read_excel(excel_path, sheet_name='Fact Judgments')
    ids = set(judgments.article_id)
    if len(ids) != 50:
        raise ValueError(f'{model}: expected 50 articles, found {len(ids)}')
    if reference_ids is not None and ids != reference_ids:
        raise ValueError('Models use different article IDs')
    reference_ids = ids
    articles = [a for a in source if a['article_id'] in ids]
    if len(articles) != 50:
        raise ValueError('Missing source articles in JSON')
    # Original fact IDs and their types form the denominator for every iteration.
    fact_types = {
        (article['article_id'], fact['fact_id']): fact['type']
        for article in articles
        for fact in article['atomic_facts']
    }
    totals = Counter(fact_types.values())

    if set(zip(judgments.article_id, judgments.fact_id)) != set(fact_types):
        raise ValueError(f'{excel_path}: reference fact IDs differ from JSON')

    rows = []
    for branch in ('A', 'B'):
        for generation in range(1, 11):
            # Both branches use the same summary at T1.
            step = judgments[
                (judgments['generation'] == generation)
                & (judgments['branch'] == ('shared' if generation == 1 else branch))
            ]
            labels = {}
            for record in step.itertuples(index=False):
                key = (record.article_id, record.fact_id)
                if key in fact_types:
                    if key in labels:
                        raise ValueError(f'Duplicate judgment: {key}, {branch}, T{generation}')
                    labels[key] = str(record.claude_label).strip().lower()

            if not set(labels.values()) <= {'present', 'absent', 'mutated'}:
                raise ValueError('Unexpected judgment label')
            missing = set(fact_types) - set(labels)
            if missing:
                raise ValueError(
                    f'Missing {len(missing)} fact judgments for branch {branch}, T{generation}; '
                    f'example: {next(iter(missing))}'
                )

            present = Counter(fact_types[key] for key, label in labels.items() if label == 'present')
            for fact_type in sorted(totals):
                rows.append({
                    'branch': branch,
                    'generation': generation,
                    'fact_type': fact_type,
                    'original_facts': totals[fact_type],
                    'present_facts': present[fact_type],
                    'retention_pct': round(100 * present[fact_type] / totals[fact_type], 2),
                })

    retention = pd.DataFrame(rows)
    half_lives = []
    for (branch, fact_type), group in retention.groupby(['branch', 'fact_type'], sort=True):
        crossed = group.loc[group['retention_pct'] <= 50, 'generation']
        half_lives.append({
            'branch': branch,
            'fact_type': fact_type,
            'half_life': f'T{int(crossed.iloc[0])}' if not crossed.empty else '>T10',
        })

    half_lives = pd.DataFrame(half_lives)
    retention.to_csv(out / f'retention_by_iteration_{model_name}.csv', index=False)
    half_lives.to_csv(out / f'fact_half_lives_{model_name}.csv', index=False)

    print('\nPooled half-lives across the 50 articles:')
    print(half_lives.pivot(index='fact_type', columns='branch', values='half_life').to_string())
    print(f'Saved {model_name} results to {out}')