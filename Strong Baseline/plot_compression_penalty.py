from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt

FILES = {
    'Claude': 'pilot_judgments_t10_claude_v1.xlsx',
    'GPT': 'pilot_judgements_t10_chat_v1.xlsx',
    'Llama': 'pilot_judgements_t10_llama_v1.xlsx',
}

def calculate(path):
    d = pd.read_excel(path, sheet_name='Fact Judgments')
    if not d.claude_label.isin(['present', 'absent', 'mutated']).all():
        raise ValueError(f'Unexpected judgment labels in {path}')
    if d.duplicated(['summary_key', 'fact_id']).any():
        raise ValueError(f'Duplicate fact judgments in {path}')
    shared = d[d.branch.eq('shared')]
    d = pd.concat([d[d.branch.isin(['A', 'B'])],
                   shared.assign(branch='A'), shared.assign(branch='B')],
                  ignore_index=True)
    d['present'] = d.claude_label.eq('present')
    counts = d.groupby(['generation', 'branch']).present.agg(['sum', 'size'])
    rates = (100 * counts['sum'] / counts['size']).unstack('branch')
    if rates[['A','B']].isna().any().any():
        raise ValueError(f'Missing branch/iteration in {path}')
    rates = rates.rename(columns={'A':'retention_A', 'B':'retention_B'})
    rates['compression_penalty'] = rates.retention_B - rates.retention_A
    return rates.reset_index()

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('.'))
    p.add_argument('--output-dir', type=Path, default=Path('Figures'))
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    results = []
    for model, filename in FILES.items():
        r = calculate(a.data_dir / filename)
        r['model'] = model
        results.append(r)
        line, = ax.plot(r.generation, r.compression_penalty, marker='o', linewidth=2.4, label=model)
        last = r.iloc[-1]
        ax.annotate(f'{last.compression_penalty:.1f} pp', (last.generation, last.compression_penalty), xytext=(9,0), textcoords='offset points', va='center', color=line.get_color(), fontweight='bold')
    all_results = pd.concat(results, ignore_index=True)
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax.set_xticks(sorted(all_results.generation.unique()))
    ax.set_xlim(all_results.generation.min()-.2, all_results.generation.max()+1.1)
    ax.set_xlabel('Summarization iteration')
    ax.set_ylabel('Compression penalty (percentage points)')
    ax.set_title('Additional Fact Loss Under Progressive Compression', fontweight='bold', pad=12)
    ax.grid(axis='y', alpha=.22)
    ax.legend(frameon=False, loc='upper left')
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(a.output_dir / 'compression_penalty.png', dpi=300, bbox_inches='tight')
    fig.savefig(a.output_dir / 'compression_penalty.svg', bbox_inches='tight')
    plt.close(fig)
    all_results.to_csv(a.output_dir / 'compression_penalty.csv', index=False)
    print(all_results.round(2).to_string(index=False))

if __name__ == '__main__':
    main()