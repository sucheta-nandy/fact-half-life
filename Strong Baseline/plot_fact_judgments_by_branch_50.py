from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

BASE = Path(__file__).resolve().parent

FILES = {
    'GPT': 'full_data/gpt50_judgments_t10_v3.xlsx',
    'Claude': 'full_data/claude50_judgments_t10_v1.xlsx',
    'Llama': 'full_data/llama50_judgments_t10_v1.xlsx'
}

STATUSES = ['present','absent','mutated']

def load(path):
    j = pd.read_excel(path, sheet_name='Fact Judgments')
    s = pd.read_excel(path, sheet_name='Summaries')
    if j.article_id.nunique() != 50:
        raise ValueError(f'{path}: expected 50 articles')
    j['claude_label'] = j['claude_label'].str.strip().str.lower()
    d = j.merge(s[['summary_key','word_limit']], on='summary_key', validate='many_to_one')
    if len(d) != len(j):
        raise ValueError(f'{path}: missing summary metadata')
    assert not d.duplicated(['summary_key','fact_id']).any()
    assert d.claude_label.isin(STATUSES).all()
    shared = d[d.branch.eq('shared')]
    d = pd.concat([d[d.branch.ne('shared')], shared.assign(branch='A'), shared.assign(branch='B')], ignore_index=True)
    expected = set(zip(j.article_id, j.fact_id))
    for branch in ('A', 'B'):
        for generation in range(1, 11):
            step = d[(d.branch == branch) & (d.generation == generation)]
            if len(step) != len(expected) or set(zip(step.article_id, step.fact_id)) != expected:
                raise ValueError(f'{path}: incomplete or duplicate facts at {branch} T{generation}')
    # Keep repeated summaries: each is an observation at its assigned iteration.
    keys = ['branch','generation','word_limit','type']
    for status in STATUSES:
        d[status] = d.claude_label.eq(status).astype(int)
    return d.groupby(keys)[STATUSES].mean().mul(100).reset_index()

def draw(d, model, status, x, branches, out):
    fig, ax = plt.subplots(figsize=(11,6))
    for i, typ in enumerate(sorted(d.type.unique())):
        for branch in branches:
            z = d[(d.type.eq(typ)) & (d.branch.eq(branch))].sort_values('generation')
            ax.plot(z[x], z[status], marker='o', markersize=4, linewidth=1.8, color=f'C{i}', linestyle='-', label=typ.replace('_',' ').title() if branch==branches[0] else '_nolegend_')
    if x=='word_limit':
        ax.invert_xaxis(); ax.set_xticks(sorted(d[d.branch.eq('A')].word_limit.unique())); ax.set_xlabel('Maximum summary word count')
        subtitle='Progressive compression (Branch A)'
    else:
        ax.set_xticks(range(1,11)); ax.set_xlabel('Summarization iteration')
        subtitle='Fixed 200-word limit (Branch B)'
    ax.set_title(f'{model}: {status.title()} facts by {"word limit" if x=="word_limit" else "iteration"}\n{subtitle}', fontsize=13)
    ax.set_ylabel(f'{status.title()} original facts (%)'); ax.set_ylim(0,100); ax.yaxis.set_major_locator(MultipleLocator(10)); ax.grid(alpha=.18); ax.axhline(50,color='gray',linestyle=':',linewidth=1)
    ax.legend(loc='center left',bbox_to_anchor=(1.01,.5),frameon=False); fig.tight_layout(); fig.savefig(out,dpi=220,bbox_inches='tight'); plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=BASE);p.add_argument('--output-dir',type=Path,default=BASE/'Figures'/'full50');a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    for model, name in FILES.items():
        d=load(a.data_dir/name); d.to_csv(a.output_dir/f'{model.lower()}_percentages.csv',index=False)
        for status in STATUSES:
            draw(d,model,status,'generation',['B'],a.output_dir/f'{model.lower()}_B_{status}_by_iteration.png')
            draw(d,model,status,'word_limit',['A'],a.output_dir/f'{model.lower()}_A_{status}_by_word_limit.png')
if __name__=='__main__': main()