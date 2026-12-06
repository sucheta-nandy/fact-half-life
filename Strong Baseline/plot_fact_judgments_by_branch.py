from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

FILES = {'GPT':'pilot_judgements_t10_chat_v1.xlsx', 'Claude':'pilot_judgments_t10_claude_v1.xlsx', 'Llama':'pilot_judgements_t10_llama_v1.xlsx'}
STATUSES = ['present','absent','mutated']

def load(path):
    j = pd.read_excel(path, sheet_name='Fact Judgments')
    s = pd.read_excel(path, sheet_name='Summaries')
    d = j.merge(s[['summary_key','word_limit']], on='summary_key', validate='many_to_one')
    assert not d.duplicated(['summary_key','fact_id']).any()
    assert d.claude_label.isin(STATUSES).all()
    shared = d[d.branch.eq('shared')]
    d = pd.concat([d[d.branch.ne('shared')], shared.assign(branch='A'), shared.assign(branch='B')], ignore_index=True)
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
    p=argparse.ArgumentParser();p.add_argument('--data-dir',type=Path,default=Path('.'));p.add_argument('--output-dir',type=Path,default=Path('figures/fact_judgments'));a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    for model, name in FILES.items():
        d=load(a.data_dir/name); d.to_csv(a.output_dir/f'{model.lower()}_percentages.csv',index=False)
        for status in STATUSES:
            draw(d,model,status,'generation',['B'],a.output_dir/f'{model.lower()}_B_{status}_by_iteration.png')
            draw(d,model,status,'word_limit',['A'],a.output_dir/f'{model.lower()}_A_{status}_by_word_limit.png')
if __name__=='__main__': main()
