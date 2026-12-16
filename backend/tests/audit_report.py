"""Summarize retrieval results, keeping tool-oracle recall distinct from ranked recall."""
import json
from pathlib import Path
import statistics
import sys

def summarize(path):
    report = json.loads(path.read_text(encoding='utf8'))
    lines = ['# Retrieval audit', '', 'Path B uses expected names and files as inputs. Its recall is unranked.', '',
             '|Group|n|A@5|A@10|All@10|File@10|A median/p90/max|B recall|B median/p90/max|',
             '|---|---|---|---|---|---|---|---|---|']
    for name, row in {**report['by_split'], **report['by_repo'], 'boundary':report['boundary']}.items():
        def lengths(k):
            return '/'.join(str(row[k][n]) for n in ('median','p90','max'))
        vals = [name,row['cases'],*(row['path_a_'+k] for k in ('recall@5','recall@10','all_covered@10','file_recall@10')),
                lengths('path_a_range_len@10'),row['path_b_recall'],lengths('path_b_range_len@10')]
        lines.append('|'+'|'.join(map(str, vals))+'|')
    for split in report['by_split']:
        spans = [x for r in report['rows'] if not r['boundary'] and r['split']==split for x in r['path_a']['range_len@10']]
        lines.append(f'\n{split} mean shortest overlapping span {statistics.mean(spans):.2f}')
    path.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(*lines[5:7], *lines[-2:],sep='\n')

if __name__ == '__main__':
    summarize(Path(sys.argv[1]))

