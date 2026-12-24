"""Choose the U-Net fine-tuning run/checkpoint on VALIDATION only, and summarise all runs.

python select_best.py $OUT/runs            -> markdown table (step 0 vs best fine-tuned step per run)
python select_best.py $OUT/runs --print_ckpt  -> path of best.pt with the lowest validation rotation error,
                                                 among FINISHED runs (DONE present) only;
  env S2C_SELECT_RUNS=C1_dec,C2_bs16 restricts the candidates to these run folders
"""
import argparse
import csv
import glob
import json
import os


def read(run):
    rows = list(csv.DictReader(open(os.path.join(run, 'val_log.csv'))))
    seen, out = set(), []
    for r in rows:                      # a resumed run may log a step twice; keep the last
        seen.add(r['step'])
    last = {r['step']: r for r in rows}
    for s in sorted(last, key=int):
        out.append({k: (float(v) if v not in ('', None) and k != 'saved_best' else v) for k, v in last[s].items()})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('runs')
    p.add_argument('--print_ckpt', action='store_true')
    p.add_argument('--metric', default='rot_r')
    a = p.parse_args()
    table = []
    for run in sorted(glob.glob(os.path.join(a.runs, '*', 'val_log.csv'))):
        run = os.path.dirname(run)
        only = [x for x in os.environ.get('S2C_SELECT_RUNS', '').split(',') if x]
        if only and os.path.basename(run) not in only:      # candidate set fixed before any test result
            continue
        if not os.path.exists(os.path.join(run, 'ft_args.json')):
            continue
        rows = [r for r in read(run) if r.get(a.metric) not in ('', None)]
        if not rows:
            continue
        s0 = next((r for r in rows if r['step'] == 0), None)
        ft = [r for r in rows if r['step'] > 0]
        if not ft:
            continue
        b = min(ft, key=lambda r: r[a.metric])
        table.append(dict(run=os.path.basename(run), path=run, step0=s0[a.metric] if s0 else None, best=b[a.metric],
                          best_step=int(b['step']), last=ft[-1][a.metric], last_step=int(ft[-1]['step']),
                          done=os.path.exists(os.path.join(run, 'DONE')),
                          has_ckpt=os.path.exists(os.path.join(run, 'best.pt'))))
    if a.print_ckpt:
        ok = [t for t in table if t['has_ckpt'] and t['done']]      # finished runs only
        if not ok:
            raise SystemExit('no finished fine-tuning run with best.pt (DONE missing)')
        print(os.path.join(min(ok, key=lambda t: t['best'])['path'], 'best.pt'))
        return
    print(f'Best fine-tuned checkpoint per run (step > 0; step 0 = released model, never saved as best.pt)\n')
    print(f'| Run | step 0 (released) | best fine-tuned | at step | last | at step | finished |')
    print('|---|---:|---:|---:|---:|---:|---|')
    for t in table:
        print(f"| {t['run']} | {t['step0']:.3f} | {t['best']:.3f} | {t['best_step']} | {t['last']:.3f} | {t['last_step']} | {t['done']} |")
    done = [t for t in table if t['done'] and t['has_ckpt'] and t['step0'] is not None]
    if done:
        b = min(done, key=lambda t: t['best'])
        verdict = 'fine-tuned' if b['best'] < b['step0'] else 'released'
        print(f"\nValidation verdict ({a.metric}): best fine-tuned checkpoint = {b['run']} step {b['best_step']} "
              f"({b['best']:.3f}) vs released model at step 0 ({b['step0']:.3f}) -> validation selects the {verdict.upper()} model. "
              + ('' if verdict == 'fine-tuned' else 'TEST still predicts this best fine-tuned checkpoint, as a confirmatory test of the strongest fine-tuned candidate.'))
        for t in done:
            t['beats_step0'] = t['best'] < t['step0']
        json.dump({'runs': table, 'selected_run': b['run'], 'selected_step': b['best_step'], 'validation_selects': verdict},
                  open(os.path.join(a.runs, 'selection.json'), 'w'), indent=1)
        return
    json.dump({'runs': table}, open(os.path.join(a.runs, 'selection.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
