"""What did the released S2C model already see?  (CPU, seconds)

Compares our pianomotion_8020 split with the official PianoMotion10M split that S2C was
pretrained on, by video and by uploader (pianist), and counts clips per split.  Also reports
the up_list each released stage was trained with (an empty list = all uploaders).

python audit_split.py --ours /scratch/leuven/395/vsc39592/pianomotion_8020 \
    --official /scratch/leuven/395/vsc39592/pianomotion \
    --pretrained $S2C/checkpoints/s2c --out audit_split.json
"""
import argparse
import json
import os
from collections import Counter


def read_list(path):
    out = []
    for line in open(path):
        if line.strip():
            up, vid = line.split()[:2]
            out.append((up, vid))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ours', required=True)
    p.add_argument('--official', required=True)
    p.add_argument('--pretrained', default=None, help='folder with piano2pose/ and piano2posi/ (args.txt)')
    p.add_argument('--out', default='audit_split.json')
    a = p.parse_args()
    ours = {s: read_list(os.path.join(a.ours, f'{s}.txt')) for s in ('train', 'valid', 'test')}
    off = {s: read_list(os.path.join(a.official, f'{s}.txt')) for s in ('train', 'valid', 'test')
           if os.path.exists(os.path.join(a.official, f'{s}.txt'))}
    ann = os.path.join(a.ours, 'annotation')
    res = {'videos': {}, 'uploaders': {}, 'clips': {}, 'overlap_videos': {}, 'overlap_uploaders': {}}
    for s, lst in list(ours.items()) + [('official_' + k, v) for k, v in off.items()]:
        res['videos'][s] = len(set(v for _, v in lst))
        res['uploaders'][s] = len(set(u for u, _ in lst))
        n = 0
        for up, vid in lst:
            d = os.path.join(ann, up, vid)
            if os.path.isdir(d):
                n += sum(f.endswith('.json') for f in os.listdir(d))
        res['clips'][s] = n
    for s, lst in ours.items():
        vids, ups = set(v for _, v in lst), set(u for u, _ in lst)
        for o, olst in off.items():
            ov, ou = set(v for _, v in olst), set(u for u, _ in olst)
            res['overlap_videos'][f'ours_{s} & official_{o}'] = len(vids & ov)
            res['overlap_uploaders'][f'ours_{s} & official_{o}'] = len(ups & ou)
        allv = set().union(*[set(v for _, v in olst) for olst in off.values()]) if off else set()
        res['overlap_videos'][f'ours_{s} not in any official list'] = len(vids - allv)
    for s1 in ours:
        for s2 in ours:
            if s1 < s2:
                res['overlap_uploaders'][f'ours_{s1} & ours_{s2}'] = len(set(u for u, _ in ours[s1]) & set(u for u, _ in ours[s2]))
                res['overlap_videos'][f'ours_{s1} & ours_{s2}'] = len(set(v for _, v in ours[s1]) & set(v for _, v in ours[s2]))
    if a.pretrained:
        res['released_up_list'] = {}
        for stage in ('piano2posi', 'piano2pose'):
            f = os.path.join(a.pretrained, stage, 'args.txt')
            if os.path.exists(f):
                ul = json.load(open(f)).get('up_list', [])
                res['released_up_list'][stage] = ul
                if ul:
                    for s, lst in ours.items():
                        c = Counter(u in ul for u, _ in lst)
                        res['released_up_list'][f'{stage}: ours_{s} videos from these uploaders'] = c[True]
    res['top_uploaders_ours_train'] = Counter(u for u, _ in ours['train']).most_common(10)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
