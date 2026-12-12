"""Аналіз прогнозів за записами (T-006, T-007, T-010, T-011, T-029, T-044, T-054).
python3 seeds_analysis.py <корінь allergens-ner-scripts> <тека з розпакованим архівом> <вихідний json> [--manual tsv] [--partial]
Чекає файли seed<N>/pred/<варіант>_{dev,test}.jsonl і seed<N>/eval/*_annex2.json.
Рядок варіанта lookup (газетир без навчання) рахується тут же, без моделі.
"""
import sys, json, glob, os, re, csv, argparse, collections
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('root'); ap.add_argument('res'); ap.add_argument('out')
ap.add_argument('--manual'); ap.add_argument('--partial', action='store_true'); ap.add_argument('--B', type=int, default=10000)
a = ap.parse_args()
sys.path.insert(0, a.root)
from normalization import normalize_allergen
from annotate_openfoodfacts import annotate

FN = {'ALLERGEN': 10., 'DISCLAIMER': 6., 'ADDITIVE': 3., 'NEGATION': 1.5}
NEAR_DUP = {'dev': {286, 155, 344}, 'test': {376}}
# категорії нормалізатора, виправлені вручну (T-011); None = не алерген
FIX = {'almond butter': 'nuts', 'soy yogurt': 'soybeans', 'brine': None}
MAIN = ['cnn_baseline', 'b2_frozen_noaug', 'b2_unfrozen_noaug', 'b2_frozen_aug_unweighted',
        'b2_unfrozen_aug_unweighted', 'b2_frozen_aug_weighted', 'b2_unfrozen_aug_weighted']
PAIRS = [('b2_unfrozen_aug_weighted', x) for x in MAIN[:-1] + ['lookup', 'b2_unfrozen_noaug_weighted', 'b2_unfrozen_aug_tagger_w1']] + [
    ('b2_unfrozen_noaug', 'b2_frozen_noaug'), ('b2_unfrozen_aug_unweighted', 'b2_frozen_aug_unweighted'),
    ('b2_unfrozen_aug_weighted', 'b2_frozen_aug_weighted'),
    ('b2_frozen_aug_unweighted', 'b2_frozen_noaug'), ('b2_unfrozen_aug_unweighted', 'b2_unfrozen_noaug'),
    ('b2_frozen_aug_weighted', 'b1_weighted'),
    ('b1_weighted', 'b1_tagger_w1'), ('b2_frozen_aug_weighted', 'b2_frozen_aug_tagger_w1'),
    ('b2_frozen_aug_tagger_w1', 'b2_frozen_aug_unweighted'), ('b2_unfrozen_aug_tagger_w1', 'b2_unfrozen_aug_unweighted'),
    ('b2_frozen_aug_weighted_inherit', 'b2_frozen_aug_weighted'),
    ('cnn_baseline', 'b2_unfrozen_noaug'), ('cnn_baseline', 'b2_frozen_aug_weighted'), ('lookup', 'cnn_baseline')]
PAIRS = list(dict.fromkeys(PAIRS))
cache = {}
def cat(t):
    if t not in cache: cache[t] = normalize_allergen(t)[0]
    return cache[t]
def ncat(t): return FIX[t.lower()] if t.lower() in FIX else cat(t)
def ov(x, y): return x[0] < y[1] and x[1] > y[0]
def match(gold, pred, mode='overlap'):
    mg, mp = set(), set()
    for i, g in enumerate(gold):
        for j, p in enumerate(pred):
            if j in mp: continue
            if (ov(p, g) if mode == 'overlap' else p[:2] == g[:2]):
                mg.add(i); mp.add(j); break
    return len(mg), len(pred) - len(mp), len(gold) - len(mg)
def scoped(es): return [e for e in es if e[2] != 'ALLERGEN' or cat(e[3]) is not None]
def counts(gold, pred, mode):
    return {l: match([e for e in gold if e[2] == l], [e for e in pred if e[2] == l], mode) for l in FN}
def cp(c): # вартість, найгірша вартість
    return sum(FN[l]*c[l][2] + c[l][1] for l in FN), sum(FN[l]*(c[l][0] + c[l][2]) for l in FN)

recs = {}
for l in open(a.root + '/data/TASTEset/TASTEset.golden.jsonl', encoding='utf-8'):
    r = json.loads(l); recs[r['idx']] = r
splits = json.load(open(a.root + '/data/TASTEset/splits.json'))

# runs[(variant, seed)][split] = [pred…] у порядку splits; gold спільний
runs, gold = collections.defaultdict(dict), {}
for sp in ('dev', 'test'):
    gold[sp] = [sorted([s, e, l, recs[i]['text'][s:e]] for s, e, l in recs[i]['label'] if l != 'ADDITIVE') for i in splits[sp]]
    runs['lookup', 0][sp] = [sorted([s, e, l, recs[i]['text'][s:e]] for s, e, l in annotate(recs[i]['text'])) for i in splits[sp]]
first = {}
for f in sorted(glob.glob(a.res + '/**/pred/*.jsonl', recursive=True)):
    m = re.search(r'seed(\d+)/pred/(\w+)_(dev|test)\.jsonl$', f)
    if not m: sys.exit('незрозумілий шлях ' + f)
    seed, var, sp = int(m[1]), m[2], m[3]
    L = [json.loads(x) for x in open(f, encoding='utf-8')]
    assert len(L) == len(splits[sp]), f
    for k, (x, i) in enumerate(zip(L, splits[sp])):
        assert x['i'] == k and x['text'] == recs[i]['text'], (f, k)
        # spaCy вирівнює межі за токенами (зайвий пробіл у розмітці обрізано): беремо еталон із файла
        G = sorted(x['gold'])
        if (f, sp) == first.setdefault(sp, (f, sp)):
            assert len(G) == len(gold[sp][k]) and all(p[2] == q[2] and ov(p, q) for p, q in zip(G, gold[sp][k])), (f, k, G, gold[sp][k])
            gold[sp][k] = G
        assert G == gold[sp][k], (f, k)
    runs[var, seed][sp] = [sorted(x['pred']) for x in L]

out = {'runs': {}, 'agg': {}, 'diff': {}, 'eval_check': [], 'n_runs': len(runs)}
C = {}   # (var, seed, split, mode) -> масиви (вартість, найгірша)
for (v, s), d in runs.items():
    for sp, preds in d.items():
        for mode in ('overlap', 'exact'):
            rows = [counts(scoped(g), scoped(p), mode) for g, p in zip(gold[sp], preds)]
            arr = np.array([cp(c) for c in rows]); C[v, s, sp, mode] = arr
            al = np.array([c['ALLERGEN'] for c in rows]).sum(0); ng = np.array([c['NEGATION'] for c in rows]).sum(0)
            P, R = al[0]/max(1, al[0]+al[1]), al[0]/max(1, al[0]+al[2])
            r = {'score': 1 - arr[:, 0].sum()/arr[:, 1].sum(), 'tp': int(al[0]), 'fp': int(al[1]), 'fn': int(al[2]),
                 'P': P, 'R': R, 'F1': 2*P*R/max(1e-9, P+R), 'neg_tp': int(ng[0]), 'neg_fp': int(ng[1])}
            keep = np.array([i not in NEAR_DUP[sp] for i in splits[sp]])
            r['score_nodup'] = 1 - arr[keep, 0].sum()/arr[keep, 1].sum()
            if mode == 'overlap':
                # T-010: пари «запис, категорія»
                tp = fp = fn = bad = 0
                for g, p in zip(gold[sp], preds):
                    G = {ncat(e[3]) for e in g if e[2] == 'ALLERGEN'} - {None}
                    Q = {ncat(e[3]) for e in p if e[2] == 'ALLERGEN'} - {None}
                    tp += len(G & Q); fp += len(Q - G); fn += len(G - Q); bad += bool(G - Q)
                r.update(pair_tp=tp, pair_fp=fp, pair_fn=fn, pair_R=tp/(tp+fn), pair_P=tp/max(1, tp+fp), rec_missed=bad)
                cr = collections.Counter(); cg = collections.Counter()
                for g, p in zip(gold[sp], preds):
                    ga = [e for e in scoped(g) if e[2] == 'ALLERGEN']; used = set()
                    pa = [e for e in scoped(p) if e[2] == 'ALLERGEN']
                    for e in ga:
                        cg[cat(e[3])] += 1
                        for j, q in enumerate(pa):
                            if j not in used and ov(q, e): used.add(j); cr[cat(e[3])] += 1; break
                r['by_cat'] = {c: [cr[c], n] for c, n in sorted(cg.items())}
            out['runs'][f'{v}|{s}|{sp}|{mode}'] = r
    # звірка з safety_eval
    for sp in d:
        for f in glob.glob(f'{a.res}/**/seed{s}/eval/{v}_{sp}_annex2.json', recursive=True):
            e = json.load(open(f)); ok = abs(e['safety_score'] - out['runs'][f'{v}|{s}|{sp}|overlap']['score']) < 1e-9
            for m in ('overlap', 'exact'):
                r = out['runs'][f'{v}|{s}|{sp}|{m}']; w = e['labels']['ALLERGEN'][m]
                ok &= all(w.get(k, 0) == r[k] for k in ('tp', 'fp', 'fn'))
            out['eval_check'].append([v, s, sp, bool(ok)])

seeds = collections.defaultdict(list)
for v, s in runs: seeds[v].append(s)
for v, ss in seeds.items():
    for sp in ('dev', 'test'):
        for m in ('overlap', 'exact'):
            R = [out['runs'][k] for s in sorted(ss) if (k := f'{v}|{s}|{sp}|{m}') in out['runs']]
            if not R: continue
            res = {'n': len(R)}
            for k in [x for x, y in R[0].items() if not isinstance(y, dict)]:
                x = np.array([r[k] for r in R], float)
                res[k] = {'mean': x.mean(), 'sd': x.std(ddof=1) if len(x) > 1 else None, 'min': x.min(), 'max': x.max(), 'all': x.tolist()}
            out['agg'][f'{v}|{sp}|{m}'] = res

# T-007: різниця середніх за сідами; ресемплінг записів (rec) і записів разом із сідами (rec+seed)
rng = np.random.default_rng(0)
W = {sp: rng.multinomial(len(splits[sp]), np.ones(len(splits[sp]))/len(splits[sp]), size=a.B).astype(float) for sp in gold}
for x, y in PAIRS:
    for sp in ('dev', 'test'):
        for m in ('overlap', 'exact'):
            S = {v: [s for s in sorted(seeds.get(v, [])) if (v, s, sp, m) in C] for v in (x, y)}
            if not S[x] or not S[y]: continue
            pt, boot = {}, {}
            for v in (x, y):
                cc = np.array([C[v, s, sp, m][:, 0] for s in S[v]])   # сіди × записи
                w = C[v, S[v][0], sp, m][:, 1]
                pt[v] = 1 - cc.sum(1)/w.sum()
                boot[v] = 1 - (W[sp] @ cc.T)/(W[sp] @ w)[:, None]     # B × сіди
            def ci(d): return [float(q) for q in np.percentile(d, [2.5, 97.5])]
            rec = boot[x].mean(1) - boot[y].mean(1)
            rs = {v: np.take_along_axis(boot[v], rng.integers(0, len(S[v]), (a.B, len(S[v]))), 1).mean(1) for v in (x, y)}
            both = rs[x] - rs[y]
            paired = [float(pt[x][S[x].index(s)] - pt[y][S[y].index(s)]) for s in S[x] if s in S[y]]
            out['diff'][f'{x} - {y}|{sp}|{m}'] = {'diff': float(pt[x].mean() - pt[y].mean()), 'ci_rec': ci(rec), 'ci_rec_seed': ci(both),
                                                 'n': [len(S[x]), len(S[y])], 'per_seed': paired}

# T-011: 48 вилучених тестових фрагментів класу A і 33 класу B
if a.manual:
    T = list(csv.DictReader(open(a.manual, encoding='utf-8'), delimiter='\t'))
    pos = {i: k for k, i in enumerate(splits['test'])}
    X = {c: [[pos[int(t['idx'])], int(t['start']), int(t['end']), t['fragment'], t['manual_category']] for t in T
             if t['gold_20_10'] == 'removed' and t['manual_class'] == c] for c in 'AB'}
    out['t011'] = {'n': {c: len(x) for c, x in X.items()}}
    for (v, s), d in runs.items():
        if 'test' not in d: continue
        r = {}
        for c in 'AB':
            hit = [x for x in X[c] if any(p[2] == 'ALLERGEN' and ov(p, (x[1], x[2])) for p in d['test'][x[0]])]
            r['found_' + c] = len(hit); r['list_' + c] = [x[3] for x in hit]
        cost = pos_ = 0
        for k, (g, p) in enumerate(zip(gold['test'], d['test'])):
            extra = [[x[1], x[2], 'ALLERGEN', x[3]] for x in X['A'] if x[0] == k]
            G = sorted([e for e in g if not (e[2] == 'ALLERGEN' and e[3].lower() == 'brine')] + extra)
            Q = [e for e in p if e[2] != 'ALLERGEN' or cat(e[3]) is not None or any(ov(e, x) for x in extra)]
            c, w = cp(counts(G, Q, 'overlap')); cost += c; pos_ += w
        r['score_wide'] = 1 - cost/pos_
        out['t011'][f'{v}|{s}'] = r
# наскрізний приклад: усі записи з «parmesan cheese»
out['parmesan'] = {f'{v}|{s}': [[splits['test'][k], [e[3] for e in p if e[2] == 'ALLERGEN' and ('parm' in e[3].lower() or 'chees' in e[3].lower())]]
                   for k, p in enumerate(d['test']) if 'low-fat parmesan' in recs[splits['test'][k]]['text'].lower()]
                   for (v, s), d in runs.items() if 'test' in d}
json.dump(out, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)

bad = [c for c in out['eval_check'] if not c[3]]
print('прогонів:', len(runs), '| звірок із eval:', len(out['eval_check']), '| розбіжностей:', bad)
n5 = {v: sorted(s) for v, s in seeds.items() if v != 'lookup' and len(s) != 5}
if n5: print('НЕПОВНІ:', n5)
if len(runs) != 71 and not a.partial: sys.exit('чекалося 70 прогонів і lookup')
for k, r in out['agg'].items():
    if k.endswith('overlap'):
        f = lambda q, d=4: f"{r[q]['mean']:.{d}f}±{(r[q]['sd'] or 0):.{d}f} [{r[q]['min']:.{d}f}; {r[q]['max']:.{d}f}]"
        e = out['agg'][k.replace('overlap', 'exact')]['score']
        print(f"{k:45} n={r['n']} score {f('score')} exact {e['mean']:.4f} fn {r['fn']['mean']:.1f} fp {r['fp']['mean']:.1f} пари FN {r['pair_fn']['mean']:.1f} FP {r['pair_fp']['mean']:.1f} без дублів {r['score_nodup']['mean']:.4f}")
for k, r in out['diff'].items():
    if k.endswith('overlap'): print(f"{k:75} {r['diff']:+.4f} записи [{r['ci_rec'][0]:+.4f}; {r['ci_rec'][1]:+.4f}] записи+сіди [{r['ci_rec_seed'][0]:+.4f}; {r['ci_rec_seed'][1]:+.4f}]")
if a.manual:
    for k, r in out['t011'].items():
        if k != 'n': print('T-011', k, r['found_A'], 'із', out['t011']['n']['A'], '; B', r['found_B'], '; широка оцінка', round(r['score_wide'], 4))
