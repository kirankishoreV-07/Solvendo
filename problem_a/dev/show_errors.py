import csv, sys, collections
d = sys.argv[1]
A = {r['record_id']: r for r in csv.DictReader(open(d+'/register_a.csv', encoding='utf-8'))}
B = {r['record_id']: r for r in csv.DictReader(open(d+'/register_b.csv', encoding='utf-8'))}
rows = list(csv.DictReader(open('dev/out/errors.tsv'), delimiter='\t'))
print(collections.Counter(r['type'] for r in rows))
f = lambda r: ' | '.join(r[c] for c in ('name','jurisdiction','city','address_line','incorporated','registry_ref'))
for t in ('FP', 'FN'):
    sel = [r for r in rows if r['type'] == t]
    for r in sel[:int(sys.argv[2])]:
        print(t, r['score'], '\n   A:', f(A[r['a']]), '\n   B:', f(B[r['b']]))
