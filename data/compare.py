import json, sys
a = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[1], encoding='utf-8')}
b = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[2], encoding='utf-8')}
for i, r in a.items():
    if b.get(i) != r:
        print(i)
print("done")