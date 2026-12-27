"""Compare identical greedy workloads, excluding the already available prefill token."""
import argparse
import json
import struct
import math
from pathlib import Path

def read(path):
    data = path.read_bytes()
    return data.decode('utf-16') if data.startswith(b'\xff\xfe') else data.decode('utf-8-sig')

def logits(root, turn, step):
    data = (root / f'logits-{turn}-{step}.f32').read_bytes()
    return memoryview(data).cast('f')

def cosine(x,y):
    if len(x)!=len(y) or len(x)!=248320:
        raise ValueError("Invalid logits")
    return sum(a*b for a,b in zip(x,y))/math.sqrt(sum(a*a for a in x)*sum(b*b for b in y))

parser=argparse.ArgumentParser()
parser.add_argument('portable',type=Path)
parser.add_argument('optimized',type=Path)
parser.add_argument('pocket',type=Path)
args=parser.parse_args()
for row in map(json.loads,read(args.pocket).splitlines()):
    name,turn=row['case'],row['turn']-1
    p,a=[root/f'validation-{name}' for root in [args.portable,args.optimized]]
    pt,at=[read(root/'tokens.txt').splitlines() for root in [p,a]]
    steps=row['steps']
    if not row['validation_pass'] or row['expected']!=[int(i) for i in pt[2*turn+1].split()]:
        raise ValueError('Standalone parity check must pass against the specified portable run')
    matched=pt[:2*turn+1]==at[:2*turn+1]
    ids=list(map(int,at[2*turn+1].split()))
    sims=[]
    for i in range(steps):
        if not matched:
            break
        sims.append(cosine(logits(p,turn,i),logits(a,turn,i)))
        matched=ids[i]==row['greedy'][i]
    def tps(root):
        r=json.loads(read(root/'timing.jsonl').splitlines()[turn])
        if (r['capacity'],r['prefix'],r['prompt_tokens'],r['timed_decode_tokens'])!=tuple(row[k] for k in ['capacity','prefix','prompt_tokens','timed_decode_tokens']):
            raise ValueError("Workload mismatch")
        return r['timed_decode_tokens']/r['decode_s']
    print(json.dumps(dict(case=name,turn=turn+1,capacity=row['capacity'],depth=row['actual_depth'],
        generated=steps,timed=steps-1,standalone=row['decode_tps'],portable=tps(p),optimized=tps(a),
        standalone_portable_min_cosine=min(row['cosines']),optimized_same_greedy=matched,
        portable_optimized_min_cosine=min(sims,default=None),comparable_logits=len(sims))))
