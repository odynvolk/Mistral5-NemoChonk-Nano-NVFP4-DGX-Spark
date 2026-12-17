import json,sys
for l in open(sys.argv[1]):
    try: d=json.loads(l)
    except Exception: print(l.strip()[:200]); continue
    if d["concurrency"]==1: print(f'{d["case"]:6s} c1: {d["decode_tok_s"]:.1f} tok/s  ttft {d["ttft_s"]:.2f}s  tokens {d["tokens"]}')
    else: print(f'{d["case"]:6s} c4: {d["aggregate_tok_s"]:.1f} tok/s aggregate  per-req {[round(r["decode_tok_s"],1) for r in d["requests"]]}')
