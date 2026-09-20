import os, json, pandas as pd
base = r"D:\promptMOOC\tests\e2e_outputs\unified\EmoPrompt-BRIGHTER-14Sep2026-pop5-cand3-run_1\run"
def show_pf(s):
    p = os.path.join(base, "pareto_fronts", f"pareto_front_{s}.parquet")
    df = pd.read_parquet(p)
    print(f"=== pareto_front_{s} rows={len(df)} cols={list(df.columns)}")
    for i, r in df.iterrows():
        md = r["metadata"]
        if not isinstance(md, dict):
            try:
                md = json.loads(md)
            except Exception:
                pass
        print(f" row{i} member_id={r['member_id']} src_col={r.get('source')} survived={r.get('survived')} rank={r.get('rank')} meta={md}")
    print()
def show_log(s):
    p = os.path.join(base, "run_logs", f"step_{s:04d}.parquet")
    df = pd.read_parquet(p)
    print(f"=== run_logs step_{s:04d} rows={len(df)} cols={list(df.columns)}")
    keep = [c for c in ["child_index","decision","member_id","evaluated","fitness_score","survived"] if c in df.columns]
    print(df[keep].to_string(index=False))
    print()
for s in [0,1,2,3,4]:
    show_pf(s)
for s in [1,2,3,4]:
    show_log(s)
