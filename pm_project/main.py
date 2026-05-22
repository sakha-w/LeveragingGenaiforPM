"""
main.py — Pipeline Orchestrator
================================
Process Mining Pipeline: As-Is vs Enriched

  Step 1: Ingest + Preprocess raw CSV
  Step 2: AI Annotation (OpenRouter — optional)
  Step 3: Inductive Miner IMf → Petri Net + Conformance Checking
  Step 4: DFG Analysis + Report Generation

Usage:
  python main.py                    # Full pipeline
  python main.py --skip-ai          # Skip step2 entirely (copy file)
  python main.py --skip-gen-ai      # Step2 with rule-based only (no API calls)
  python main.py --noise 0.15       # Custom noise threshold
  python main.py --step 3           # Start from step N
"""

import os, sys, argparse, time, shutil, yaml
from dotenv import load_dotenv

BASE = os.path.dirname(os.path.abspath(__file__))
SRC  = os.path.join(BASE, 'src')
sys.path.insert(0, SRC)

load_dotenv(os.path.join(BASE, '.env'))

# ── Config ───────────────────────────────────────────────────────────────────
with open(os.path.join(BASE, 'config.yaml'), encoding='utf-8') as f:
    CFG = yaml.safe_load(f)

# ── Paths ─────────────────────────────────────────────────────────────────────
P = {
    'raw_csv':      os.path.join(BASE, 'data/raw/event_log-time.csv'),
    'log_raw':      os.path.join(BASE, 'data/processed/log_raw.csv'),
    'log_enr':      os.path.join(BASE, 'data/processed/log_enriched.csv'),
    'log_ai':       os.path.join(BASE, 'data/processed/log_enriched_ai.csv'),
    'ann_log':      os.path.join(BASE, 'data/processed/annotation_log.json'),
    'conf_json':    os.path.join(BASE, 'data/output/conformance_results.json'),
    'out_dir':      os.path.join(BASE, 'data/output'),
    'fig_dir':      os.path.join(BASE, 'reports/figures'),
    'reports_dir':  os.path.join(BASE, 'reports'),
}

def ensure_dirs():
    for d in [P['out_dir'], P['fig_dir'], P['reports_dir'],
              os.path.join(BASE,'data/processed'), os.path.join(BASE,'data/raw')]:
        os.makedirs(d, exist_ok=True)

def banner(step, label):
    print(f"\n{'━'*60}")
    print(f"  STEP {step}: {label}")
    print(f"{'━'*60}")

def main():
    ap = argparse.ArgumentParser(description='Process Mining Pipeline')
    ap.add_argument('--skip-ai',      action='store_true', help='Skip step2 entirely (copy file)')
    ap.add_argument('--skip-gen-ai',  action='store_true', help='Step2 with rule-based only (no API calls)')
    ap.add_argument('--noise',        type=float, default=0.20, help='Noise threshold for Inductive Miner (default: 0.20)')
    ap.add_argument('--step',         type=int,   default=1, help='Start from step N (1-4)')
    args = ap.parse_args()
    ensure_dirs()

    model_name = CFG.get('ai', {}).get('model', 'unknown')
    print("\n╔" + "═"*58 + "╗")
    print("║  Process Mining Pipeline — Maintenance Event Log       ║")
    print("║  As-Is (Baseline)  ←→  Enriched (AI-Annotated)        ║")
    print("╚" + "═"*58 + "╝")
    print(f"  noise={args.noise} | model={model_name} | start=step{args.step}")

    t0 = time.time()

    if args.step <= 1:
        banner(1, "Data Ingestion & Preprocessing")
        import step1_ingest as s1
        s1.run(P['raw_csv'], P['log_raw'], P['log_enr'])

    if args.step <= 2:
        if args.skip_ai:
            print("\n  [SKIP] Step 2 — AI Annotation (copy file)")
            shutil.copy(P['log_enr'], P['log_ai'])
        else:
            banner(2, "AI Annotation Builder")
            import step2_annotate as s2
            s2.run(P['log_enr'], P['log_ai'], P['ann_log'], force_rule=args.skip_gen_ai)

    if args.step <= 3:
        banner(3, "Process Model Discovery (IMf + Conformance)")
        import step3_discover as s3
        s3.run(P['log_raw'], P['log_ai'], P['out_dir'], P['fig_dir'], args.noise)

    if args.step <= 4:
        banner(4, "Report Generation")
        import step4_report as s4
        s4.run(P['log_raw'], P['log_ai'], P['conf_json'],
               P['reports_dir'], P['out_dir'], P['fig_dir'])

    elapsed = time.time() - t0
    print(f"\n{'═'*60}")
    print(f"  ✅ Pipeline selesai dalam {elapsed:.1f}s")
    print(f"\n  📁 Output:")
    for key, path in [
        ('As-Is log',        P['log_raw']),
        ('Enriched log',     P['log_enr']),
        ('AI annotated log', P['log_ai']),
        ('Petri Net As-Is',  os.path.join(P['out_dir'],'model_asis.pnml')),
        ('Petri Net Enrich', os.path.join(P['out_dir'],'model_enriched.pnml')),
        ('Conformance JSON', P['conf_json']),
        ('Markdown Report',  os.path.join(P['reports_dir'],'pm_report.md')),
        ('Notebook',         os.path.join(BASE,'notebooks/pm_analysis.ipynb')),
    ]:
        exists = '✓' if os.path.exists(path) else '✗'
        print(f"    {exists} {key:<22} {os.path.relpath(path, BASE)}")
    print(f"{'═'*60}\n")

if __name__ == '__main__':
    main()
