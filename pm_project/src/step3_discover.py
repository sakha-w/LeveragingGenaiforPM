"""
STEP 3 — Process Model Discovery (PM4Py Inductive Miner)
Conformance Checking: As-Is vs Enriched
"""
import os, json, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import pm4py
from pm4py.objects.conversion.log import converter as log_converter
from pm4py.algo.discovery.inductive import algorithm as inductive_miner
from pm4py.objects.conversion.process_tree import converter as pt_converter
from pm4py.objects.petri_net.exporter import exporter as pnml_exporter
from pm4py.visualization.petri_net import visualizer as pn_visualizer
from pm4py.statistics.variants.log import get as variants_get

def csv_to_log(csv_path, activity_col, ts_col='timestamp'):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    df = df.rename(columns={'case_id':'case:concept:name',
                             activity_col:'concept:name', ts_col:'time:timestamp'})
    df = df[df['time:timestamp'].notna() & (df['time:timestamp'] != '')]
    df['time:timestamp'] = pd.to_datetime(df['time:timestamp'], utc=False)
    df = df.sort_values(['case:concept:name','time:timestamp'])
    dropped = len(pd.read_csv(csv_path, encoding='utf-8-sig')) - len(df)
    if dropped: print(f"    [Filter] {dropped} rows without timestamp dropped")
    return log_converter.apply(df, variant=log_converter.Variants.TO_EVENT_LOG)

# PERBAIKAN: Fungsi discover sekarang mendeteksi jenis algoritma
def discover(log, variant_type="IMf", noise=0.20):
    if variant_type == "IMf":
        tree = inductive_miner.apply(log, variant=inductive_miner.Variants.IMf,
                                     parameters={'noiseThreshold': noise})
    elif variant_type == "IMd":
        tree = inductive_miner.apply(log, variant=inductive_miner.Variants.IMd)
    return pt_converter.apply(tree)

def conformance(log, net, im, fm):
    fit = pm4py.fitness_token_based_replay(log, net, im, fm)
    fitness = fit.get('average_trace_fitness', fit.get('perc_fit_traces', 0))
    try:    prec = pm4py.precision_token_based_replay(log, net, im, fm)
    except: prec = 0.0
    try:    gen  = pm4py.generalization_tbr(log, net, im, fm)
    except: gen  = 0.0
    try:    sim  = pm4py.simplicity_petri_net(net, im, fm)
    except: sim  = 0.0
    f1 = 2*fitness*prec/(fitness+prec) if (fitness+prec) > 0 else 0
    return {k: round(float(v), 4) for k, v in {
        'fitness': fitness, 'precision': prec,
        'generalization': gen, 'simplicity': sim, 'f1_fit_prec': f1}.items()}

def save_image(net, im, fm, path):
    try:
        gviz = pn_visualizer.apply(net, im, fm,
            parameters={pn_visualizer.Variants.WO_DECORATION.value.Parameters.FORMAT:'png'})
        pn_visualizer.save(gviz, path)
        print(f"    Figure → {path}")
    except Exception as e:
        print(f"    [WARN figure] {e}")

def save_pnml(net, im, fm, path):
    try:
        pnml_exporter.apply(net, im, path, final_marking=fm)
        print(f"    PNML   → {path}")
    except Exception as e:
        print(f"    [WARN pnml] {e}")

def run(log_raw_csv, log_enriched_csv, out_dir, fig_dir, noise=0.20):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    results = {}
    models  = {}

    for label, csv_path, act_col in [
        ('asis',     log_raw_csv,      'activity'),
        ('enriched', log_enriched_csv, 'action_type'), # Menggunakan hasil koreksi dari GenAI
    ]:
        tag = "As-Is" if label=='asis' else "Enriched"

        # PERBAIKAN: Tentukan Algoritma Sesuai Skenario
        algo_variant = "IMf" if label == 'asis' else "IMd"
        print(f"\n[{'A' if label=='asis' else 'B'}] {tag} Model (menggunakan {algo_variant})")

        log    = csv_to_log(csv_path, act_col)
        n_acts = len(pm4py.get_event_attribute_values(log, 'concept:name'))
        n_var  = len(variants_get.get_variants(log))
        print(f"    Cases={len(log)}  UniqueActs={n_acts}  Variants={n_var}")

        # Terapkan algoritma
        net, im, fm = discover(log, variant_type=algo_variant, noise=noise)
        print(f"    Places={len(net.places)}  Transitions={len(net.transitions)}")

        conf = conformance(log, net, im, fm)
        print(f"    Fitness={conf['fitness']}  Precision={conf['precision']}  F1={conf['f1_fit_prec']}")

        save_image(net, im, fm, os.path.join(fig_dir, f'petri_net_{label}.png'))
        save_pnml(net, im, fm, os.path.join(out_dir, f'model_{label}.pnml'))

        results[label]          = conf
        results[f'{label}_stats'] = {'unique_activities': n_acts, 'trace_variants': n_var,
                                     'places': len(net.places), 'transitions': len(net.transitions)}
        models[label] = (log, net, im, fm)

    # Comparison table
    print("\n[C] COMPARISON (As-Is vs Enriched AI)")
    print(f"  {'Metric':<18} {'As-Is':>10} {'Enriched':>10} {'Δ':>10}")
    print("  " + "─"*52)
    for m, l in [('fitness','Fitness'),('precision','Precision'),
                 ('generalization','Generalization'),('simplicity','Simplicity'),
                 ('f1_fit_prec','F1(fit×prec)')]:
        a, e = results['asis'][m], results['enriched'][m]
        d = e - a
        arrow = '↑' if d > 0.005 else ('↓' if d < -0.005 else '→')
        print(f"  {l:<18} {a:>10.4f} {e:>10.4f}   {arrow} {abs(d):.4f}")

    out_json = os.path.join(out_dir, 'conformance_results.json')
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results → {os.path.basename(out_json)}")
    return results, models

if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run(
        log_raw_csv      = os.path.join(BASE, 'data/processed/log_raw.csv'),
        log_enriched_csv = os.path.join(BASE, 'data/processed/log_enriched_ai.csv'),
        out_dir          = os.path.join(BASE, 'data/output'),
        fig_dir          = os.path.join(BASE, 'reports/figures'),
    )