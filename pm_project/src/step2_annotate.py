"""
STEP 2 — LLM Annotation Builder (Celonis-inspired)
====================================================
Menggunakan GenAI (OpenRouter) untuk:
  1. Validasi & koreksi abstraksi kategori yang ambigu
  2. Pengayaan metadata: component_name, sub_system, action_type
  3. Imputation quality scoring (seberapa confident imputasi timestamp)
  4. Anomaly flagging: sequence yang tidak lazim dalam maintenance

Celonis OCPM inspiration:
  - Setiap event diberi 'object_type' (komponen mesin yang dikerjakan)
  - Enables object-centric process mining di masa depan

Output:
  - data/processed/log_enriched_ai.csv  (dengan kolom tambahan dari AI)
  - data/processed/annotation_log.json  (raw AI responses untuk audit)

Catatan: Jika API key tidak ada atau --skip-gen-ai, fallback ke rule-based.
"""

import os
import re
import csv
import json
from openrouter import OpenRouter
import google.generativeai as genai

import yaml
from dotenv import load_dotenv

# ── CONFIG ────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

load_dotenv(os.path.join(BASE_DIR, '.env'))

with open(os.path.join(BASE_DIR, 'config.yaml'), encoding='utf-8') as f:
    _CFG = yaml.safe_load(f)

AI_CFG = _CFG.get('ai', {})
OPENROUTER_MODEL = AI_CFG.get('model', 'anthropic/claude-sonnet-4.6')
TEMPERATURE      = AI_CFG.get('temperature', 0.0)
MAX_TOKENS       = AI_CFG.get('max_tokens', 4000)

OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")

# Sub-system taxonomy (domain maintenance knowledge)
SUBSYSTEM_MAP = {
    "CYLINDER HEAD": "ENGINE_TOP_END",
    "VALVE":         "ENGINE_TOP_END",
    "ROCKER ARM":    "ENGINE_TOP_END",
    "PUSHROD":       "ENGINE_TOP_END",
    "PISTON":        "ENGINE_BOTTOM_END",
    "CON ROD":       "ENGINE_BOTTOM_END",
    "CRANKSHAFT":    "ENGINE_BOTTOM_END",
    "LINER":         "ENGINE_BOTTOM_END",
    "GENERATOR":     "ELECTRICAL",
    "STATOR":        "ELECTRICAL",
    "ROTOR":         "ELECTRICAL",
    "WINDING":       "ELECTRICAL",
    "TRAFO":         "ELECTRICAL",
    "KUMPARAN":      "ELECTRICAL",
    "RELAY":         "ELECTRICAL",
    "COUPLING":      "MECHANICAL_DRIVE",
    "BEARING":       "MECHANICAL_DRIVE",
    "POMPA":         "AUXILIARY",
    "FILTER":        "AUXILIARY",
    "RADIATOR":      "COOLING",
    "COOLER":        "COOLING",
    "INTERCOOLER":   "COOLING",
    "FUEL":          "FUEL_SYSTEM",
    "INJECTOR":      "FUEL_SYSTEM",
    "NOZZLE":        "FUEL_SYSTEM",
    "GASKET":        "SEALING",
    "PACKING":       "SEALING",
    "MANIFOLD":      "SEALING",
    "STARTING AIR":  "AIR_SYSTEM",
    "AIR INLET":     "AIR_SYSTEM",
}

SUBSYSTEM_ENUM = [
    "ENGINE_TOP_END", "ENGINE_BOTTOM_END", "ELECTRICAL",
    "MECHANICAL_DRIVE", "AUXILIARY", "COOLING",
    "FUEL_SYSTEM", "AIR_SYSTEM", "SEALING", "GENERAL",
]

# ── PROMPTS (AGENTS.md compliant) ────────────────────────────────────────────

SYSTEM_PROMPT = """Kamu adalah expert Process Mining dan Maintenance Engineering untuk sistem pembangkit listrik (Diesel Generator & Transformer — PLN Nusantara Power).

## Domain Knowledge — Sub-system Taxonomy
ENGINE_TOP_END      : CYLINDER HEAD, VALVE, ROCKER ARM, PUSHROD
ENGINE_BOTTOM_END   : PISTON, CON ROD, CRANKSHAFT, LINER
ELECTRICAL          : GENERATOR, STATOR, ROTOR, WINDING, TRAFO, KUMPARAN, RELAY
MECHANICAL_DRIVE    : COUPLING, BEARING
AUXILIARY           : POMPA, FILTER
COOLING             : RADIATOR, COOLER, INTERCOOLER
FUEL_SYSTEM         : FUEL, INJECTOR, NOZZLE
SEALING             : GASKET, PACKING, MANIFOLD
AIR_SYSTEM          : STARTING AIR, AIR INLET
GENERAL             : komponen tidak teridentifikasi

## Activity Categories
CLEANING | INSPECTION | MEASUREMENT | REPLACEMENT | LAPPING | TESTING | SAFETY_INDUCTION

## Anomaly Rules (R1-R6)
R1: REPLACEMENT sebelum INSPECTION — harusnya inspeksi dulu
R2: TESTING sebelum REPLACEMENT — seharusnya ganti dulu baru test
R3: CLEANING setelah REPLACEMENT — tidak lazim bersihkan setelah ganti
R4: MEASUREMENT setelah REPLACEMENT — ukur sebelum ganti
R5: LAPPING tanpa INSPECTION sebelumnya — perlu inspeksi dulu
R6: SAFETY_INDUCTION bukan di awal — harusnya di awal case

## Chain-of-Thought Reasoning (6 langkah)
Untuk setiap event, ikuti langkah berikut:
1. Identifikasi tipe aktivitas dari nama aktivitas
2. Ekstrak nama komponen (max 5 kata)
3. Mapping ke sub_system menggunakan domain knowledge di atas
4. Validasi apakah category sudah benar, koreksi jika salah
5. Cek apakah urutan event melanggar anomaly rules R1-R6
6. Berikan confidence score 0.0-1.0 berdasarkan kejelasan aktivitas

## Output Contract
Respond HANYA dengan JSON array valid, tanpa penjelasan tambahan.
Format: [{"idx":0,"component_name":"...","sub_system":"...","action_type":"...","confidence":0.9,"anomaly_flag":false,"anomaly_reason":""}]"""

FEW_SHOT_USER = """## Contoh 1 — Normal Case (3 events)
Input:
[{"idx":0,"activity":"PEMBERSIHAN GENERATOR","category":"CLEANING","timestamp":"2024-01-15 08:00","is_imputed":false},
 {"idx":1,"activity":"PEMERIKSAAN GENERATOR","category":"INSPECTION","timestamp":"2024-01-15 09:30","is_imputed":false},
 {"idx":2,"activity":"PENGUKURAN BEARING","category":"MEASUREMENT","timestamp":"2024-01-15 11:00","is_imputed":false}]

Output:
[{"idx":0,"component_name":"GENERATOR","sub_system":"ELECTRICAL","action_type":"CLEANING","confidence":0.95,"anomaly_flag":false,"anomaly_reason":""},
 {"idx":1,"component_name":"GENERATOR","sub_system":"ELECTRICAL","action_type":"INSPECTION","confidence":0.95,"anomaly_flag":false,"anomaly_reason":""},
 {"idx":2,"component_name":"BEARING","sub_system":"MECHANICAL_DRIVE","action_type":"MEASUREMENT","confidence":0.95,"anomaly_flag":false,"anomaly_reason":""}]

## Contoh 2 — Anomaly Case (REPLACEMENT sebelum INSPECTION)
Input:
[{"idx":0,"activity":"PENGGANTIAN CYLINDER HEAD","category":"REPLACEMENT","timestamp":"2024-02-10 08:00","is_imputed":false},
 {"idx":1,"activity":"PEMERIKSAAN CYLINDER HEAD","category":"INSPECTION","timestamp":"2024-02-10 10:00","is_imputed":false}]

Output:
[{"idx":0,"component_name":"CYLINDER HEAD","sub_system":"ENGINE_TOP_END","action_type":"REPLACEMENT","confidence":0.9,"anomaly_flag":true,"anomaly_reason":"R1: REPLACEMENT sebelum INSPECTION"},
 {"idx":1,"component_name":"CYLINDER HEAD","sub_system":"ENGINE_TOP_END","action_type":"INSPECTION","confidence":0.9,"anomaly_flag":false,"anomaly_reason":""}]

## Sekarang annotate event berikut untuk case <<CASE_ID>>:"""

# ── HELPERS ───────────────────────────────────────────────────────────────────

def get_client():
    """Validate and initialize OpenRouter SDK client."""
    key = os.environ.get("OPENROUTER_API_KEY", "")
    if not key:
        print("    [WARN] OPENROUTER_API_KEY not set in environment")
        return None, None, "API key not set"
    try:
        from openrouter import OpenRouter
    except ImportError as e:
        print(f"    [WARN] OpenRouter SDK not installed: {e}")
        return None, None, f"SDK not installed: {e}"
    if not OPENROUTER_MODEL:
        print("    [WARN] ai.model not set in config.yaml")
        return None, None, "Model not configured"
    return OpenRouter, OPENROUTER_MODEL, None


def detect_subsystem(activity: str) -> str:
    upper = activity.upper()
    for keyword, subsys in SUBSYSTEM_MAP.items():
        if keyword in upper:
            return subsys
    return "GENERAL"


def extract_component_name(activity: str) -> str:
    """Rule-based component extraction sebagai fallback."""
    patterns = [
        r"(?:PEMBERSIHAN|PEMERIKSAAN|PENGUKURAN|PENGGANTIAN|LAPPING|PENGUJIAN)\s+(.+)",
        r"(?:CLEANING|INSPECTION|MEASUREMENT|REPLACEMENT)\s+(.+)",
    ]
    for p in patterns:
        m = re.search(p, activity.upper())
        if m:
            comp = m.group(1).strip()
            comp = re.sub(r'\s*\(.*\)', '', comp)
            return comp[:50]
    return activity[:50]


def rule_based_annotation(records: list) -> list:
    """Fallback annotation tanpa AI — regex + domain rules."""
    annotated = []
    for rec in records:
        act = rec.get('activity', '')
        rec['component_name'] = extract_component_name(act)
        rec['sub_system']     = detect_subsystem(act)
        rec['action_type']    = rec.get('abstracted_activity', 'OTHER')
        rec['confidence']     = 0.7 if not rec.get('is_imputed') else 0.4
        rec['anomaly_flag']   = False
        rec['anomaly_reason'] = ''
        rec['ai_annotated']   = False
        annotated.append(rec)
    return annotated


def ai_annotate_batch(OpenRouterClass, model: str, api_key: str,
                      case_id: str, events: list) -> list:
    """AI annotation untuk satu case menggunakan OpenRouter SDK."""
    events_summary = [{
        'idx': i,
        'activity': e.get('activity', ''),
        'category': e.get('abstracted_activity', ''),
        'timestamp': e.get('timestamp', ''),
        'is_imputed': e.get('is_imputed', False),
    } for i, e in enumerate(events)]

    user_prompt = FEW_SHOT_USER.replace("<<CASE_ID>>", case_id) + "\n\n" + \
                  json.dumps(events_summary, ensure_ascii=False, indent=2)

    try:
        with OpenRouterClass(api_key=api_key) as openrouter:
            stream = openrouter.chat.send(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                stream=True,
            )

            content = ""
            reasoning_tokens = 0

            for chunk in stream:
                delta_content = chunk.choices[0].delta.content if chunk.choices else None
                if delta_content:
                    content += delta_content
                if hasattr(chunk, 'usage') and chunk.usage:
                    if hasattr(chunk.usage, 'reasoning_tokens'):
                        reasoning_tokens = chunk.usage.reasoning_tokens

            if reasoning_tokens:
                print(f" [reasoning:{reasoning_tokens}t]", end='', flush=True)

            match = re.search(r'\[.*\]', content, re.DOTALL)
            if match:
                return json.loads(match.group())
            else:
                print(f"    [AI WARN] {case_id}: No JSON array in response")

    except Exception as e:
        print(f"    [AI WARN] {case_id}: {e}")
    return []


def merge_annotations(annotations: list, case_events: list) -> list:
    """Merge AI annotations back into events."""
    ann_map = {a['idx']: a for a in annotations if isinstance(a, dict)}
    result = []
    for i, rec in enumerate(case_events):
        ann = ann_map.get(i, {})
        rec['component_name'] = ann.get('component_name', extract_component_name(rec.get('activity', '')))
        rec['sub_system']     = ann.get('sub_system',     detect_subsystem(rec.get('activity', '')))
        rec['action_type']    = ann.get('action_type',    rec.get('abstracted_activity', 'OTHER'))
        rec['confidence']     = ann.get('confidence',     0.7)
        rec['anomaly_flag']   = ann.get('anomaly_flag',   False)
        rec['anomaly_reason'] = ann.get('anomaly_reason', '')
        rec['ai_annotated']   = True
        result.append(rec)
    return result


# ── MAIN ──────────────────────────────────────────────────────────────────────

def run(enriched_csv: str, out_ai_csv: str, out_annotation_log: str,
        force_rule: bool = False):
    print("\n" + "=" * 55)
    print("STEP 2 — LLM Annotation Builder")
    print("=" * 55)

    # Load enriched log
    with open(enriched_csv, encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    print(f"  Loaded {len(records)} enriched events")

    # Group by case
    cases = {}
    for rec in records:
        cases.setdefault(rec['case_id'], []).append(rec)

    # Determine mode
    if force_rule:
        use_ai = False
        print("  Mode         : Rule-based (--skip-gen-ai)")
    else:
        OpenRouterClass, model, err = get_client()
        use_ai = OpenRouterClass is not None
        if use_ai:
            print(f"  Provider     : OpenRouter")
            print(f"  Model        : {model}")
            print(f"  Temperature  : {TEMPERATURE}")
        else:
            print(f"  Mode         : Rule-based fallback")
            if err:
                print(f"  Reason       : {err}")

    all_annotated    = []
    annotation_audit = {}

    for case_id, case_events in sorted(cases.items()):
        if use_ai:
            print(f"  Annotating {case_id} ({len(case_events)} events)...", end='', flush=True)
            api_key = os.environ.get("OPENROUTER_API_KEY", "")
            annotations = ai_annotate_batch(OpenRouterClass, model, api_key,
                                            case_id, case_events)
            if annotations and len(annotations) == len(case_events):
                annotated = merge_annotations(annotations, case_events)
                annotation_audit[case_id] = annotations
                print(" ✓ AI")
            else:
                annotated = rule_based_annotation(case_events)
                print(" → fallback rule-based")
        else:
            annotated = rule_based_annotation(case_events)

        all_annotated.extend(annotated)

    # Save outputs
    if all_annotated:
        fieldnames = list(all_annotated[0].keys())
        with open(out_ai_csv, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            w.writeheader()
            w.writerows(all_annotated)
        print(f"\n  Saved → {out_ai_csv}")

    with open(out_annotation_log, 'w', encoding='utf-8') as f:
        json.dump(annotation_audit, f, ensure_ascii=False, indent=2)
    print(f"  Saved → {out_annotation_log}")

    # Stats
    anomalies = [e for e in all_annotated if str(e.get('anomaly_flag', '')).lower() == 'true']
    print(f"\n  Annotated events : {len(all_annotated)}")
    print(f"  Anomalies flagged: {len(anomalies)}")
    subsys_count = {}
    for e in all_annotated:
        s = e.get('sub_system', 'GENERAL')
        subsys_count[s] = subsys_count.get(s, 0) + 1
    print("\n  Sub-system distribution:")
    for s, c in sorted(subsys_count.items(), key=lambda x: -x[1]):
        print(f"    {s:<22} {c:>4}")

    return all_annotated


if __name__ == "__main__":
    run(
        enriched_csv       = os.path.join(BASE_DIR, "data/processed/log_enriched.csv"),
        out_ai_csv         = os.path.join(BASE_DIR, "data/processed/log_enriched_ai.csv"),
        out_annotation_log = os.path.join(BASE_DIR, "data/processed/annotation_log.json"),
    )
