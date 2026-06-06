"""
STEP 2 — AI Annotation Builder (Optimized for Gemini API)
==================================================
Menggunakan Google Gemini SDK TERBARU (google-genai)
Model: gemini-2.5-flash
"""

import csv
import json
import os
import time

from dotenv import load_dotenv
load_dotenv()

from google import genai
from google.genai import types

# ── CONFIG ────────────────────────────────────────────────────────────────────
PROVIDER       = "gemini"
GEMINI_MODEL   = "gemini-3.1-flash-lite"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

# Sub-system taxonomy
SUBSYSTEM_MAP = {
    "CYLINDER HEAD": "ENGINE_TOP_END", "VALVE": "ENGINE_TOP_END",
    "ROCKER ARM": "ENGINE_TOP_END", "PUSHROD": "ENGINE_TOP_END",
    "PISTON": "ENGINE_BOTTOM_END", "CON ROD": "ENGINE_BOTTOM_END",
    "CRANKSHAFT": "ENGINE_BOTTOM_END", "LINER": "ENGINE_BOTTOM_END",
    "GENERATOR": "ELECTRICAL", "STATOR": "ELECTRICAL", "ROTOR": "ELECTRICAL",
    "WINDING": "ELECTRICAL", "TRAFO": "ELECTRICAL", "KUMPARAN": "ELECTRICAL",
    "RELAY": "ELECTRICAL", "COUPLING": "MECHANICAL_DRIVE", "BEARING": "MECHANICAL_DRIVE",
    "POMPA": "AUXILIARY", "FILTER": "AUXILIARY", "RADIATOR": "COOLING",
    "COOLER": "COOLING", "INTERCOOLER": "COOLING", "FUEL": "FUEL_SYSTEM",
    "INJECTOR": "FUEL_SYSTEM", "NOZZLE": "FUEL_SYSTEM", "GASKET": "SEALING",
    "PACKING": "SEALING", "MANIFOLD": "SEALING", "STARTING AIR": "AIR_SYSTEM",
    "AIR INLET": "AIR_SYSTEM"
}

SYSTEM_PROMPT = """Kamu adalah expert Process Mining dan Maintenance Engineering pembangkit listrik.
Tugasmu adalah menganotasi event log maintenance (Jobcard) untuk diekstrak menjadi data terstruktur tanpa fine-tuning.

ATURAN SUB-SYSTEM (PILIH SALAH SATU):
[ENGINE_TOP_END, ENGINE_BOTTOM_END, ELECTRICAL, MECHANICAL_DRIVE, AUXILIARY, COOLING, FUEL_SYSTEM, AIR_SYSTEM, SEALING, GENERAL]

ATURAN ACTION_TYPE (PILIH SALAH SATU - JANGAN BUAT YANG BARU):
[SAFETY_INDUCTION, CLEANING, INSPECTION, MEASUREMENT, REPLACEMENT, TESTING, OTHER]

ATURAN ANOMALI (anomaly_flag = true JIKA):
1. Urutan fatal: REPLACEMENT terjadi tanpa ada INSPECTION atau MEASUREMENT sebelumnya.
2. Pengulangan berlebihan: Aktivitas yang sama terjadi >2 kali berturut-turut pada komponen yang sama tanpa alasan logis.
3. TESTING dilakukan di awal atau di tengah sebelum pekerjaan utama (Cleaning/Replacement) selesai.

FORMAT OUTPUT WAJIB (JSON Array of Objects):
[
  {
    "idx": <integer dari data input>,
    "component_name": "<string spesifik nama komponen, misal: 'INTAKE VALVE', max 5 kata>",
    "sub_system": "<string HANYA dari daftar Aturan Sub-System>",
    "action_type": "<string HANYA dari daftar Aturan Action_Type>",
    "confidence": <float 0.0 - 1.0>,
    "anomaly_flag": <boolean true/false>,
    "anomaly_reason": "<string singkat jika anomali, misal: 'Replacement tanpa Inspeksi'>"
  }
]"""

# ── HELPERS ───────────────────────────────────────────────────────────────────

def get_client():
    """Initialize SDK genai terbaru"""
    if not GEMINI_API_KEY:
        print("    [WARN] GEMINI_API_KEY tidak ditemukan di .env. Fallback ke Rule-based.")
        return None, None

    try:
        # PENGGUNAAN SDK BARU (TANPA .configure)
        client = genai.Client(api_key=GEMINI_API_KEY)
        return client, GEMINI_MODEL
    except Exception as e:
        print(f"    [WARN] Gagal inisialisasi Gemini: {e}")
        return None, None

def detect_subsystem(activity: str) -> str:
    upper = activity.upper()
    for keyword, subsys in SUBSYSTEM_MAP.items():
        if keyword in upper:
            return subsys
    return "GENERAL"

def extract_component_name(activity: str) -> str:
    import re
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

def ai_annotate_batch(client, model_name: str, case_id: str, events: list) -> list:
    """AI annotation dengan retry limit dan minimasi token input."""

    events_summary = [{
        'idx': i,
        'activity': e.get('activity',''),
        'category': e.get('abstracted_activity','')
    } for i, e in enumerate(events)]

    prompt_data = json.dumps(events_summary, ensure_ascii=False)

    max_retries = 3
    for attempt in range(max_retries):
        try:
            # PENGGUNAAN GENERATE SDK BARU
            response = client.models.generate_content(
                model=model_name,
                contents=prompt_data,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    temperature=0.0
                )
            )

            annotations = json.loads(response.text)

            if len(annotations) == len(events):
                return annotations
            else:
                raise ValueError("Jumlah array output tidak sama dengan input")

        except Exception as e:
            wait_time = 30 * (attempt + 1)
            print(f"      [RETRY {attempt+1}/{max_retries}] Error: {str(e)[:50]}... waiting {wait_time}s")
            time.sleep(wait_time)

    print(f"    [AI FAIL] {case_id}: Gagal setelah {max_retries} percobaan.")
    return []


def merge_annotations(records: list, annotations: list, case_events: list) -> list:
    ann_map = {a.get('idx'): a for a in annotations if isinstance(a, dict)}
    result = []
    for i, rec in enumerate(case_events):
        ann = ann_map.get(i, {})

        # Ambil nilai dari AI atau fallback
        comp_name = ann.get('component_name', extract_component_name(rec.get('activity', '')))
        subsys = ann.get('sub_system', detect_subsystem(rec.get('activity', '')))
        action = ann.get('action_type', rec.get('abstracted_activity', 'OTHER'))

        # Simpan nilai individual untuk keperluan analisis data
        rec['component_name'] = comp_name
        rec['sub_system'] = subsys
        rec['action_type'] = action
        rec['confidence'] = ann.get('confidence', 0.7)

        # -----------------------------------------------------------------
        # REFACTOR SOLUSI: Buat kolom baru khusus untuk Process Mining
        # Kolom ini yang WAJIB dipakai sebagai 'concept:name' di PM4Py
        # -----------------------------------------------------------------
        rec['pm_activity'] = f"{action} - {subsys}"

        a_flag = ann.get('anomaly_flag', False)
        if isinstance(a_flag, str):
            a_flag = a_flag.lower() == 'true'

        rec['anomaly_flag'] = a_flag
        rec['anomaly_reason'] = ann.get('anomaly_reason', '')
        rec['ai_annotated'] = True
        result.append(rec)
    return result
# ── MAIN ──────────────────────────────────────────────────────────────────────

def run(enriched_csv: str, out_ai_csv: str, out_annotation_log: str):
    with open(enriched_csv, encoding='utf-8-sig') as f:
        records = list(csv.DictReader(f))
    print(f"  Loaded {len(records)} enriched events")

    cases = {}
    for rec in records:
        cases.setdefault(rec['case_id'], []).append(rec)

    client, model_name = get_client()
    use_ai = client is not None
    print(f"  AI Provider  : {PROVIDER if use_ai else 'NONE (fallback)'}")
    if use_ai:
        print(f"  Model        : {model_name}")

    all_annotated = []
    annotation_audit = {}

    for case_id, case_events in sorted(cases.items()):
        if use_ai:
            print(f"  Annotating {case_id} ({len(case_events)} events)...", end='', flush=True)

            time.sleep(10.0)

            annotations = ai_annotate_batch(client, model_name, case_id, case_events)
            if annotations:
                annotated = merge_annotations(records, annotations, case_events)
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
        print(f"\n  Saved → {os.path.basename(out_ai_csv)}")

    with open(out_annotation_log, 'w', encoding='utf-8') as f:
        json.dump(annotation_audit, f, ensure_ascii=False, indent=2)
    print(f"  Saved → {os.path.basename(out_annotation_log)}")

    # Stats
    anomalies = [e for e in all_annotated if str(e.get('anomaly_flag','')).lower() == 'true']
    print(f"\n  Annotated events : {len(all_annotated)}")
    print(f"  Anomalies flagged: {len(anomalies)}")

    return all_annotated

if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run(
        enriched_csv      = os.path.join(BASE, "data/processed/log_enriched.csv"),
        out_ai_csv        = os.path.join(BASE, "data/processed/log_enriched_ai.csv"),
        out_annotation_log= os.path.join(BASE, "data/processed/annotation_log.json"),
    )