"""
STEP 1 — Data Ingestion & Preprocessing
========================================
Membaca raw CSV event log, membersihkan, dan menghasilkan:
  - data/processed/log_raw.csv       (as-is, minimal cleaning)
  - data/processed/log_enriched.csv  (setelah AI annotation + splitting)

Keputusan desain:
  - Separator: semicolon (;)
  - Encoding: utf-8-sig (handle BOM dari Excel)
  - Work hours: 08:00–16:30
  - Compound activity → SPLIT urutan: CLEANING→INSPECTION→MEASUREMENT→REPLACEMENT
  - Timestamp kosong → IMPUTE (bukan drop), flag is_imputed=True
  - Noise/instruksi kondisional → filter (bukan event proses)
"""

import re
import csv
import os
from datetime import datetime, timedelta, date
from typing import Optional

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
WORK_START = (8, 0)
WORK_END   = (16, 30)
WORK_HOURS_PER_DAY = 8.5

FIXED_SAFETY_MINS = 30
FIXED_POST_TEST_MINS = 30
DEFAULT_IMPUTED_MINS = 60

SPLIT_ORDER = ["PEMBERSIHAN", "PEMERIKSAAN", "PENGUKURAN", "PENGGANTIAN"]
SPLIT_CATEGORY_MAP = {
    "PEMBERSIHAN": "CLEANING",
    "PEMERIKSAAN": "INSPECTION",
    "PENGUKURAN":  "MEASUREMENT",
    "PENGGANTIAN": "REPLACEMENT",
}

ABSTRACTION_MAP = {
    "CLEANING":        ["PEMBERSIHAN", "BERSIHKAN", "CLEANING"],
    "INSPECTION":      ["PEMERIKSAAN", "PENGECEKAN", "INSPEKSI", "INSPECTION",
                        "CEK", "PERIKSA", "KALIBRASI", "ADJUSTING"],
    "MEASUREMENT":     ["PENGUKURAN", "PENGUJIAN", "MEASUREMENT",
                        "HYDRO TEST", "HYDROTEST", "PRESSURE TEST"],
    "REPLACEMENT":     ["PENGGANTIAN", "PERBAIKAN", "REPAIR", "REPLACEMENT"],
    "LAPPING":         ["LAPPING", "SKIR"],
    "TESTING":         ["POST MAINTENANCE TEST", "POST MAINTENACE TEST"],
    "SAFETY_INDUCTION":["SAFETY INDUCTION"],
}

NOISE_PATTERNS = [
    r"^jika\s+ada\s+temuan",
    r"^apabila\s+equipment",
    r"^lakukan\s+perbaikan\s+lanjutan",
    r"^lakukan\s+hydro\s+test",
    r"^lakukan\s+repair",
    r"^setelah\s+repair",
    r"^jika\s+hasil\s+approved",
    r"^angkat\s+cylinder",
    r"^lakukan\s+pengukuran\s+clearance",
    r"^cleaning\s+tube\s+menggunakan",
    r"^pengencangan\s+dan\s+pengujian\s+kekencangan",
    r"^pengujian\s+pressure\s+fuel",
    r"^cek\s+visual",
    r"^inspeksi\s+visual",
    r"^jika\s+ada\s+temuan\s+over",
]

# ── HELPERS ───────────────────────────────────────────────────────────────────

def work_start_dt(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, WORK_START[0], WORK_START[1])

def work_end_dt(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, WORK_END[0], WORK_END[1])

def add_work_minutes(start: datetime, minutes: float) -> datetime:
    remaining = minutes
    current = start
    ws = work_start_dt(current.date())
    we = work_end_dt(current.date())
    if current < ws:
        current = ws
    elif current >= we:
        current = work_start_dt(current.date() + timedelta(days=1))
    while remaining > 0:
        ws = work_start_dt(current.date())
        we = work_end_dt(current.date())
        available = (we - current).total_seconds() / 60
        if remaining <= available:
            current += timedelta(minutes=remaining)
            remaining = 0
        else:
            remaining -= available
            current = work_start_dt(current.date() + timedelta(days=1))
    return current

def parse_duration(s: str) -> Optional[float]:
    if not s:
        return None
    m = re.match(r"([\d.]+)\s*(hr|hrs|hour|hours|day|days)", s.strip().lower())
    if m:
        val = float(m.group(1))
        return val * WORK_HOURS_PER_DAY * 60 if "day" in m.group(2) else val * 60
    return None

def parse_date(s: str) -> Optional[date]:
    if not s or not s.strip():
        return None
    for fmt in ["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y"]:
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            continue
    return None

def classify(activity: str) -> str:
    upper = activity.upper()
    for cat, kws in ABSTRACTION_MAP.items():
        if any(kw in upper for kw in kws):
            return cat
    return "OTHER"

def is_noise(activity: str) -> bool:
    low = activity.lower().strip()
    return any(re.match(p, low) for p in NOISE_PATTERNS)

def needs_split(activity: str) -> list:
    upper = activity.upper()
    found = [kw for kw in SPLIT_ORDER if kw in upper]
    return found if len(found) >= 2 else []

def extract_component(activity: str, actions: list) -> str:
    """Ambil nama komponen dari aktivitas compound."""
    result = activity
    for action in actions:
        result = re.sub(action, '', result, flags=re.IGNORECASE)
    result = re.sub(r',\s*|\s+DAN\s+', ' ', result, flags=re.IGNORECASE)
    result = result.strip(' /,')
    return result.strip()

# ── CORE PIPELINE ─────────────────────────────────────────────────────────────

def load_raw(filepath: str) -> list:
    with open(filepath, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f, delimiter=';'))

def group_by_case(rows: list) -> dict:
    cases = {}
    for row in rows:
        cid = row.get('Task ID', '').strip()
        if cid:
            cases.setdefault(cid, []).append(row)
    return cases

def build_raw_log(cases: dict) -> list:
    """
    As-Is log: minimal processing, hanya parse tanggal dan durasi.
    Tidak ada splitting, tidak ada abstraksi.
    Noise tetap di-filter agar trace valid secara PM.
    """
    records = []
    for case_id, rows in sorted(cases.items()):
        prev_end = None
        valid_dates = []
        for r in rows:
            sd = parse_date(r.get('Actual Start', ''))
            ed = parse_date(r.get('Actual Finish', ''))
            if sd: valid_dates.append(sd)
            if ed: valid_dates.append(ed)
        case_start = min(valid_dates) if valid_dates else None
        case_end   = max(valid_dates) if valid_dates else None

        valid_rows = [r for r in rows if not is_noise(r.get('Task/Activity',''))]

        for i, row in enumerate(valid_rows):
            act = row.get('Task/Activity', '').strip()
            sd  = parse_date(row.get('Actual Start', ''))
            ed  = parse_date(row.get('Actual Finish', ''))
            hrs = row.get('Hours', '')
            dur = parse_duration(hrs)
            is_imputed = (sd is None or ed is None)

            # Generate timestamps
            if 'SAFETY INDUCTION' in act.upper():
                base = work_start_dt(case_start) if case_start else None
                ts_start = base
                ts_end   = add_work_minutes(base, FIXED_SAFETY_MINS) if base else None
            elif 'POST' in act.upper() and ('TEST' in act.upper() or 'MAINTENANCE' in act.upper()):
                ts_start = prev_end if prev_end else (work_end_dt(case_end) if case_end else None)
                ts_end   = add_work_minutes(ts_start, FIXED_POST_TEST_MINS) if ts_start else None
            elif sd and ed:
                ts_start = prev_end if (prev_end and prev_end.date() == sd) else work_start_dt(sd)
                ts_end   = add_work_minutes(ts_start, dur) if dur else work_end_dt(ed)
            elif sd:
                ts_start = prev_end if prev_end else work_start_dt(sd)
                ts_end   = add_work_minutes(ts_start, dur or DEFAULT_IMPUTED_MINS)
            elif case_start and case_end:
                frac = i / max(len(valid_rows) - 1, 1)
                span = (case_end - case_start).days
                imp_day = case_start + timedelta(days=int(frac * span))
                ts_start = prev_end if (prev_end and prev_end.date() <= imp_day) else work_start_dt(imp_day)
                ts_end   = add_work_minutes(ts_start, dur or DEFAULT_IMPUTED_MINS)
            else:
                ts_start = ts_end = None

            records.append({
                'case_id':         case_id,
                'activity':        act,
                'timestamp':       ts_start.strftime('%Y-%m-%dT%H:%M:%S') if ts_start else None,
                'timestamp_end':   ts_end.strftime('%Y-%m-%dT%H:%M:%S') if ts_end else None,
                'duration_min':    round((ts_end - ts_start).total_seconds()/60, 1) if ts_start and ts_end else None,
                'is_imputed':      is_imputed,
                'original_start':  row.get('Actual Start',''),
                'original_end':    row.get('Actual Finish',''),
                'original_hours':  hrs,
            })
            if ts_end:
                prev_end = ts_end
    return records

def build_enriched_log(cases: dict) -> list:
    """
    Enriched log: split compound + abstraksi ke 6 kategori + impute timestamp.
    """
    records = []
    for case_id, rows in sorted(cases.items()):
        valid_dates = []
        for r in rows:
            sd = parse_date(r.get('Actual Start', ''))
            ed = parse_date(r.get('Actual Finish', ''))
            if sd: valid_dates.append(sd)
            if ed: valid_dates.append(ed)
        case_start = min(valid_dates) if valid_dates else None
        case_end   = max(valid_dates) if valid_dates else None

        # Expand compound activities
        expanded = []
        for row in rows:
            act = row.get('Task/Activity', '').strip()
            if is_noise(act):
                continue
            actions = needs_split(act)
            if actions:
                comp = extract_component(act, actions)
                dur_total = parse_duration(row.get('Hours',''))
                dur_split = dur_total / len(actions) if dur_total else None
                for idx, action in enumerate(actions):
                    new_row = dict(row)
                    new_row['Task/Activity'] = f"{action} {comp}".strip()
                    new_row['_category']     = SPLIT_CATEGORY_MAP[action]
                    new_row['_split_idx']    = idx
                    new_row['_split_of']     = act
                    new_row['_split_dur']    = dur_split
                    new_row['_is_split']     = True
                    expanded.append(new_row)
            else:
                row['_category']  = classify(act)
                row['_split_idx'] = 0
                row['_split_of']  = None
                row['_split_dur'] = None
                row['_is_split']  = False
                expanded.append(row)

        prev_end = None
        for i, row in enumerate(expanded):
            act      = row.get('Task/Activity', '').strip()
            cat      = row.get('_category', classify(act))
            sd       = parse_date(row.get('Actual Start', ''))
            ed       = parse_date(row.get('Actual Finish', ''))
            dur      = row.get('_split_dur') or parse_duration(row.get('Hours',''))
            is_imp   = (sd is None or ed is None)

            if 'SAFETY_INDUCTION' in cat:
                base     = work_start_dt(case_start) if case_start else None
                ts_start = base
                ts_end   = add_work_minutes(base, FIXED_SAFETY_MINS) if base else None
            elif cat == 'TESTING':
                ts_start = prev_end if prev_end else (work_end_dt(case_end) if case_end else None)
                ts_end   = add_work_minutes(ts_start, FIXED_POST_TEST_MINS) if ts_start else None
            elif sd and ed:
                ts_start = prev_end if (prev_end and prev_end.date() == sd) else work_start_dt(sd)
                ts_end   = add_work_minutes(ts_start, dur) if dur else work_end_dt(ed)
            elif sd:
                ts_start = prev_end if prev_end else work_start_dt(sd)
                ts_end   = add_work_minutes(ts_start, dur or DEFAULT_IMPUTED_MINS)
            elif case_start and case_end:
                frac    = i / max(len(expanded) - 1, 1)
                span    = (case_end - case_start).days
                imp_day = case_start + timedelta(days=int(frac * span))
                ts_start = prev_end if (prev_end and prev_end.date() <= imp_day) else work_start_dt(imp_day)
                ts_end   = add_work_minutes(ts_start, dur or DEFAULT_IMPUTED_MINS)
            else:
                ts_start = ts_end = None

            records.append({
                'case_id':          case_id,
                'activity':         act,
                'abstracted_activity': cat,
                'timestamp':        ts_start.strftime('%Y-%m-%dT%H:%M:%S') if ts_start else None,
                'timestamp_end':    ts_end.strftime('%Y-%m-%dT%H:%M:%S') if ts_end else None,
                'duration_min':     round((ts_end - ts_start).total_seconds()/60, 1) if ts_start and ts_end else None,
                'is_imputed':       is_imp,
                'is_split':         row.get('_is_split', False),
                'split_of':         row.get('_split_of'),
                'original_start':   row.get('Actual Start',''),
                'original_end':     row.get('Actual Finish',''),
                'original_hours':   row.get('Hours',''),
            })
            if ts_end:
                prev_end = ts_end
    return records

def save_csv(records: list, path: str):
    if not records:
        return
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()), extrasaction='ignore')
        w.writeheader()
        w.writerows(records)
    print(f"  Saved → {path}  ({len(records)} rows)")

def run(raw_csv: str, out_raw: str, out_enriched: str):
    print("=" * 55)
    print("STEP 1 — Data Ingestion & Preprocessing")
    print("=" * 55)
    rows  = load_raw(raw_csv)
    cases = group_by_case(rows)
    print(f"  Raw rows      : {len(rows)}")
    print(f"  Unique cases  : {len(cases)}")

    raw_log      = build_raw_log(cases)
    enriched_log = build_enriched_log(cases)

    print(f"\n  As-Is events  : {len(raw_log)}")
    print(f"  Enriched events: {len(enriched_log)}")

    save_csv(raw_log,      out_raw)
    save_csv(enriched_log, out_enriched)

    imputed  = sum(1 for e in enriched_log if e['is_imputed'])
    split    = sum(1 for e in enriched_log if e['is_split'])
    print(f"\n  Imputed timestamps : {imputed}")
    print(f"  Split activities   : {split}")
    return raw_log, enriched_log

if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run(
        raw_csv     = os.path.join(BASE, "data/raw/event_log-time.csv"),
        out_raw     = os.path.join(BASE, "data/processed/log_raw.csv"),
        out_enriched= os.path.join(BASE, "data/processed/log_enriched.csv"),
    )
