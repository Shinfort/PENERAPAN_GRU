import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
import math
import json

def excel_date(serial):
    try:
        return (datetime(1899, 12, 30) + timedelta(days=float(serial))).strftime('%Y-%m-%d')
    except:
        return str(serial)

def parse_time_hours(val):
    if val is None:
        return None
    try:
        # If float (Excel fractional day)
        v = float(val)
        return v * 24.0
    except:
        # If string "HH:MM"
        try:
            parts = str(val).split(':')
            return int(parts[0]) + int(parts[1]) / 60.0
        except:
            return None

with zipfile.ZipFile('Data Trip Singkil 2025.xlsx', 'r') as z:
    shared_strings = []
    if 'xl/sharedStrings.xml' in z.namelist():
        tree = ET.fromstring(z.read('xl/sharedStrings.xml'))
        ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
        for si in tree.findall('ns:si', ns):
            t = si.find('ns:t', ns)
            if t is not None and t.text:
                shared_strings.append(t.text)
            else:
                text = ''.join([r.find('ns:t', ns).text for r in si.findall('ns:r', ns) if r.find('ns:t', ns) is not None and r.find('ns:t', ns).text])
                shared_strings.append(text)

    tree_sheet = ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    ns = {'ns': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    rows = tree_sheet.findall('ns:sheetData/ns:row', ns)
    
    col_names = {
        'C': 'BULAN', 'D': 'DAY', 'E': 'TANGGAL', 'F': 'KAPAL', 
        'G': 'LINTASAN', 'H': 'TRIP', 'I': 'JAM_BERANGKAT', 
        'J': 'JAM_TIBA', 'K': 'TANGGAL_TIBA', 'L': 'LAMA_PERJALANAN', 
        'M': 'KETERANGAN'
    }
    
    records = []
    for r in rows:
        r_num = int(r.attrib.get('r'))
        if r_num <= 5: 
            continue
        row_vals = {}
        for c in r.findall('ns:c', ns):
            ref = c.attrib.get('r')
            col_letter = ''.join([ch for ch in ref if ch.isalpha()])
            cell_type = c.attrib.get('t')
            val = c.find('ns:v', ns)
            val_text = val.text if val is not None else None
            if cell_type == 's' and val_text is not None:
                val_text = shared_strings[int(val_text)]
            if col_letter in col_names:
                row_vals[col_names[col_letter]] = val_text
        if any(row_vals.values()):
            records.append((r_num, row_vals))

# Filter valid records
valid_records = []
for r_num, d in records:
    # Filter out footer questions
    lintasan = str(d.get('LINTASAN', ''))
    if any(q in lintasan.lower() for q in ['faktor', 'apakah']):
        continue
    kapal = str(d.get('KAPAL', ''))
    if not kapal or kapal == 'None':
        continue
    
    # Check if time exists
    dep_raw = d.get('JAM_BERANGKAT')
    arr_raw = d.get('JAM_TIBA')
    dep_h = parse_time_hours(dep_raw)
    arr_h = parse_time_hours(arr_raw)
    
    dur_h = None
    if dep_h is not None and arr_h is not None:
        if arr_h >= dep_h:
            dur_h = arr_h - dep_h
        else:
            dur_h = arr_h + 24.0 - dep_h
            
    tgl = excel_date(d.get('TANGGAL'))
    
    valid_records.append({
        'row': r_num,
        'bulan': d.get('BULAN'),
        'day': d.get('DAY'),
        'tanggal': tgl,
        'kapal': kapal,
        'lintasan': lintasan,
        'trip': d.get('TRIP'),
        'dep_h': dep_h,
        'arr_h': arr_h,
        'dur_h': dur_h,
        'keterangan': d.get('KETERANGAN') or ''
    })

print(f"Total operational records: {len(valid_records)}")
with_times = [r for r in valid_records if r['dur_h'] is not None]
print(f"Total with complete departure & arrival times: {len(with_times)}")

# Stats by ship
ship_stats = {}
for r in with_times:
    k = r['kapal']
    if k not in ship_stats:
        ship_stats[k] = []
    ship_stats[k].append(r['dur_h'])

print("\n--- STATISTIK DURASI PER KAPAL (Jam) ---")
for k, durs in ship_stats.items():
    avg = sum(durs) / len(durs)
    mn = min(durs)
    mx = max(durs)
    std = math.sqrt(sum((x - avg)**2 for x in durs) / len(durs))
    print(f"{k:22s} | N={len(durs):3d} | Min={mn:5.2f}j | Max={mx:5.2f}j | Mean={avg:5.2f}j | Std={std:5.2f}j")

# Stats by route
route_stats = {}
for r in with_times:
    rt = r['lintasan']
    if rt not in route_stats:
        route_stats[rt] = []
    route_stats[rt].append(r['dur_h'])

print("\n--- STATISTIK DURASI PER LINTASAN / RUTE (Jam) ---")
sorted_routes = sorted(route_stats.items(), key=lambda x: len(x[1]), reverse=True)
for rt, durs in sorted_routes:
    avg = sum(durs) / len(durs)
    mn = min(durs)
    mx = max(durs)
    print(f"{rt:32s} | N={len(durs):3d} | Min={mn:5.2f}j | Max={mx:5.2f}j | Mean={avg:5.2f}j")

# Stats by disruption
print("\n--- PENGARUH KETERANGAN / GANGGUAN ---")
disruptions = {'cuaca': [], 'inaportnet': [], 'spb': [], 'muatan': [], 'normal': []}
for r in with_times:
    ket = r['keterangan'].lower()
    if 'cuaca' in ket:
        disruptions['cuaca'].append(r['dur_h'])
    elif 'inaportnet' in ket:
        disruptions['inaportnet'].append(r['dur_h'])
    elif 'spb' in ket:
        disruptions['spb'].append(r['dur_h'])
    elif 'muatan' in ket:
        disruptions['muatan'].append(r['dur_h'])
    else:
        disruptions['normal'].append(r['dur_h'])

for d_name, durs in disruptions.items():
    if durs:
        avg = sum(durs) / len(durs)
        print(f"  {d_name:12s} | N={len(durs):3d} | Rata-rata Durasi={avg:5.2f}j")
    else:
        print(f"  {d_name:12s} | N=  0")

# Save summary to a json file
with open('analisis_data_kapal.json', 'w') as f:
    json.dump({
        'total_records': len(valid_records),
        'complete_records': len(with_times),
        'ships': {k: {'n': len(v), 'mean': sum(v)/len(v), 'min': min(v), 'max': max(v)} for k, v in ship_stats.items()},
        'routes': {k: {'n': len(v), 'mean': sum(v)/len(v), 'min': min(v), 'max': max(v)} for k, v in route_stats.items()},
    }, f, indent=2)
print("\nAnalisis selesai dan disimpan di analisis_data_kapal.json")
