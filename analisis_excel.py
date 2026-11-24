import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

def excel_date(serial):
    try:
        return (datetime(1899, 12, 30) + timedelta(days=float(serial))).strftime('%Y-%m-%d')
    except:
        return str(serial)

def excel_time(serial):
    try:
        total_seconds = float(serial) * 86400
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = int(total_seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    except:
        return str(serial)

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

    print(f"Total data rows parsed: {len(records)}")
    
    has_berangkat = [r for r in records if r[1].get('JAM_BERANGKAT') is not None]
    has_tiba = [r for r in records if r[1].get('JAM_TIBA') is not None]
    has_both = [r for r in records if r[1].get('JAM_BERANGKAT') is not None and r[1].get('JAM_TIBA') is not None]
    
    print(f"Rows with JAM_BERANGKAT: {len(has_berangkat)}")
    print(f"Rows with JAM_TIBA: {len(has_tiba)}")
    print(f"Rows with both: {len(has_both)}")
    
    months = {}
    months_with_both = {}
    for r_num, d in records:
        b = d.get('BULAN', 'Unknown')
        months[b] = months.get(b, 0) + 1
        if d.get('JAM_BERANGKAT') and d.get('JAM_TIBA'):
            months_with_both[b] = months_with_both.get(b, 0) + 1
            
    print("\nDistribution by BULAN (total vs with both times):")
    for b, cnt in months.items():
        print(f"  {b:15s}: {cnt:4d} total | {months_with_both.get(b, 0):4d} with both times")

    print("\nSample rows that HAVE both times:")
    for r_num, d in has_both[:8]:
        tgl = excel_date(d.get('TANGGAL'))
        j_ber = excel_time(d.get('JAM_BERANGKAT'))
        j_tib = excel_time(d.get('JAM_TIBA'))
        kapal = d.get('KAPAL')
        lintasan = d.get('LINTASAN')
        durasi = d.get('LAMA_PERJALANAN')
        ket = d.get('KETERANGAN')
        print(f"Row {r_num:4d} | {tgl} | {kapal:20s} | {lintasan:28s} | Dept: {j_ber} | Arr: {j_tib} | Dur: {durasi} | Ket: {ket}")

    print("\nSample rows that DO NOT have both times (e.g. from early months):")
    no_times = [r for r in records if not (r[1].get('JAM_BERANGKAT') and r[1].get('JAM_TIBA'))]
    for r_num, d in no_times[:5]:
        tgl = excel_date(d.get('TANGGAL'))
        kapal = d.get('KAPAL')
        lintasan = d.get('LINTASAN')
        print(f"Row {r_num:4d} | {tgl} | {kapal} | {lintasan} | Dept: {d.get('JAM_BERANGKAT')} | Arr: {d.get('JAM_TIBA')}")

    # Check unique ships and routes
    ships = set(d.get('KAPAL') for _, d in records if d.get('KAPAL'))
    routes = set(d.get('LINTASAN') for _, d in records if d.get('LINTASAN'))
    print(f"\nUnique Ships ({len(ships)}):", ships)
    print(f"\nUnique Routes ({len(routes)}):", routes)
