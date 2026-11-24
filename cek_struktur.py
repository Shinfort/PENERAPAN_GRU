import pandas as pd

FILE = "Data Trip Singkil 2025.xlsx"

# Lihat semua sheet
xl = pd.ExcelFile(FILE)
print("Sheet names:", xl.sheet_names)

# Baca tanpa header untuk lihat 15 baris pertama
df_raw = pd.read_excel(FILE, sheet_name='Sheet2', header=None, nrows=15)
print("\n=== 15 baris pertama (tanpa header) ===")
for i, row in df_raw.iterrows():
    print(f"Baris {i}: {row.tolist()}")