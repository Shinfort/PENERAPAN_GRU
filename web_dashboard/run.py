import sys
import os
import subprocess

if __name__ == "__main__":
    # Pastikan direktori kerja berada di folder script ini
    current_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(current_dir)

    print("=" * 65)
    print("🚀 MEMULAI DASHBOARD KAPAL ACEH SINGKIL (DEEP LEARNING GRU)")
    print("🌐 Alamat Website : http://localhost:8501")
    print("=" * 65)

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port=8501",
        "--server.address=localhost",
        "--server.showEmailPrompt=false",
        "--browser.gatherUsageStats=false"
    ]

    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\nServer Streamlit dihentikan.")
