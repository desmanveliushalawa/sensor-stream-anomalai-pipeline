"""
Skrip Inspeksi Database Telemetri Ciliwung.
Digunakan untuk memeriksa daftar tabel, struktur kolom, tipe data, dan jumlah baris data
pada database telemetry.db secara transparan melalui terminal.
"""

import sqlite3
from pathlib import Path

# Lokasi file database SQLite
DB_PATH = Path(__file__).resolve().parent.parent.parent / "telemetry.db"


def inspect_database():
    if not DB_PATH.exists():
        print(f"[!] File database tidak ditemukan di: {DB_PATH}")
        return

    print("=" * 70)
    print(f"🔍 INSPEKSI DATABASE: {DB_PATH.name}")
    print(f"📁 Lokasi: {DB_PATH.resolve()}")
    print("=" * 70)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # 1. Ambil seluruh nama tabel dari catalog internal sqlite_master
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
    tables = cursor.fetchall()

    if not tables:
        print("[!] Belum ada tabel yang terdaftar di dalam database ini.")
        conn.close()
        return

    print(f"[+] Ditemukan {len(tables)} tabel relasional:\n")

    # 2. Iterasi setiap tabel dan bedah struktur kolomnya via PRAGMA table_info
    for (table_name,) in tables:
        # Hitung jumlah baris data saat ini
        cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
        row_count = cursor.fetchone()[0]

        print(f"📊 Tabel: {table_name} (Total Data: {row_count} baris)")
        print("-" * 70)
        print(f"{'No':<4} | {'Nama Kolom':<25} | {'Tipe Data':<15} | {'Boleh Kosong?':<12} | {'Primary Key'}")
        print("-" * 70)

        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        for col in columns:
            cid, name, col_type, notnull, dflt_value, pk = col
            nullable = "TIDAK (Wajib)" if notnull else "YA (Boleh)"
            is_pk = "✅ YA" if pk else "-"
            print(f"{cid:<4} | {name:<25} | {col_type:<15} | {nullable:<12} | {is_pk}")

        print("=" * 70 + "\n")

    conn.close()


if __name__ == "__main__":
    inspect_database()

