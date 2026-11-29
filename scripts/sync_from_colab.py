import sqlite3
import sys
import zipfile
from pathlib import Path

BASE_DIR = Path("D:/Mlops_Cp/mlops")
BUNDLE_ZIP = BASE_DIR / "retrained_bundle.zip"
DOWNLOADS_BUNDLE = Path.home() / "Downloads" / "retrained_bundle.zip"


def main():
    zip_path = None
    if BUNDLE_ZIP.exists():
        zip_path = BUNDLE_ZIP
    elif DOWNLOADS_BUNDLE.exists():
        zip_path = DOWNLOADS_BUNDLE

    if not zip_path:
        print(
            f"Error: Could not find 'retrained_bundle.zip' "
            f"in {BASE_DIR} or {DOWNLOADS_BUNDLE.parent}!"
        )
    print(
        "Please place the downloaded 'retrained_bundle.zip' " "in your mlops directory and rerun."
    )
    sys.exit(1)

    print(f"[*] Found bundle at: {zip_path}")
    print("[*] Extracting files into project directory...")

    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(BASE_DIR)

    print("[*] Extraction complete!")

    # Fix SQLite paths in mlflow.db
    mlflow_db = BASE_DIR / "mlflow.db"
    if mlflow_db.exists():
        print("[*] Patching MLflow absolute paths for Windows...")
        conn = sqlite3.connect(mlflow_db)
        new_base = "file:///D:/Mlops_Cp/mlops"
        old_bases = ["file:///content/mlops", "/content/mlops"]

        for old_base in old_bases:
            for table, col in [
                ("experiments", "artifact_location"),
                ("runs", "artifact_uri"),
                ("model_versions", "source"),
            ]:
                try:
                    conn.execute(
                        f"UPDATE {table} SET {col} = " f"REPLACE({col}, '{old_base}', '{new_base}')"
                    )

                except Exception:
                    pass

            for table, col in [
                ("logged_models", "artifact_location"),
                ("model_versions", "storage_location"),
            ]:
                try:
                    conn.execute(
                        f"UPDATE {table} SET {col} = " f"REPLACE({col}, '{old_base}', '{new_base}')"
                    )
                except Exception:
                    pass

        conn.commit()
        conn.close()
        print("[*] MLflow database paths successfully patched!")

    # Copy bundle or clean up
    print("\n[SUCCESS] Sync completed! All Colab T4 GPU artifacts are integrated.")
    print("Refresh your Streamlit dashboard and Grafana to see the newly promoted model!")


if __name__ == "__main__":
    main()
