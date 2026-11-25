"""
FairStrike - Firebase & Cloud Firestore Automated Setup & Diagnostic Tool.
Provides real diagnostic verification:
1. Validates .env configuration and path resolution.
2. Validates service account key format and permissions.
3. Executes real Firestore read/write/delete roundtrip.
4. Reports exact status with zero credential exposure.
"""
import sys
import json
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.firebase.firestore_manager import (
    FirestoreManager,
    STATUS_CONNECTED,
    STATUS_CONFIG_MISSING,
    STATUS_PERMISSION_DENIED,
    STATUS_DISCONNECTED,
)

def run_diagnostics():
    print("=" * 80)
    print("FAIRSTRIKE: CLOUD FIRESTORE AUTOMATED DIAGNOSTIC TOOL")
    print("=" * 80)
    
    # 1. Inspect configuration
    config.reload_config()
    print(f"[PATH] Project Root          : {config.PROJECT_ROOT}")
    print(f"[ENV]  .env File Found       : {config.ENV_FILE.is_file()}")
    print(f"[CONF] Project ID            : {config.FIREBASE_PROJECT_ID or '(Not configured)'}")
    print(f"[CONF] Collection Name       : {config.FIRESTORE_COLLECTION}")
    print(f"[CONF] Credentials Path      : {config.FIREBASE_CREDENTIALS_PATH}")
    
    cred_exists = config.firebase_credentials_exist()
    print(f"[CONF] Credentials On Disk   : {'FOUND' if cred_exists else 'NOT FOUND'}")
    print("-" * 80)

    if not cred_exists:
        print("\n>>> STATUS: CONFIGURATION MISSING — SAFE LOCAL MODE ACTIVE <<<")
        print("FairStrike is currently saving all matches, turns, shots, and fouls")
        print("to authoritative local disk storage (data/games/). No data is lost.\n")
        print("=" * 80)
        print("ONE UNAVOIDABLE MANUAL STEP TO CONNECT YOUR REAL FIRESTORE DATABASE:")
        print("=" * 80)
        print(FirestoreManager.get_setup_instructions())
        print("=" * 80)
        return False

    # 2. Validate Credentials File Structure
    print("[AUTH] Validating service account credentials JSON structure...")
    try:
        cred_data = json.loads(config.FIREBASE_CREDENTIALS_PATH.read_text(encoding="utf-8"))
        client_email = cred_data.get("client_email", "")
        project_id = cred_data.get("project_id", "")
        private_key = cred_data.get("private_key", "")
        
        if not project_id or not client_email or not private_key:
            print("[ERROR] Credentials JSON is missing required service account fields!")
            return False
            
        print(f"  - Service Account Email : {client_email}")
        print(f"  - Key Project ID        : {project_id}")
        print(f"  - Private Key Present   : Yes (Protected)")
    except Exception as e:
        print(f"[ERROR] Failed to parse credentials JSON: {e}")
        return False

    # 3. Connect and Test Live Roundtrip
    print("\n[TEST] Connecting to Firebase Admin SDK...")
    fm = FirestoreManager()
    connected = fm.connect()
    
    print(f"  - Connection Result     : {connected}")
    print(f"  - Status Label          : {fm.status_label}")
    print(f"  - Status Message        : {fm.status_message}")
    
    if not connected:
        print(f"\n[FAIL] Firestore connection could not be established.")
        if fm.status == STATUS_PERMISSION_DENIED:
            print("Action: In Google Cloud Console, grant 'Cloud Datastore User' role to:")
            print(f"        {client_email}")
        return False

    # 4. Detailed CRUD Diagnostic
    print("\n[TEST] Executing live Firestore CRUD roundtrip against _diagnostics collection...")
    ok, test_msg = fm.test_connection()
    print(f"  - CRUD Roundtrip Result : {'PASSED' if ok else 'FAILED'}")
    print(f"  - Details               : {test_msg}")
    
    if ok:
        print("\n" + "=" * 80)
        print(">>> SUCCESS: REAL CLOUD FIRESTORE LEDGER VERIFIED & ACTIVE! <<<")
        print(f"Project: {config.FIREBASE_PROJECT_ID} | Database: (default) | Collection: {config.FIRESTORE_COLLECTION}")
        print("All matches, shots, fouls, and player records will sync automatically.")
        print("=" * 80)
        return True
    else:
        print(f"\n[FAIL] Live roundtrip test failed: {test_msg}")
        return False

if __name__ == "__main__":
    success = run_diagnostics()
    sys.exit(0 if success else 1)
