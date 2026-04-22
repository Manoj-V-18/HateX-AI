"""
One-time setup script. Run:
    pip install -r requirements.txt
    python setup_structure.py
"""
import os
import shutil

# 1. Create missing directories
for d in ["templates", "scripts", "data", "models"]:
    os.makedirs(d, exist_ok=True)
    print(f"[OK] {d}/")

# 2. Copy files to correct locations
copies = [
    ("auto_label.py", "scripts/auto_label.py"),
    ("index.html",    "templates/index.html"),
]
for src, dst in copies:
    if os.path.exists(src):
        shutil.copy2(src, dst)
        print(f"[OK] {src} → {dst}")
    else:
        print(f"[WARN] Not found: {src}")

# 3. Fix import in scripts/auto_label.py if copied
al_path = "scripts/auto_label.py"
if os.path.exists(al_path):
    with open(al_path, "r", encoding="utf-8") as f:
        c = f.read()
    # no src imports needed in auto_label, nothing to fix

print("\n✅ Structure ready!")
print("\nNext steps:")
print("  1. Train model:   python main.py --mode demo")
print("  2. Launch app:    python app.py")
print("  3. Open browser:  http://localhost:5000")
