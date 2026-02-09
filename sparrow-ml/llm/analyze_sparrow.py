# Analyze Current Sparrow Installation
import os
from pathlib import Path

print("="*70)
print("SPARROW INSTALLATION ANALYSIS")
print("="*70)

# Check for key Sparrow files
files_to_check = [
    "api.py",
    "config.yml",
    "agents",
    "routers",
    "inference.py",
]

print("\n📁 KEY FILES:")
for file in files_to_check:
    exists = Path(file).exists()
    status = "✅" if exists else "❌"
    print(f"{status} {file}")

print("\n📂 AGENTS DIRECTORY:")
if Path("agents").exists():
    for file in Path("agents").iterdir():
        if file.suffix == '.py':
            print(f"   - {file.name}")

print("\n📂 ROUTERS DIRECTORY:")
if Path("routers").exists():
    for file in Path("routers").iterdir():
        if file.suffix == '.py':
            print(f"   - {file.name}")
else:
    print("   ❌ Routers directory not found")

print("\n📂 ROOT DIRECTORY FILES:")
for file in Path(".").iterdir():
    if file.suffix == '.py':
        print(f"   - {file.name}")

print("\n" + "="*70)