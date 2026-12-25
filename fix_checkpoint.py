# Create a file called fix_checkpoint.py
import json

with open('ultimate_checkpoint.json', 'r') as f:
    checkpoint = json.load(f)

# Roll back to index 5 (so it will re-process requirement 7)
checkpoint['last_index'] = 5

# Remove the failed result if it exists
if checkpoint['results'] and len(checkpoint['results']) > 6:
    checkpoint['results'] = checkpoint['results'][:6]  # Keep only first 6

with open('ultimate_checkpoint.json', 'w') as f:
    json.dump(checkpoint, f, indent=2)

print("✓ Checkpoint rolled back to index 5")
print(f"   Results kept: {len(checkpoint['results'])}")