"""Deliberately inert test fixture; not a language model."""
import json, sys
json.load(sys.stdin)
print(json.dumps({'actions':[], 'clarification':False, 'message':'آماده‌ام.'},ensure_ascii=False))
