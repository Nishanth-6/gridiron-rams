#!/bin/sh
set -e

mkdir -p /config/.storage

# Seed area and entity registries (only if they don't exist yet)
cp -n /seed-storage/core.area_registry /config/.storage/core.area_registry 2>/dev/null || true
cp -n /seed-storage/core.entity_registry /config/.storage/core.entity_registry 2>/dev/null || true

# Merge MCP server config entry into existing config entries (or seed the whole file)
CONFIG="/config/.storage/core.config_entries"
SEED="/seed-storage/core.config_entries"

if [ ! -f "$CONFIG" ]; then
  cp "$SEED" "$CONFIG"
else
  # Check if mcp_server entry already exists
  if ! grep -q '"mcp_server"' "$CONFIG"; then
    # Extract the MCP entry JSON and inject it into the existing entries array
    MCP_ENTRY=$(sed -n '/^\s*{/,/^\s*}/p' "$SEED" | sed '1d;$d' | sed -n '/\"domain\"/,/}$/p' | sed '$ s/}$/}/' | awk 'NR==1{found=1} found{lines[NR]=$0} END{for(i=1;i<=NR;i++) print lines[i]}')
    # Use a Python one-liner for reliable JSON merging
    python3 -c "
import json, sys
with open('$CONFIG') as f:
    config = json.load(f)
with open('$SEED') as f:
    seed = json.load(f)
for entry in seed['data']['entries']:
    if not any(e.get('domain') == entry['domain'] for e in config['data']['entries']):
        config['data']['entries'].append(entry)
with open('$CONFIG', 'w') as f:
    json.dump(config, f, indent=2)
" 2>/dev/null || true
  fi
fi
