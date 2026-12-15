"""Run all Langevin simulations of the write-up and write results/langevin.json (about 10-15 minutes)."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from leverpaths import langevin

OUT = os.path.join(os.path.dirname(__file__), '..', 'results'); os.makedirs(OUT, exist_ok=True)
json.dump(langevin.run_all(), open(os.path.join(OUT, 'langevin.json'), 'w'), indent=1, default=float)
print('wrote results/langevin.json')
