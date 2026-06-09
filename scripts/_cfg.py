"""Print a config value by dotted key. Lists print comma-joined.
Usage: python scripts/_cfg.py configs/defra.yaml paths.raw_dir"""
import sys, yaml
v = yaml.safe_load(open(sys.argv[1]))
for k in sys.argv[2].split("."):
    v = v[k]
print(",".join(str(x) for x in v) if isinstance(v, list) else v)
