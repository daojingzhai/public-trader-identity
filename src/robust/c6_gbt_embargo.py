"""Run the committed R3 LightGBM driver against an embargoed panel directory.

c3_gbt_r3.py is reused verbatim: its source is loaded and the single hard-coded July panel
root is rewritten to the requested directory before execution. Hyperparameters, the
train/valid/eval split and the R3 volatility rescaling are therefore untouched, and the driver
still writes <root>/gbt_r3/<setting>_<horizon>.json.

Usage: c6_gbt_embargo.py <panelRoot> <setting> <horizonMs>
"""
import sys
from pathlib import Path

DRIVER = Path(__file__).with_name("c3_gbt_r3.py")
COMMITTED_ROOT = 'Path("/path/to/scratch/r732_part2")'

panelRoot, setting, horizon = sys.argv[1], sys.argv[2], sys.argv[3]

# swap only the July panel root; assert the substitution actually fired
source = DRIVER.read_text()
assert source.count(COMMITTED_ROOT) == 1, "panel root literal not found exactly once"
source = source.replace(COMMITTED_ROOT, f'Path("{panelRoot}")')

sys.argv = [str(DRIVER), "july", setting, horizon]
exec(compile(source, str(DRIVER), "exec"), {"__name__": "__main__", "__file__": str(DRIVER)})
