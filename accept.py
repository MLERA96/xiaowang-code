"""Compare regenerated rankings, scores and decisions to the handoff snapshot."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
out=Path('proposed/fixed_q98')
for source,name in [('table.csv','table.csv'),('details.csv','details.csv'),('fits.csv','fits.csv'),('pisd/table.csv','classification.csv')]:
    pd.testing.assert_frame_equal(pd.read_csv(out/source),pd.read_csv('reference/'+name),atol=1e-7,rtol=0)
pred={r['run']:r for r in json.loads((out/'predictions.json').read_text())}
cases=pd.read_csv(out/'pisd/cases.csv').set_index('run')
ref=pd.read_csv('reference/runs.csv').set_index('run')
assert set(pred)==set(cases.index)==set(ref.index) and len(pred)==100
for run,r in pred.items():
    assert '|'.join(r['pred'])==ref.at[run,'ranking'],run
    assert abs(r['MAP3']-ref.at[run,'MAP3'])<1e-8
for g in ('coolant','hydraulics','probe'):
    assert cases.loc[ref.index,g+'_yes'].equals(ref[g+'_yes'])
    np.testing.assert_allclose(cases.loc[ref.index,g+'_score'],ref[g+'_score'],atol=1e-6,rtol=0)
print('PASS: five baselines, 100 rankings, 300 decisions and scores match the reference.')
