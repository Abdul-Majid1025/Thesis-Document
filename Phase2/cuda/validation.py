from odbAccess import openOdb
import numpy as np

cpu = openOdb('ShearWaveSimulation_50X50X40Elements_cpu.odb', readOnly=True)
gpu = openOdb('ShearWaveSimulation_50X50X40Elements.odb', readOnly=True)
step = 'Step-1'                      # check your step name
fc = cpu.steps[step].frames
fg = gpu.steps[step].frames
assert len(fc) == len(fg)

for name in ['U', 'V']:
    worst_abs, worst_rel = 0.0, 0.0
    for a, b in zip(fc, fg):
        da = np.array([v.data for v in a.fieldOutputs[name].values])
        db = np.array([v.data for v in b.fieldOutputs[name].values])
        scale = max(np.abs(da).max(), 1e-30)
        diff = np.abs(da - db).max()
        worst_abs = max(worst_abs, diff)
        worst_rel = max(worst_rel, diff / scale)
    print(name, 'max abs diff', worst_abs, 'max rel (to max |value|)', worst_rel)