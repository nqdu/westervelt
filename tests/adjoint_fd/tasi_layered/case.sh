# the tasi case with two layers in the water and two in the solid: density and expansion
# coefficient jump inside each medium, where the fluid's heat equation has no
# interface term of its own (heat.pdf section 3) and the kernels are
# discontinuous. The bumps of case tasi straddle both jumps.
source "$HERE/tasi/case.sh"
DATA_FROM=tasi

case_setup() {
    python3 - <<PY
import yaml
m = yaml.safe_load(open('DATA/mesh.yaml'))
def box(tag, z0, z1):
    return {'material_tag': tag, 'index_range': {'x': [0, 9], 'y': [0, 9], 'z': [z0, z1]}}
# solid rows 0-5 (tag 1), 6-7 (tag 2); water rows 8 (tag 0), 9-11 (tag 3)
m['materials'] = [{'type': 0}, {'type': 1}, {'type': 1}, {'type': 0}]
m['domain'] = [box(1, 0, 5), box(2, 6, 7), box(0, 8, 8), box(3, 9, 11)]
yaml.safe_dump(m, open('DATA/mesh.yaml', 'w'))
c = yaml.safe_load(open('DATA/config.yaml'))
def mat(tag, mech, heat):
    return {'tag': tag, 'fileorstr': mech, 'type': 'str', 'heat': heat, 'heat_type': 'str'}
c['materials']['domain'] = [
    mat(0, '0 0 1.0 2.0', '3 0 1.0 1.0 3.0e-3'),
    mat(1, '1 0 2.0 3.0 1.5', '3 0 1.0 1.0 3.0e-3'),
    mat(2, '1 0 1.4 3.0 1.5', '3 0 1.0 1.0 4.5e-3'),
    mat(3, '0 0 0.7 2.0', '3 0 1.0 1.0 2.0e-3')]
yaml.safe_dump(c, open('DATA/config.yaml', 'w'), sort_keys=False)
PY
}
