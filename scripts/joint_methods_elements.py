"""Task-only element identity and metadata; never rewrites formal PT masks."""
import json

SYMBOLS=('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn '
         'Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La '
         'Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn '
         'Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split()
NUMBERS={s:i+1 for i,s in enumerate(SYMBOLS)}


def atomic_number(element):
    if isinstance(element,int) and not isinstance(element,bool):
        if 1<=element<=118:return element
        raise ValueError('UNKNOWN_ATOMIC_NUMBER:'+str(element))
    symbol=str(element).strip()
    if symbol.upper() in ['D','T']:return 1
    symbol=symbol[:1].upper()+symbol[1:].lower()
    if symbol not in NUMBERS:raise ValueError('UNKNOWN_OR_MISSING_ELEMENT:'+repr(element))
    return NUMBERS[symbol]


def heavy_mask(elements):return [atomic_number(e)>1 for e in elements]


def load_meta(source):
    derived=source/'input_task_heavy_v2.json'
    return json.loads((derived if derived.exists() else source/'input.json').read_text())
