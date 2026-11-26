"""
Banc d'essai HORS ROS : rejoue « covapsy chrono » en quelques secondes pour régler le pilote.

Il réutilise le monde physique du simulateur (covapsy_simple_sim.monde, sans ROS) et
reproduit la chaîne ROS 2 de la course :

    Monde (lidar 11 Hz, ultrasons 20 Hz) -> Conducteur (notre algorithme, conduite.py)
      -> latence -> safety_watchdog (50 Hz : saturations, freinage d'urgence)
      -> Monde ;  race_manager (10 Hz : blocage -> REVERSING)

Ce n'est qu'un outil de réglage : la mesure officielle reste « covapsy chrono ».

    python3 outils/banc_essai.py                      # 3 circuits du chrono, réglages YAML
    python3 outils/banc_essai.py --sens inverse       # dans l'autre sens
    python3 outils/banc_essai.py --set vitesse_max=2.5 --set acc_laterale=5.5
    python3 outils/banc_essai.py --base               # pilote de base (référence ~224 s)
"""
import argparse
import math
import os
import sys

import numpy as np
import yaml

ICI = os.path.dirname(os.path.abspath(__file__))
PAQUET = os.path.dirname(ICI)
sys.path.insert(0, PAQUET)
sys.path.insert(0, os.path.join(os.path.dirname(PAQUET), 'covapsy_simple_sim'))

from covapsy_pilote.conduite import Conducteur, reglages_depuis   # noqa: E402
from covapsy_simple_sim.carte import charger_circuit, franchit     # noqa: E402
from covapsy_simple_sim.monde import Monde                         # noqa: E402

CIRCUITS = ['piste_officielle_obstacles', 'epingle', 'ovale_obstacles']
YAML = os.path.join(PAQUET, 'config', 'pilote.yaml')


def lire_yaml(chemin=YAML):
    with open(chemin) as f:
        return yaml.safe_load(f)['/**/pilote']['ros__parameters']


class PiloteBase:
    """Le pilote fourni (direction la plus dégagée, 1 m/s), pour comparer."""

    def __init__(self, vitesse=1.0):
        self.v = vitesse
        self.cote = None

    def conduire(self, a, d, us_avant=math.inf, **_):
        from covapsy_pilote.outils_scan import distance_secteur, lisser
        dd = np.minimum(d, 4.0)
        m = np.abs(a) <= math.radians(90)
        s = lisser(dd[m], 15)
        best = np.flatnonzero(s >= s.max() - 0.05)
        ang = float(a[m][best[len(best) // 2]])
        g = min(distance_secteur(a, d, 15, 120), 0.8)
        dr = min(distance_secteur(a, d, -120, -15), 0.8)
        br = max(-0.35, min(0.35, ang + 0.8 * (g - dr)))
        devant = min(distance_secteur(a, d, -10, 10), us_avant)
        return _D(self.v * max(0.3, min(1.0, devant / 1.0)), br)

    def se_degager(self, a, d, us_arriere=math.inf):
        from covapsy_pilote.outils_scan import distance_secteur
        if self.cote is None:
            self.cote = 1.0 if distance_secteur(a, d, 60, 120) >= distance_secteur(
                a, d, -120, -60) else -1.0
        arr = min(distance_secteur(a, d, 160, -160), us_arriere)
        return _D(0.0 if arr < 0.15 else -0.5, -self.cote * 0.35)

    def fin_recul(self):
        self.cote = None


class _D:
    def __init__(self, v, b):
        self.vitesse, self.braquage, self.limite = v, b, ''


def vers_scan_ros(d, portee_max=12.0, portee_min=0.10):
    """Ce que reçoit le nœud pilote : float32, inf -> portée max (comme outils_scan)."""
    d = d.astype(np.float32).astype(np.float64)
    return np.where(np.isinf(d), portee_max, d)


def course(circuit, pilote, tours=3, duree_max=180.0, sens='normal', latence=0.03,
           graine=0, trace=False):
    c = charger_circuit(circuit)
    if sens == 'inverse':
        c = c.inverse()
    monde = Monde(c, ['car1'], graine=graine)
    v = monde.voitures['car1']
    dt = 0.01
    etat = 'WAITING'
    t_scan = t_us = t_wd = t_rm = -1.0
    file_cmd, cmd = [], (0.0, 0.0)
    us = {'avant': math.inf, 'arriere': math.inf, 'gauche': math.inf, 'droite': math.inf}
    front = rear = math.inf
    bloque_depuis = recul_depuis = None
    passages, sens_course, n_recul, limites = [], None, 0, {}
    pos = (v.x, v.y)
    chemin = []
    while monde.t < duree_max:
        monde.pas(dt)
        t = monde.t
        if trace and int(round(t / dt)) % 5 == 0:
            chemin.append((t, v.x, v.y, v.v, etat))
        f = franchit(pos, (v.x, v.y), c.ligne_arrivee)
        pos = (v.x, v.y)
        if f:
            sens_course = sens_course or f
            if f == sens_course:
                passages.append(t)
                if len(passages) > tours:
                    break
        if t - t_us >= 0.05 - 1e-9:
            t_us = t
            us = monde.ultrasons('car1')
        if t - t_scan >= 1 / 11 - 1e-9:
            t_scan = t
            a, d = monde.scan('car1')
            d = vers_scan_ros(d)
            front = float(np.min(d[np.abs(a) <= math.radians(15)]))
            m = np.abs(a) >= math.radians(160)
            rear = float(np.min(d[m]))
            if etat == 'RACING':
                dec = pilote.conduire(a, d, us_avant=us['avant'], us_gauche=us['gauche'],
                                      us_droite=us['droite'], us_arriere=us['arriere'],
                                      vitesse_mesuree=v.v, t=t)
                limites[dec.limite] = limites.get(dec.limite, 0) + 1
            elif etat == 'REVERSING':
                dec = pilote.se_degager(a, d, us_arriere=us['arriere'])
            else:
                dec = _D(0.0, 0.0)
            file_cmd.append((t + latence, (dec.vitesse, dec.braquage)))
        while file_cmd and file_cmd[0][0] <= t + 1e-9:
            cmd = file_cmd.pop(0)[1]
        if t - t_rm >= 0.1 - 1e-9:                       # race_manager
            t_rm = t
            fr, rr = min(front, us['avant']), min(rear, us['arriere'])
            if etat == 'WAITING' and t > 0.5:
                etat = 'RACING'
            elif etat == 'RACING':
                if fr < 0.25:
                    bloque_depuis = bloque_depuis if bloque_depuis is not None else t
                    if t - bloque_depuis > 1.0 and rr > 0.20:
                        etat, recul_depuis, bloque_depuis = 'REVERSING', t, None
                        n_recul += 1
                else:
                    bloque_depuis = None
            elif etat == 'REVERSING':
                if fr > 0.6 or t - recul_depuis > 2.0 or rr < 0.10:
                    etat = 'RACING'
                    pilote.fin_recul()
        if t - t_wd >= 0.02 - 1e-9:                      # safety_watchdog
            t_wd = t
            vc, bc = cmd
            if etat not in ('RACING', 'REVERSING'):
                vc, bc = 0.0, 0.0
            vc = max(-3.0, min(3.0, vc))
            bc = max(-0.35, min(0.35, bc))
            if vc > 0 and min(front, us['avant']) < 0.15:
                vc = 0.0
            if vc < 0 and min(rear, us['arriere']) < 0.10:
                vc = 0.0
            monde.commander('car1', vc, bc)
    temps = np.diff(passages).tolist()
    fini = len(temps) >= tours
    return {'circuit': circuit, 'total': passages[tours] if fini else None,
            'meilleur': min(temps) if temps else None, 'chocs': v.collisions,
            'reculs': n_recul, 'tours': len(temps), 'limites': limites,
            'chemin': chemin, 'carte': c}


def dessiner(resultats, fichier):
    """Trajectoires colorées par la vitesse (une figure par circuit) -> PNG."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(resultats), figsize=(6 * len(resultats), 6))
    for ax, r in zip(np.atleast_1d(axes), resultats):
        c = r['carte']
        ny, nx = c.grille_occ.shape
        x0, y0 = c.origine
        ax.imshow(c.grille_occ, origin='lower', cmap='Greys', alpha=0.6,
                  extent=(x0, x0 + nx * c.resolution, y0, y0 + ny * c.resolution))
        ch = np.array([(x, y, vv) for _, x, y, vv, _ in r['chemin']])
        if len(ch):
            s = ax.scatter(ch[:, 0], ch[:, 1], c=ch[:, 2], s=3, cmap='turbo', vmin=0, vmax=3)
            rec = np.array([(x, y) for _, x, y, _, e in r['chemin'] if e == 'REVERSING'])
            if len(rec):
                ax.plot(rec[:, 0], rec[:, 1], 'kx', ms=4, label='marche arrière')
                ax.legend(loc='upper right')
        tot = f"{r['total']:.2f} s" if r['total'] else 'abandon'
        ax.set_title(f"{r['circuit']} : {tot}, chocs {r['chocs']}, reculs {r['reculs']}")
        ax.set_aspect('equal')
    fig.colorbar(s, ax=axes, label='vitesse (m/s)', shrink=0.8)
    fig.savefig(fichier, dpi=110)
    print(f'figure : {fichier}')


def chrono(fabrique, circuits=CIRCUITS, sens='normal', latence=0.03, graine=0,
           afficher=True, duree_max=180.0, trace=False):
    score, res = 0.0, []
    for nom in circuits:
        r = course(nom, fabrique(), sens=sens, latence=latence, graine=graine,
                   duree_max=duree_max, trace=trace)
        score += r['total'] if r['total'] is not None else duree_max
        res.append(r)
        if afficher:
            tot = f"{r['total']:7.2f}" if r['total'] is not None else 'ABANDON'
            mei = f"{r['meilleur']:7.2f}" if r['meilleur'] else '      -'
            lim = ' '.join(f'{k}:{v}' for k, v in sorted(r['limites'].items()))
            print(f"{nom:28s} {tot} {mei} chocs {r['chocs']:2d} reculs {r['reculs']:2d}  "
                  f"[{lim}]")
    if afficher:
        print(f'SCORE : {score:.2f} s')
    return score, res


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', action='store_true', help='pilote de base fourni')
    ap.add_argument('--sens', default='normal', choices=['normal', 'inverse', 'deux'])
    ap.add_argument('--circuit', action='append', help='circuit (répétable)')
    ap.add_argument('--set', action='append', default=[], help='reglage=valeur')
    ap.add_argument('--latence', type=float, default=0.03)
    ap.add_argument('--graine', type=int, default=0)
    ap.add_argument('--yaml', default=YAML)
    ap.add_argument('--figure', help='PNG des trajectoires (ex. trajectoires.png)')
    a = ap.parse_args()
    p = lire_yaml(a.yaml)
    for kv in a.set:
        k, val = kv.split('=')
        p[k] = float(val)
    if a.base:
        def fabrique():
            return PiloteBase()
    else:
        def fabrique():
            return Conducteur(reglages_depuis(p))
    for s in (['normal', 'inverse'] if a.sens == 'deux' else [a.sens]):
        print(f'--- sens {s}')
        _, res = chrono(fabrique, a.circuit or CIRCUITS, sens=s, latence=a.latence,
                        graine=a.graine, trace=bool(a.figure))
        if a.figure:
            racine, ext = os.path.splitext(a.figure)
            dessiner(res, f'{racine}_{s}{ext or ".png"}')


if __name__ == '__main__':
    main()
