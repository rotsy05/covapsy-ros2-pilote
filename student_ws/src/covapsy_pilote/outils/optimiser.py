"""
Réglage AUTOMATIQUE des paramètres du pilote sur le banc d'essai (hors ROS).

Stratégie d'évolution simple (1 + lambda) : à chaque génération, on perturbe le meilleur
jeu de réglages connu (lambda variantes évaluées en parallèle) et on garde la meilleure
variante si elle fait mieux. Le coût évalué est volontairement EXIGEANT, pour un pilote
« rapide ET fiable » :

    coût = somme des temps (3 circuits du chrono, dans les DEUX sens)
           + PENALITE_CHOC par choc + abandon compté 180 s,
    avec une latence normale (45 ms) et forte (100 ms), plusieurs graines de bruit lidar.

    python3 outils/optimiser.py --generations 30
    python3 outils/optimiser.py --generations 30 --ecrire     # met à jour config/pilote.yaml

Les meilleurs réglages sont affichés (et écrits dans pilote.yaml avec --ecrire). Toujours
vérifier ensuite avec « covapsy chrono » dans le conteneur : c'est la mesure officielle.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import random
import re
import sys

ICI = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ICI)

import banc_essai as banc                                        # noqa: E402
from covapsy_pilote.conduite import Conducteur, reglages_depuis  # noqa: E402

PENALITE_CHOC = 3.0     # s par choc
# nom : (min, max) des réglages explorés
ESPACE = {
    'vitesse_min': (0.3, 1.2),
    'segment_1': (0.25, 0.9),
    'longueur_utile': (1.2, 4.0),
    'marge_laterale': (0.02, 0.14),
    'poids_avance': (0.0, 1.0),
    'poids_douceur': (0.0, 0.6),
    'deceleration': (3.0, 8.0),
    'marge_arret': (0.05, 0.6),
    'acc_laterale': (4.0, 7.0),
    'temps_reaction': (0.0, 0.25),
    'vitesse_max': (2.2, 3.0),
}
# (sens, latence simulée en s, graine du bruit lidar) : latence normale ET forte
# (~100 ms : chrono x4 sur un PC lent ou émulé, réseau le jour de la course)
CONDITIONS = [('normal', 0.045, 0), ('inverse', 0.045, 1), ('normal', 0.1, 2),
              ('inverse', 0.1, 3)]


def evaluer(reglages, conditions=CONDITIONS):
    cout, detail = 0.0, []
    reglages = {**banc.lire_yaml(), **reglages}       # autres réglages : ceux du YAML
    for sens, latence, graine in conditions:
        for nom in banc.CIRCUITS:
            r = banc.course(nom, Conducteur(reglages_depuis(reglages)), sens=sens,
                            latence=latence, graine=graine)
            t = r['total'] if r['total'] is not None else 180.0
            cout += t + PENALITE_CHOC * r['chocs']
            detail.append((sens, latence, nom, round(t, 2), r['chocs'], r['reculs']))
    return cout / len(conditions), detail


def muter(p, force):
    q = dict(p)
    for k in random.sample(list(ESPACE), k=random.randint(1, 3)):
        lo, hi = ESPACE[k]
        q[k] = round(min(hi, max(lo, q[k] + random.gauss(0, force * (hi - lo)))), 3)
    return q


def ecrire_yaml(p, chemin=banc.YAML):
    with open(chemin) as f:
        texte = f.read()
    for k, v in p.items():
        texte, n = re.subn(rf'^(\s+{k}:\s*)[-0-9.eE+]+', rf'\g<1>{v}', texte, flags=re.M)
        if n == 0:
            print(f'(clé {k} absente de {chemin} : non écrite)')
    with open(chemin, 'w') as f:
        f.write(texte)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--generations', type=int, default=20)
    ap.add_argument('--variantes', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--force', type=float, default=0.15, help='amplitude des mutations')
    ap.add_argument('--graine', type=int, default=0)
    ap.add_argument('--ecrire', action='store_true', help='écrire le meilleur dans pilote.yaml')
    a = ap.parse_args()
    random.seed(a.graine)
    yaml_p = banc.lire_yaml()
    meilleur = {k: float(yaml_p.get(k, getattr(reglages_depuis({}), k))) for k in ESPACE}
    with ProcessPoolExecutor(a.variantes) as pool:
        cout, detail = pool.submit(evaluer, meilleur).result()
        print(f'départ : {cout:.2f}')
        for g in range(a.generations):
            force = a.force * (1.0 - 0.7 * g / max(a.generations - 1, 1))
            variantes = [muter(meilleur, force) for _ in range(a.variantes)]
            for v, (c, d) in zip(variantes, pool.map(evaluer, variantes)):
                if c < cout:
                    meilleur, cout, detail = v, c, d
            print(f'génération {g + 1:3d} : meilleur {cout:.2f}', flush=True)
    print('\nmeilleurs réglages :')
    print(json.dumps(meilleur, indent=2))
    for ligne in detail:
        print(ligne)
    if a.ecrire:
        ecrire_yaml(meilleur)
        print(f'écrit dans {banc.YAML}')


if __name__ == '__main__':
    main()
