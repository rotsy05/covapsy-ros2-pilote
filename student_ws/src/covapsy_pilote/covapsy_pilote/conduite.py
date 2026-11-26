"""
Algorithme de conduite de l'équipe, SANS ROS (NumPy pur) : testable hors ROS
(banc d'essai outils/banc_essai.py) et utilisé tel quel par le nœud pilote.

Principe : PLANIFICATION PAR ARCS DE CERCLE. À chaque scan (~11 Hz, ~1 ms de calcul) :

  1. POINTS       scan lidar -> points (x, y) autour du CENTRE de la voiture.
  2. CANDIDATS    une voiture Ackermann ne suit que des arcs de courbure
                  |k| <= tan(braquage max) / empattement (rayon mini 0,70 m). On teste
                  N courbures pour un 1er segment (commandé maintenant), puis M pour un
                  2e segment : « s'écarter d'abord, puis tourner serré » (épingles).
  3. COLLISION    longueur libre de chaque trajectoire = distance parcourue avant qu'un
                  point du scan n'entre dans le couloir balayé par la voiture. Une
                  trajectoire ne tourne pas de plus de ``cap_max`` : jamais de demi-tour.
  4. CHOIX        la plus longue (plafonnée), puis le point d'arrivée le plus loin,
                  puis la plus douce (peu de changement de braquage).
  5. VITESSE      v = min( vitesse max,
                           freinage avant la fin de la trajectoire libre : sqrt(2·a·L),
                           adhérence sur l'arc commandé : sqrt(a_lat / k1),
                           adhérence sur l'arc suivant, freinage compris : sqrt(a_lat/k2 + 2·a·s1) )

Symétrique gauche / droite, sans carte : fonctionne dans les deux sens et sur un circuit
inconnu. Les autres voitures sont des obstacles comme les autres (contourner ou suivre).
"""
from dataclasses import dataclass, fields
import math

import numpy as np

BRAQUAGE_MAX = 0.35          # rad, butée de la TT02 (et de safety_watchdog)
EMPATTEMENT = 0.257          # m
COURBURE_MAX = math.tan(BRAQUAGE_MAX) / EMPATTEMENT    # 1/m (rayon mini ≈ 0,70 m)
DEMI_LARGEUR = 0.095         # m (voiture de 0,19 m)
DEMI_LONGUEUR = 0.21         # m (voiture de 0,42 m), du centre au pare-chocs
LIDAR_X = 0.08               # m, lidar devant le centre de la voiture


@dataclass
class Reglages:
    """Réglages de l'algorithme (exposés en paramètres ROS 2 par le nœud pilote)."""

    vitesse_max: float = 3.0         # m/s (bridée à 3 m/s par safety_watchdog)
    vitesse_min: float = 0.5         # m/s, plancher tant qu'une trajectoire est libre
    deceleration: float = 5.0        # m/s², freinage prévu (voiture : 8 m/s²)
    marge_arret: float = 0.25        # m, gardée au bout de la trajectoire libre
    temps_reaction: float = 0.1      # s, latence scan -> roues prise en compte au freinage
    acc_laterale: float = 5.5        # m/s², adhérence utilisée (voiture : ~6 m/s²)
    portee: float = 6.0              # m, points du scan plus lointains ignorés
    n_courbures: float = 11          # courbures du 1er segment (impair : inclut tout droit)
    n_courbures_2: float = 5         # courbures du 2e segment
    segment_1: float = 0.5           # m, longueur du 1er segment
    longueur_utile: float = 2.5      # m, au-delà une trajectoire libre ne vaut pas mieux
    cap_max_deg: float = 100.0       # degrés, virage maximal d'une trajectoire candidate
    marge_laterale: float = 0.06     # m, ajoutée à la demi-largeur de la voiture
    poids_avance: float = 0.3        # bonus pour un point d'arrivée éloigné
    poids_douceur: float = 0.05      # pénalité de changement de courbure
    vitesse_recul: float = 0.8       # m/s, marche arrière
    duree_manoeuvre: float = 0.8     # s, marche arrière quand la voiture est bloquée


@dataclass
class Decision:
    vitesse: float
    braquage: float
    angle_cible: float = 0.0         # direction du point visé (rad), pour le débogage
    distance_libre: float = 0.0      # m, longueur libre de la trajectoire choisie
    limite: str = ''                 # contrainte qui fixe la vitesse (débogage)


def reglages_depuis(dico):
    """Reglages à partir d'un dict (paramètres ROS 2, YAML) ; clés inconnues ignorées."""
    noms = {f.name for f in fields(Reglages)}
    return Reglages(**{k: float(v) for k, v in dico.items() if k in noms})


def longueur_libre(px, py, k, marge, s_max, s0=0.0):
    """Longueur (m) parcourue sur l'arc de courbure ``k`` avant de toucher un point.

    Arc partant de l'origine, cap +x ; ``px``, ``py`` [..., N] ; ``k`` [...]. Un point
    bloque l'arc s'il en est à moins de la demi-largeur + une marge PROGRESSIVE : presque
    nulle le long de la carrosserie, pleine 0,4 m plus loin (``s0`` : longueur déjà
    parcourue avant cet arc). Une voiture qui frôle un mur peut ainsi s'en écarter.
    Résultat : abscisse du 1er point bloquant moins le porte-à-faux avant, <= ``s_max``.
    """
    k = np.asarray(k, dtype=float)[..., None]
    droit = np.abs(k) < 1e-4
    r = 1.0 / np.where(droit, 1e-4, k)                     # rayon signé (> 0 : gauche)
    theta = np.arctan2(py - r, px)                         # position autour du centre (0, r)
    phi = np.where(r > 0, theta + math.pi / 2, math.pi / 2 - theta) % (2 * math.pi)
    s = np.where(droit, px, np.abs(r) * phi)
    ecart = np.where(droit, np.abs(py), np.abs(np.hypot(px, py - r) - np.abs(r)))
    demi = DEMI_LARGEUR + 0.01 + (marge - 0.01) * np.clip((s + s0 - DEMI_LONGUEUR) / 0.4, 0, 1)
    s_bloc = np.where((ecart < demi) & (s > 0.0), s, np.inf).min(axis=-1)
    return np.minimum(s_bloc - DEMI_LONGUEUR, s_max)


def pose_sur_arc(k, s):
    """Pose (x, y, cap) après une longueur ``s`` sur l'arc de courbure ``k`` (tableaux)."""
    k = np.asarray(k, dtype=float)
    petit = np.abs(k) < 1e-6
    kk = np.where(petit, 1.0, k)
    x = np.where(petit, s, np.sin(k * s) / kk)
    y = np.where(petit, 0.0, (1.0 - np.cos(k * s)) / kk)
    return x, y, k * s


class Conducteur:
    """Décide (vitesse, braquage) à partir d'un scan ; garde une petite mémoire."""

    def __init__(self, reglages=None):
        self.r = reglages or Reglages()
        self.k_prec = 0.0            # courbure commandée au scan précédent
        self.sens_voulu = 1.0        # +1 : dernier virage franc voulu à gauche, -1 : droite
        self.t_bloque = None         # depuis quand la voiture est bloquée
        self.t_manoeuvre = None      # début de la marche arrière en cours
        self.v_prec = 0.0            # dernière vitesse commandée

    def points(self, angles, distances):
        """Scan -> points (x, y) autour du centre de la voiture (les proches seulement).

        Sous 10 cm le lidar répond « inf » (converti en 12 m) : un tel rayon entre deux
        voisins proches est en fait un mur collé à la voiture (9 cm).
        """
        d = distances.copy()
        colle = (d >= 11.9) & ((np.roll(d, 1) < 0.3) | (np.roll(d, -1) < 0.3))
        d[colle] = 0.09
        m = d < self.r.portee
        return d[m] * np.cos(angles[m]) + LIDAR_X, d[m] * np.sin(angles[m])

    # ---------------------------------------------------------------------------------
    def conduire(self, angles, distances, us_avant=math.inf, us_gauche=math.inf,
                 us_droite=math.inf, us_arriere=math.inf, vitesse_mesuree=0.0, t=0.0):
        """Commande en état RACING. angles croissants (rad, 0 = devant, > 0 = gauche)."""
        r = self.r
        dec = self.planifier(angles, distances, us_avant, us_gauche, us_droite)
        # BLOQUÉ (aucune trajectoire libre, ou on avance sans avancer : contre un mur) depuis
        # 0,3 s -> petite marche arrière, roues braquées à l'opposé du virage voulu (le nez
        # pivote vers lui), sans attendre race_manager (blocage 1 s + recul 2 s).
        if self.t_manoeuvre is not None:
            if t - self.t_manoeuvre < r.duree_manoeuvre:
                return self.reculer(angles, distances, us_arriere)
            self.t_manoeuvre = self.t_bloque = None
        bloque = dec.distance_libre < 0.08 and abs(vitesse_mesuree) < 0.15
        cale = self.v_prec > 0.3 and vitesse_mesuree < 0.25 * self.v_prec
        if bloque or cale:
            self.t_bloque = t if self.t_bloque is None else self.t_bloque
            if t - self.t_bloque >= (0.3 if bloque else 0.6):
                self.t_manoeuvre = t
        else:
            self.t_bloque = None
        self.v_prec = dec.vitesse
        return dec

    def planifier(self, angles, distances, us_avant=math.inf, us_gauche=math.inf,
                  us_droite=math.inf):
        """Choix de la trajectoire (2 arcs) et de la vitesse."""
        r = self.r
        px, py = self.points(angles, distances)
        for dist, x, y in ((us_avant, DEMI_LONGUEUR + us_avant, 0.0),     # ultrasons :
                           (us_gauche, 0.0, DEMI_LARGEUR + us_gauche),     # redondance
                           (us_droite, 0.0, -DEMI_LARGEUR - us_droite)):   # tout près
            if math.isfinite(dist):
                px, py = np.append(px, x), np.append(py, y)
        cap_max = math.radians(r.cap_max_deg)
        k1 = np.linspace(-COURBURE_MAX, COURBURE_MAX, max(int(r.n_courbures) | 1, 3))
        k2 = np.linspace(-COURBURE_MAX, COURBURE_MAX, max(int(r.n_courbures_2) | 1, 1))

        # 1er segment (jamais plus de cap_max de virage)
        s_max1 = np.minimum(r.portee, cap_max / np.maximum(np.abs(k1), 1e-6))
        L1 = longueur_libre(px, py, k1, r.marge_laterale, s_max1)
        s1 = np.clip(L1, 0.0, r.segment_1)
        # 2e segment, depuis la fin du 1er (points ramenés dans le repère de cette pose)
        xe, ye, he = (v[:, None] for v in pose_sur_arc(k1, s1))
        c, s = np.cos(he), np.sin(he)
        qx = c * (px - xe) + s * (py - ye)                                # [n1, N]
        qy = -s * (px - xe) + c * (py - ye)
        reste = (cap_max - np.sign(k2) * he) / np.maximum(np.abs(k2), 1e-6)   # [n1, n2]
        L2 = longueur_libre(qx[:, None, :], qy[:, None, :], k2[None, :], r.marge_laterale,
                            np.clip(reste, 0.0, r.portee), s0=s1[:, None, None])
        total = np.where((L1 >= r.segment_1)[:, None], s1[:, None] + np.maximum(L2, 0.0),
                         L1[:, None])

        # choix : longueur utile, puis avance (point d'arrivée), puis douceur
        utile = np.minimum(total, r.longueur_utile)
        x2, y2, _ = pose_sur_arc(k2[None, :], np.clip(utile - s1[:, None], 0.0, None))
        fx, fy = xe + c * x2 - s * y2, ye + s * x2 + c * y2
        score = (utile + r.poids_avance * np.hypot(fx, fy)
                 - r.poids_douceur * np.abs(k1 - self.k_prec)[:, None])
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        kc, kn, libre = float(k1[i]), float(k2[j]), float(total[i, j])
        self.k_prec = kc
        if abs(kc) > 0.3 * COURBURE_MAX:
            self.sens_voulu = math.copysign(1.0, kc)

        # vitesse : la contrainte la plus sévère l'emporte
        limites = {
            'max': r.vitesse_max,
            # distance d'arrêt = v·tau (temps de réaction) + v²/2a  <=  libre - marge
            'freinage': r.deceleration * (math.sqrt(
                r.temps_reaction ** 2 + 2.0 * max(libre - r.marge_arret, 0.0) / r.deceleration)
                - r.temps_reaction),
            'adherence': math.sqrt(r.acc_laterale / max(abs(kc), 1e-3)),
            'virage': math.sqrt(r.acc_laterale / max(abs(kn), 1e-3)
                                + 2.0 * r.deceleration * float(s1[i])),
        }
        limite = min(limites, key=limites.get)
        vitesse = max(limites[limite], r.vitesse_min) if libre >= 0.08 else limites[limite]
        return Decision(vitesse, math.atan(kc * EMPATTEMENT),
                        math.atan2(float(fy[i, j]), float(fx[i, j])), libre, limite)

    # ---------------------------------------------------------------------------------
    def reculer(self, angles, distances, us_arriere=math.inf):
        """Marche arrière, le nez pivotant vers le dernier virage voulu.

        En marche arrière, roues à DROITE = le nez pivote vers la GAUCHE. Utilisée par la
        manœuvre de dégagement et en état REVERSING (décidé par race_manager).
        """
        arriere = min(float(np.min(distances[np.abs(angles) >= math.radians(160)])),
                      us_arriere)
        self.k_prec, self.v_prec = 0.0, 0.0
        v = -self.r.vitesse_recul if arriere > 0.12 else 0.0   # watchdog : arrêt à 0,10 m
        return Decision(v, -self.sens_voulu * BRAQUAGE_MAX, limite='recul')

    def se_degager(self, angles, distances, us_arriere=math.inf):
        self.t_bloque = self.t_manoeuvre = None
        return self.reculer(angles, distances, us_arriere)

    def fin_recul(self):
        pass
