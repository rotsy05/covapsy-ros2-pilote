"""
=====================================================================================
  NŒUD ROS 2 « pilote » DE L'ÉQUIPE — LE FICHIER QUE VOUS DÉVELOPPEZ
=====================================================================================

Équipe : ........................   Membres : ......................................

Ce nœud conduit la voiture. Il fonctionne déjà : il suit la piste à VITESSE CONSTANTE
(il ralentit seulement si quelque chose est tout près, droit devant : anti-collision).
Objectifs de la semaine : comprendre et pratiquer ROS 2 sur ce nœud, puis le rendre le
plus RAPIDE possible pour gagner la course (covapsy chrono, covapsy duel).

        /scan (LaserScan) ──────┐
        /race/state (RaceState) ┼──▶ [ pilote ] ──▶ /drive_raw (AckermannDriveStamped)
        /ultrasons (Ultrasons) ─┘          ├──────▶ /pilote/angle_cible (Float32, débogage)
                                           └──────▶ /pilote/marqueur (Marker, rviz2)

  Voir la direction visée : flèche dans la fenêtre « covapsy sim », courbe avec
  « ros2 run rqt_plot rqt_plot /pilote/angle_cible/data », flèche 3D dans rviz2
  (Add -> Marker, topic /pilote/marqueur).

  /drive_raw passe ensuite par safety_watchdog (sécurité) avant d'arriver à la voiture.
  Hors état RACING / REVERSING, la voiture reste immobile quoi que publie ce nœud.

Réglages = PARAMÈTRES ROS 2 (fichier config/pilote.yaml), modifiables EN MARCHE :
    ros2 param list /pilote
    ros2 param set /pilote vitesse 1.5

Conventions REP 103 : angle et braquage > 0 = GAUCHE ; vitesse > 0 = AVANT.
Limites : braquage 0,35 rad, vitesse 3 m/s (au-delà, saturé par la sécurité).
Pistes d'amélioration : repères « AMÉLIORATION », README (§8, le défi vitesse).
=====================================================================================
"""
import json
import math

from ackermann_msgs.msg import AckermannDriveStamped
from covapsy_interfaces.msg import RaceState, Ultrasons
from covapsy_interfaces.srv import SensCircuit
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, String
from visualization_msgs.msg import Marker

from covapsy_pilote.outils_scan import scan_vers_tableaux

BRAQUAGE_MAX = 0.35          # rad (≈ 20°), butée mécanique de la TT02
EMPATTEMENT = 0.257          # m
COURBURE_MAX = math.tan(BRAQUAGE_MAX) / EMPATTEMENT
DEMI_LARGEUR = 0.095
DEMI_LONGUEUR = 0.21
LIDAR_X = 0.08

# race/state est publié en « transient local » : le dernier état est rejoué à l'abonnement
QOS_ETAT = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)

# Paramètres ROS 2 : nom -> (valeur par défaut, description)
PARAMETRES = {
    'vitesse_max': 2.967,
    'vitesse_min': 0.8,
    'deceleration': 4.72,
    'marge_arret': 0.282,
    'temps_reaction': 0.121,
    'acc_laterale': 5.825,
    'portee': 6.0,
    'n_courbures': 11,
    'n_courbures_2': 5,
    'segment_1': 0.8,
    'longueur_utile': 2.751,
    'cap_max_deg': 140.0,
    'marge_laterale': 0.06,
    'poids_avance': 0.522,
    'poids_douceur': 0.051,
    'vitesse_recul': 0.8,
    'duree_manoeuvre': 0.8,
    'couleur_droite': 'vert',
}


def longueur_libre(px, py, k, marge, s_max, s0=0.0):
    k = np.asarray(k, dtype=float)[..., None]
    droit = np.abs(k) < 1e-4
    r = 1.0 / np.where(droit, 1e-4, k)
    theta = np.arctan2(py - r, px)
    phi = np.where(r > 0, theta + math.pi / 2, math.pi / 2 - theta) % (2 * math.pi)
    s = np.where(droit, px, np.abs(r) * phi)
    ecart = np.where(droit, np.abs(py), np.abs(np.hypot(px, py - r) - np.abs(r)))
    demi = DEMI_LARGEUR + 0.01 + (marge - 0.01) * np.clip((s + s0 - DEMI_LONGUEUR) / 0.4, 0, 1)
    s_bloc = np.where((ecart < demi) & (s > 0.0), s, np.inf).min(axis=-1)
    return np.minimum(s_bloc - DEMI_LONGUEUR, s_max)


def pose_sur_arc(k, s):
    k = np.asarray(k, dtype=float)
    petit = np.abs(k) < 1e-6
    kk = np.where(petit, 1.0, k)
    x = np.where(petit, s, np.sin(k * s) / kk)
    y = np.where(petit, 0.0, (1.0 - np.cos(k * s)) / kk)
    return x, y, k * s


class Pilote(Node):
    """Pilote de base : viser la direction la plus dégagée, à vitesse constante."""

    def __init__(self, nom='pilote'):
        super().__init__(nom)
        # 1. PARAMÈTRES (lus à chaque scan : un « ros2 param set » agit immédiatement ;
        #    « ros2 param describe /pilote vitesse » affiche la description)
        for cle, defaut in PARAMETRES.items():
            self.declare_parameter(cle, defaut)
        self.lire_parametres()
        self.add_post_set_parameters_callback(lambda _: self.lire_parametres())

        # 2. ÉTAT INTERNE (mémoire entre deux appels)
        self.etat = RaceState.WAITING
        self.us = Ultrasons(avant=math.inf, arriere=math.inf, gauche=math.inf,
                            droite=math.inf)   # dernières distances ultrasons (m)
        self.vitesse_mesuree = 0.0
        self.k_prec = 0.0
        self.sens_voulu = 1.0
        self.v_prec = 0.0
        self.t_bloque = None
        self.t_manoeuvre = None

        # 3. ABONNEMENTS (entrées)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(RaceState, 'race/state', self.on_etat, QOS_ETAT)
        self.create_subscription(Ultrasons, 'ultrasons', self.on_ultrasons,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, 'odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(String, '/course/statut', self.on_statut, 10)

        # 4. PUBLICATIONS (sorties)
        self.pub_drive = self.create_publisher(AckermannDriveStamped, 'drive_raw', 10)
        self.pub_cible = self.create_publisher(Float32, 'pilote/angle_cible', 10)
        self.pub_marqueur = self.create_publisher(Marker, 'pilote/marqueur', 10)

        self.client_sens = self.create_client(SensCircuit, 'perception/sens_circuit')
        self.create_timer(2.0, self.verifier_sens)

        self.get_logger().info('pilote prêt : en attente de /scan et de /race/state')

    def lire_parametres(self):
        self.p = {cle: self.get_parameter(cle).value for cle in PARAMETRES}

    # ---------------------------------------------------------------------------------
    # CALLBACKS
    # ---------------------------------------------------------------------------------
    def on_etat(self, msg):
        if msg.state != self.etat:
            self.get_logger().info(f'état de course : {msg.state} ({msg.reason})')
        self.etat = msg.state

    def on_ultrasons(self, msg):
        """Les 4 ultrasons (avant, arriere, gauche, droite) en m ; inf = rien à moins de 2 m."""
        self.us = msg

    def on_odom(self, msg):
        self.vitesse_mesuree = msg.twist.twist.linear.x

    def on_statut(self, msg):
        try:
            couleur = json.loads(msg.data).get('couleur_droite')
        except (ValueError, AttributeError):
            return
        if couleur:
            self.p['couleur_droite'] = couleur

    def on_scan(self, msg):
        """Appelé à chaque tour du lidar (~10 Hz) : décider puis publier une commande."""
        angles, distances = scan_vers_tableaux(msg)
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        vitesse, braquage = 0.0, 0.0
        if self.etat == RaceState.RACING:
            vitesse, braquage = self.conduire(angles, distances, t)
            self.publier_cible(msg.header)
        elif self.etat == RaceState.REVERSING:
            self.t_bloque = self.t_manoeuvre = None
            vitesse, braquage = self.reculer(angles, distances)

        cmd = AckermannDriveStamped()
        cmd.header.stamp = msg.header.stamp
        cmd.drive.speed = float(vitesse)
        cmd.drive.steering_angle = float(braquage)
        self.pub_drive.publish(cmd)
        self.get_logger().info(
            f'état {self.etat}  v {vitesse:+.2f} m/s  braquage {math.degrees(braquage):+5.1f}°',
            throttle_duration_sec=1.0)

    def conduire(self, angles, distances, t):
        vitesse, braquage, libre = self.planifier(angles, distances)

        if self.t_manoeuvre is not None:
            if t - self.t_manoeuvre < self.p['duree_manoeuvre']:
                return self.reculer(angles, distances)
            self.t_manoeuvre = self.t_bloque = None

        bloque = libre < 0.08 and abs(self.vitesse_mesuree) < 0.15
        cale = self.v_prec > 0.3 and self.vitesse_mesuree < 0.25 * self.v_prec
        if bloque or cale:
            if self.t_bloque is None:
                self.t_bloque = t
            if t - self.t_bloque >= (0.3 if bloque else 0.6):
                self.t_manoeuvre = t
        else:
            self.t_bloque = None
        self.v_prec = vitesse
        return vitesse, braquage

    # ---------------------------------------------------------------------------------
    # DIRECTION
    # ---------------------------------------------------------------------------------
    def points(self, angles, distances):
        d = distances.copy()
        colle = (d >= 11.9) & ((np.roll(d, 1) < 0.3) | (np.roll(d, -1) < 0.3))
        d[colle] = 0.09
        m = d < self.p['portee']
        px = d[m] * np.cos(angles[m]) + LIDAR_X
        py = d[m] * np.sin(angles[m])

        us = self.us
        ultrasons = [(us.avant, DEMI_LONGUEUR + us.avant, 0.0),
                     (us.gauche, 0.0, DEMI_LARGEUR + us.gauche),
                     (us.droite, 0.0, -DEMI_LARGEUR - us.droite)]
        for mesure, x, y in ultrasons:
            if math.isfinite(mesure):
                px, py = np.append(px, x), np.append(py, y)
        return px, py

    # ---------------------------------------------------------------------------------
    # VITESSE
    # ---------------------------------------------------------------------------------
    def planifier(self, angles, distances):
        p = self.p
        px, py = self.points(angles, distances)
        cap_max = math.radians(p['cap_max_deg'])
        k1 = np.linspace(-COURBURE_MAX, COURBURE_MAX, int(p['n_courbures']))
        k2 = np.linspace(-COURBURE_MAX, COURBURE_MAX, int(p['n_courbures_2']))

        s_max1 = np.minimum(p['portee'], cap_max / np.maximum(np.abs(k1), 1e-6))
        L1 = longueur_libre(px, py, k1, p['marge_laterale'], s_max1)
        s1 = np.clip(L1, 0.0, p['segment_1'])

        xe, ye, he = pose_sur_arc(k1, s1)
        xe, ye, he = xe[:, None], ye[:, None], he[:, None]
        c, s = np.cos(he), np.sin(he)
        qx = c * (px - xe) + s * (py - ye)
        qy = -s * (px - xe) + c * (py - ye)
        reste = (cap_max - np.sign(k2) * he) / np.maximum(np.abs(k2), 1e-6)
        L2 = longueur_libre(qx[:, None, :], qy[:, None, :], k2[None, :], p['marge_laterale'],
                            np.clip(reste, 0.0, p['portee']), s0=s1[:, None, None])
        total = np.where((L1 >= p['segment_1'])[:, None], s1[:, None] + np.maximum(L2, 0.0),
                         L1[:, None])

        utile = np.minimum(total, p['longueur_utile'])
        x2, y2, _ = pose_sur_arc(k2[None, :], np.clip(utile - s1[:, None], 0.0, None))
        fx, fy = xe + c * x2 - s * y2, ye + s * x2 + c * y2
        score = (utile + p['poids_avance'] * np.hypot(fx, fy)
                 - p['poids_douceur'] * np.abs(k1 - self.k_prec)[:, None])
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        kc, kn, libre = float(k1[i]), float(k2[j]), float(total[i, j])
        self.k_prec = kc
        if abs(kc) > 0.3 * COURBURE_MAX:
            self.sens_voulu = math.copysign(1.0, kc)

        a, tau = p['deceleration'], p['temps_reaction']
        freinage = a * (math.sqrt(tau ** 2 + 2.0 * max(libre - p['marge_arret'], 0.0) / a) - tau)
        adherence = math.sqrt(p['acc_laterale'] / max(abs(kc), 1e-3))
        virage = math.sqrt(p['acc_laterale'] / max(abs(kn), 1e-3) + 2.0 * a * float(s1[i]))
        vitesse = min(p['vitesse_max'], freinage, adherence, virage)
        if libre >= 0.08:
            vitesse = max(vitesse, p['vitesse_min'])

        self.cible = (math.atan2(float(fy[i, j]), float(fx[i, j])), libre)
        return vitesse, math.atan(kc * EMPATTEMENT), libre

    # ---------------------------------------------------------------------------------
    # MARCHE ARRIÈRE (race_manager a détecté un blocage : état REVERSING)
    # ---------------------------------------------------------------------------------
    def reculer(self, angles, distances):
        derriere = np.abs(angles) >= math.radians(160)
        arriere = min(float(np.min(distances[derriere])), self.us.arriere)
        self.k_prec, self.v_prec = 0.0, 0.0
        vitesse = -self.p['vitesse_recul'] if arriere > 0.12 else 0.0
        return vitesse, -self.sens_voulu * BRAQUAGE_MAX

    def verifier_sens(self):
        if self.etat != RaceState.RACING or not self.client_sens.service_is_ready():
            return
        droite = self.p['couleur_droite']
        gauche = 'rouge' if droite == 'vert' else 'vert'
        requete = SensCircuit.Request(couleur_droite=droite, couleur_gauche=gauche)
        self.client_sens.call_async(requete).add_done_callback(self.on_sens)

    def on_sens(self, futur):
        reponse = futur.result()
        if reponse is not None and reponse.success and reponse.sens < 0:
            self.get_logger().warning(f'contresens : {reponse.message}')

    # ---------------------------------------------------------------------------------
    # DÉBOGAGE : rendre visible ce que le nœud a décidé
    # ---------------------------------------------------------------------------------
    def publier_cible(self, entete):
        angle, libre = self.cible
        self.pub_cible.publish(Float32(data=float(angle)))
        longueur = min(libre, 3.0)
        m = Marker()
        m.header = entete
        m.ns, m.id = 'pilote', 0
        m.type, m.action = Marker.ARROW, Marker.ADD
        m.points = [Point(), Point(x=longueur * math.cos(angle), y=longueur * math.sin(angle))]
        m.scale.x, m.scale.y, m.scale.z = 0.03, 0.08, 0.1
        m.color.g, m.color.a = 0.8, 1.0
        m.lifetime.nanosec = 500_000_000
        self.pub_marqueur.publish(m)


def main(args=None):
    rclpy.init(args=args)
    noeud = Pilote()
    try:
        rclpy.spin(noeud)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        noeud.destroy_node()
        rclpy.try_shutdown()
