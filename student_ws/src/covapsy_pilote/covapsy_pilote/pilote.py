"""
=====================================================================================
  NŒUD ROS 2 « pilote » DE L'ÉQUIPE
=====================================================================================

Équipe : ........................   Membres : ......................................

Rôle : interface ROS 2 autour de l'algorithme de conduite (conduite.py, sans ROS).
Ce nœud ne fait que : lire les capteurs -> appeler Conducteur -> publier la commande.

        /scan        (LaserScan) ───┐
        /race/state  (RaceState) ───┤
        /ultrasons   (Ultrasons) ───┼──▶ [ pilote ] ──▶ /drive_raw (AckermannDriveStamped)
        /odom        (Odometry)  ───┤          ├─────▶ /pilote/angle_cible    (Float32)
        /course/statut (String)  ───┘          ├─────▶ /pilote/distance_libre (Float32)
                                               └─────▶ /pilote/marqueur       (Marker)
        client du service /perception/sens_circuit (asynchrone, toutes les 2 s)

  - Cadencé par le lidar : une commande publiée à CHAQUE scan (~11 Hz), ~1 ms de calcul.
  - Les réglages sont des paramètres ROS 2 (config/pilote.yaml), modifiables en marche :
        ros2 param set /pilote vitesse_max 2.5
    ils sont relus seulement quand ils changent (callback de paramètres), pas à chaque scan.
  - /drive_raw passe par safety_watchdog (sécurité) avant d'arriver à la voiture.

Conventions REP 103 : angle et braquage > 0 = GAUCHE ; vitesse > 0 = AVANT.
=====================================================================================
"""
import json
import math
import time

from ackermann_msgs.msg import AckermannDriveStamped
from covapsy_interfaces.msg import RaceState, Ultrasons
from covapsy_interfaces.srv import SensCircuit
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, String
from visualization_msgs.msg import Marker

from covapsy_pilote.conduite import Conducteur, Reglages, reglages_depuis
from covapsy_pilote.outils_scan import scan_vers_tableaux

# race/state est publié en « transient local » : le dernier état est rejoué à l'abonnement
QOS_ETAT = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                      durability=DurabilityPolicy.TRANSIENT_LOCAL)

DESCRIPTIONS = {
    'vitesse_max': 'm/s, vitesse maximale (bridée à 3 m/s par safety_watchdog)',
    'vitesse_min': "m/s, plancher tant qu'une trajectoire est libre",
    'deceleration': 'm/s², freinage prévu pour s\'arrêter avant un obstacle',
    'marge_arret': 'm, distance gardée au bout de la trajectoire libre',
    'acc_laterale': 'm/s², accélération latérale utilisée en virage (adhérence ~6)',
    'temps_reaction': 's, latence scan -> roues prise en compte au freinage',
    'portee': 'm, points du scan plus lointains ignorés',
    'n_courbures': 'nombre de courbures testées pour le 1er segment (impair)',
    'n_courbures_2': 'nombre de courbures testées pour le 2e segment',
    'segment_1': 'm, longueur du 1er segment de trajectoire',
    'longueur_utile': 'm, au-delà une trajectoire libre ne vaut pas mieux',
    'cap_max_deg': 'degrés, virage maximal d\'une trajectoire candidate (pas de demi-tour)',
    'marge_laterale': 'm, ajoutée à la demi-largeur de la voiture',
    'poids_avance': 'bonus pour un point d\'arrivée éloigné',
    'poids_douceur': 'pénalité de changement de courbure (trajectoire lisse)',
    'vitesse_recul': 'm/s, vitesse de marche arrière',
    'duree_manoeuvre': 's, marche arrière quand la voiture est bloquée',
}


class Pilote(Node):
    """Interface ROS 2 du pilote : capteurs -> Conducteur -> /drive_raw."""

    def __init__(self, nom='pilote'):
        super().__init__(nom)
        # 1. PARAMÈTRES : ceux de l'algorithme (Reglages) + le sens de circulation
        for cle, defaut in vars(Reglages()).items():
            self.declare_parameter(cle, defaut,
                                   ParameterDescriptor(description=DESCRIPTIONS.get(cle, ''),
                                                       dynamic_typing=True))
        self.declare_parameter('couleur_droite', 'vert', ParameterDescriptor(
            description='couleur de la bordure de DROITE dans le sens de course (vert|rouge)'))
        self.declare_parameter('verifier_sens', True, ParameterDescriptor(
            description='interroger perception/sens_circuit toutes les 2 s'))
        self.conducteur = Conducteur(self.lire_reglages())
        self.add_post_set_parameters_callback(self.on_parametres)

        # 2. ÉTAT
        self.etat = RaceState.WAITING
        self.us = Ultrasons(avant=math.inf, arriere=math.inf, gauche=math.inf,
                            droite=math.inf)
        self.vitesse_mesuree = 0.0

        # 3. ABONNEMENTS
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(RaceState, 'race/state', self.on_etat, QOS_ETAT)
        self.create_subscription(Ultrasons, 'ultrasons', self.on_ultrasons,
                                 qos_profile_sensor_data)
        self.create_subscription(Odometry, 'odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(String, '/course/statut', self.on_statut, 10)

        # 4. PUBLICATIONS
        self.pub_drive = self.create_publisher(AckermannDriveStamped, 'drive_raw', 10)
        self.pub_cible = self.create_publisher(Float32, 'pilote/angle_cible', 10)
        self.pub_libre = self.create_publisher(Float32, 'pilote/distance_libre', 10)
        self.pub_marqueur = self.create_publisher(Marker, 'pilote/marqueur', 10)

        # 5. SERVICE (client asynchrone : ne bloque jamais on_scan)
        self.client_sens = self.create_client(SensCircuit, 'perception/sens_circuit')
        self.create_timer(2.0, self.verifier_sens)

        self.get_logger().info('pilote prêt : en attente de /scan et de /race/state')

    # ---------------------------------------------------------------------------------
    # PARAMÈTRES
    # ---------------------------------------------------------------------------------
    def lire_reglages(self):
        return reglages_depuis({cle: self.get_parameter(cle).value
                                for cle in vars(Reglages())})

    def on_parametres(self, parametres):
        """Un « ros2 param set » : on reconstruit les réglages (pas de relecture par scan)."""
        self.conducteur.r = self.lire_reglages()
        for p in parametres:
            self.get_logger().info(f'paramètre {p.name} = {p.value}')

    # ---------------------------------------------------------------------------------
    # ENTRÉES
    # ---------------------------------------------------------------------------------
    def on_etat(self, msg: RaceState):
        if msg.state != self.etat:
            self.get_logger().info(f'état de course : {msg.state} ({msg.reason})')
        self.etat = msg.state

    def on_ultrasons(self, msg: Ultrasons):
        self.us = msg

    def on_odom(self, msg: Odometry):
        self.vitesse_mesuree = msg.twist.twist.linear.x

    def on_statut(self, msg: String):
        """Jour de course : la direction de course donne la couleur de la bordure droite."""
        try:
            couleur = json.loads(msg.data).get('couleur_droite')
        except (ValueError, AttributeError):
            return
        if couleur and couleur != self.get_parameter('couleur_droite').value:
            self.set_parameters([Parameter('couleur_droite', value=couleur)])

    def on_scan(self, msg: LaserScan):
        """À chaque scan : décider puis publier une commande (jamais de silence)."""
        t0 = time.perf_counter()
        angles, distances = scan_vers_tableaux(msg)
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        c, us = self.conducteur, self.us
        if self.etat == RaceState.RACING:
            dec = c.conduire(angles, distances, us.avant, us.gauche, us.droite, us.arriere,
                             self.vitesse_mesuree, t)
            self.publier_debogage(msg, dec)
        elif self.etat == RaceState.REVERSING:
            dec = c.se_degager(angles, distances, us.arriere)
        else:                                            # WAITING ou STOPPED
            dec = None

        cmd = AckermannDriveStamped()
        cmd.header.stamp = msg.header.stamp
        if dec is not None:
            cmd.drive.speed = float(dec.vitesse)
            cmd.drive.steering_angle = float(dec.braquage)
        self.pub_drive.publish(cmd)

        ms = (time.perf_counter() - t0) * 1e3
        self.get_logger().info(
            f'état {self.etat}  v {cmd.drive.speed:+.2f} m/s  braquage '
            f'{math.degrees(cmd.drive.steering_angle):+5.1f}°  '
            f'[{dec.limite if dec else "arrêt"}]  ({ms:.1f} ms)', throttle_duration_sec=1.0)

    # ---------------------------------------------------------------------------------
    # SENS DE CIRCULATION (service, asynchrone)
    # ---------------------------------------------------------------------------------
    def verifier_sens(self):
        if (not self.get_parameter('verifier_sens').value or self.etat != RaceState.RACING
                or not self.client_sens.service_is_ready()):
            return
        droite = self.get_parameter('couleur_droite').value
        gauche = 'rouge' if droite == 'vert' else 'vert'
        requete = SensCircuit.Request(couleur_droite=droite, couleur_gauche=gauche)
        self.client_sens.call_async(requete).add_done_callback(self.on_sens)

    def on_sens(self, futur):
        reponse = futur.result()
        if reponse is not None and reponse.success and reponse.sens < 0:
            self.get_logger().warning(f'CONTRESENS détecté : {reponse.message}')

    # ---------------------------------------------------------------------------------
    # DÉBOGAGE
    # ---------------------------------------------------------------------------------
    def publier_debogage(self, scan, dec):
        """Point visé (angle + flèche rviz2) et longueur libre de la trajectoire choisie."""
        self.pub_cible.publish(Float32(data=float(dec.angle_cible)))
        self.pub_libre.publish(Float32(data=float(dec.distance_libre)))
        longueur = float(min(dec.distance_libre, 3.0))
        m = Marker()
        m.header = scan.header                               # repère du lidar
        m.ns, m.id = 'pilote', 0
        m.type, m.action = Marker.ARROW, Marker.ADD
        m.points = [Point(), Point(x=longueur * math.cos(dec.angle_cible),
                                   y=longueur * math.sin(dec.angle_cible))]
        m.scale.x, m.scale.y, m.scale.z = 0.03, 0.08, 0.1
        m.color.g, m.color.b, m.color.a = 0.8, 0.2, 1.0
        m.lifetime.nanosec = 500_000_000
        self.pub_marqueur.publish(m)


def main(args=None, classe=Pilote):
    rclpy.init(args=args)
    noeud = classe()
    try:
        rclpy.spin(noeud)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            noeud.destroy_node()
            rclpy.try_shutdown()
        except (Exception, KeyboardInterrupt):           # noqa: B902
            pass
