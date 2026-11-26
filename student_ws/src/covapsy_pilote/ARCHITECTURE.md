# Notre pilote CoVAPSy : architecture et choix

## En une phrase

À chaque scan lidar, le pilote teste **55 trajectoires en arcs de cercle** que la voiture peut réellement suivre. Il choisit la plus longue trajectoire libre et roule à la plus grande vitesse qui permet encore de **freiner** avant la fin de cette trajectoire et de **tenir le virage** sans glisser. Calcul : environ 1 ms par scan.

## Architecture ROS 2

Un seul nœud, `pilote`, dans le paquet `covapsy_pilote`. Nous n'avons pas ajouté de nœud : un nœud de perception séparé ajouterait une latence et des messages sans rien apporter à un calcul d'environ 1 ms.

```mermaid
flowchart LR
    SIM["simulateur"] -- "/scan 11 Hz" --> P
    SIM -- "/ultrasons 20 Hz" --> P
    SIM -- "/odom 50 Hz" --> P
    RM["race_manager"] -- "/race/state" --> P
    DC["direction de course"] -- "/course/statut" --> P
    P["<b>pilote</b><br/>pilote.py (ROS 2)<br/>conduite.py (algorithme)"] -- "/drive_raw" --> SW["safety_watchdog"]
    P -. "service asynchrone<br/>/perception/sens_circuit" .-> SIM
    P -- "/pilote/angle_cible<br/>/pilote/distance_libre<br/>/pilote/marqueur" --> DBG["rqt_plot, rviz2"]
    SW -- "/drive" --> SIM
```

| Fichier | Rôle |
| --- | --- |
| `covapsy_pilote/pilote.py` | **interface ROS 2** : paramètres, abonnements, publications, client de service. Pas d'algorithme. |
| `covapsy_pilote/conduite.py` | **algorithme**, en NumPy pur, sans ROS : testable et réglable hors ROS. |
| `config/pilote.yaml` | les réglages (paramètres ROS 2), modifiables en marche avec `ros2 param set`. |
| `outils/banc_essai.py` | banc d'essai hors ROS : rejoue `covapsy chrono` en quelques secondes, et trace les trajectoires. |
| `outils/optimiser.py` | réglage automatique des paramètres sur le banc d'essai. |

Choix ROS 2 notables :

- **Cadencé par le lidar** : une commande `/drive_raw` à chaque `/scan`. Le nœud ne se tait jamais, ce qui évite l'arrêt par `safety_watchdog`.
- **QoS** : capteurs en `sensor_data` (best effort : on veut la mesure la plus récente, pas une file d'attente) et `/race/state` en *transient local*, pour recevoir l'état courant même en démarrant après `race_manager`.
- **Paramètres** : déclarés avec description (`ros2 param describe`). Un *callback* de paramètres reconstruit les réglages **seulement quand ils changent**, au lieu de les relire à chaque scan.
- **Service asynchrone** `perception/sens_circuit` toutes les 2 s (`call_async`, jamais d'appel bloquant dans un callback) : alerte en cas de contresens. La couleur de la bordure droite est mise à jour depuis `/course/statut` le jour de la course.
- **Namespaces** : la clé `/**/pilote` du YAML s'applique au nœud dans tous les namespaces (`/car1/pilote` en duel).
- **Débogage** : `/pilote/angle_cible` et `/pilote/distance_libre` pour `rqt_plot`, et `/pilote/marqueur` pour rviz2.

## L'algorithme (conduite.py)

1. **Points** : le scan est converti en points (x, y) autour du centre de la voiture. Sous 10 cm, le lidar répond « inf », converti en 12 m. Un tel rayon entouré de rayons très proches est donc corrigé : c'est un mur collé à la voiture.
2. **Trajectoires candidates** : la voiture (Ackermann, empattement 0,257 m, braquage 0,35 rad) ne peut suivre que des arcs de rayon ≥ 0,70 m. On teste **11 courbures** pour un premier segment de 0,8 m (celui qu'on commande), puis **5 courbures** pour un second segment. Deux segments suffisent pour « s'écarter puis tourner serré » dans les épingles.
3. **Collision** : pour chaque trajectoire, on calcule la longueur parcourue avant qu'un point du scan n'entre dans le couloir balayé par la voiture. La marge est progressive : presque nulle le long de la carrosserie, de quelques centimètres plus loin. Les ultrasons sont ajoutés comme points (redondance à très courte distance).
4. **Choix** : la plus longue trajectoire libre, puis celle qui arrive le plus loin, puis la plus douce. **Aucune trajectoire ne tourne de plus de 140°**. Sans cette limite, sur une jonction un peu large, le demi-tour (repartir par où l'on vient) paraissait aussi libre que la piste, et la voiture partait à contresens.
5. **Vitesse** : la contrainte la plus sévère l'emporte :
   - freinage : `v ≤ √(2·a·(L − marge))`, pour s'arrêter avant la fin de la trajectoire libre ;
   - adhérence sur l'arc commandé : `v ≤ √(a_lat / k₁)`, car au-delà de ~6 m/s² la voiture glisse ;
   - adhérence sur l'arc suivant, en tenant compte du freinage possible d'ici là : `v ≤ √(a_lat / k₂ + 2·a·s₁)`. Cela permet d'**anticiper** le virage ;
   - et 3 m/s au maximum.
   Le freinage tient compte d'un temps de réaction τ (latence entre le scan et les roues) : la distance d'arrêt vaut `v·τ + v²/2a`.
6. **Blocage** : si aucune trajectoire n'est libre, ou si la voiture n'avance pas alors qu'on le lui demande, elle recule 0,8 s, le nez pivotant vers le dernier virage voulu. C'est plus rapide que d'attendre `race_manager` (1 s de blocage, puis 2 s de recul).

L'algorithme est **symétrique** et n'utilise **aucune carte** : il marche dans les deux sens et sur un circuit inconnu. Les autres voitures sont des obstacles comme les autres : il les contourne s'il y a la place, sinon il freine derrière.

## Méthode de travail

1. **Banc d'essai hors ROS** (`outils/banc_essai.py`) : il reprend le monde physique du simulateur et reproduit la chaîne ROS (lidar 11 Hz, latence, `safety_watchdog`, `race_manager`). Calibration : le pilote de base y fait 225 s, contre ~224 s avec `covapsy chrono`.
2. **Diagnostic visuel** : `--figure` trace les trajectoires colorées par la vitesse. C'est ainsi que nous avons trouvé les demi-tours, les blocages contre les murs et l'obstacle mobile.
3. **Réglage automatique** (`outils/optimiser.py`) : stratégie d'évolution (1 + λ), coût = temps total **dans les deux sens** + 3 s par choc, avec une latence prudente.
4. **Validation** avec `covapsy chrono` (ROS 2 complet), puis `covapsy duel`.

## Résultats

`covapsy chrono` (ROS 2 complet, 3 tours en départ arrêté par circuit, mesuré dans Docker sous émulation ARM, donc avec une latence défavorable) :

| Circuit | Pilote de base | Notre pilote (1re version) | **Notre pilote (réglé)** | Meilleur tour | Chocs |
| --- | --- | --- | --- | --- | --- |
| piste_officielle_obstacles | ~98 s | 39,01 s | **36,41 s** | 11,60 s | **0** |
| epingle | ~78 s | 51,61 s | **29,71 s** | 9,00 s | 1 |
| ovale_obstacles | ~48 s | 20,91 s | **19,01 s** | 5,80 s | **0** |
| **SCORE** | **~224 s** | **111,53 s** | **85,13 s** | | 1 |

Le chrono varie d'un essai à l'autre (latence de l'émulation). Sur 8 chronos complets, la version réglée en termine 7 : 85,1 / 86,2 / 88,0 / 88,1 / 91,0 / 97,4 / 99,9 s (moyenne ~90,8 s), et abandonne une fois. La version précédente (cap 100°, segment 0,635 m, 91,63 s au mieux) n'en terminait que 2 sur 5. Sur la piste officielle, elle fait ~36 s (meilleur tour 11,4 à 11,6 s) **sans choc** 7 fois sur 8.

- Vitesse : 3 m/s en ligne droite, ~2 m/s au rayon minimal (limite d'adhérence), ~2,5 m/s de moyenne sur la piste officielle.
- Temps de calcul : ~1 ms par scan, pour un maximum autorisé de 50 ms.
- Au banc d'essai, à latence faible (20 à 60 ms), aucun abandon dans les deux sens, avec des scores de 93 à 101 s.
- Les chocs restants sont tous dans l'épingle : son virage de rayon 0,45 m est plus serré que le rayon de braquage minimal de la voiture (0,70 m).

`covapsy duel piste_officielle rapide` (4 voitures, adversaires = pilote de base à 1,8 m/s, nous partons en pôle) :

| # | Pilote | Tours | Total | Meilleur tour | Chocs |
| --- | --- | --- | --- | --- | --- |
| **1** | **Nous** | 3 | **41,81 s** | **11,70 s** | **1** |
| 2 | rapide_2 | 3 | 56,51 s | 18,30 s | 0 |
| 3 | rapide_3 | 3 | 59,41 s | 18,30 s | 0 |
| 4 | rapide_4 | 3 | 61,71 s | 18,40 s | 1 |

Victoire avec près de 15 s d'avance, et un meilleur tour 6,6 s plus rapide que celui des adversaires. La version précédente (cap 100°, segment 0,635 m) gagnait aussi, mais en 46,11 s et avec 5 chocs, tous dans le trafic, au moment de rattraper ou de doubler des voitures plus lentes.

## Limites connues

- L'épingle très serrée (rayon 0,45 m, inférieur au rayon de braquage de 0,70 m) impose parfois une petite marche arrière.
- Sous forte latence (≥ 100 ms simulées), il arrive qu'après une marche arrière la voiture reparte à contresens. Ce cas n'apparaît pas à latence normale.
- L'obstacle mobile n'est pas prédit (pas de suivi d'objets) : on le traite comme un obstacle fixe à chaque scan.
- Le contresens est seulement signalé (service), pas corrigé automatiquement. La limite de 140° rend le demi-tour très improbable.
