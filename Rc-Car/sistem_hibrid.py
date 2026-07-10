import os

import sys
# cale specifica mediului de dezvoltare (venv-ul de pe laptopul de test) --
# o adaugam DOAR daca exista, ca sa nu strice rularea pe alt calculator
# (ex. Jetson-ul de pe masina) unde folderul asta nu exista deloc.
_dev_site_packages = os.path.expanduser("~/.local/lib/python3.12/site-packages")
if os.path.isdir(_dev_site_packages) and _dev_site_packages not in sys.path:
    sys.path.append(_dev_site_packages)

import time
from collections import deque, Counter

import cv2
import numpy as np
import pyzed.sl as sl                   

from ultralytics import YOLO

from sign_detector import (
    TrafficSignClassifier,
    _classify_shape,
    _color_masks,
    shape_color_to_category,
    classify_speed_limit,
)
from gtsrb_labels import (
    GTSRB_LABELS_RO,
    SHAPE_TO_LIKELY_CLASSES,
    SPEED_LIMIT_CLASSES,
    label_for_class,
    likely_classes_for_category,
    likely_classes_for_color,
)


# =====================================================================
# CONFIG
# =====================================================================
YOLO_MODEL_PATH = "yolov8_semne.pt"    
CLASSIFIER_MODEL_PATH = "model_semne_v2.h5"

# =====================================================================
# IMPORTANT: yolov8_semne.pt NU e un simplu "localizator de semne" generic
# -- e deja antrenat cu 50 de clase PROPRII (localizare + clasificare
# intr-un singur model), incluzand exact tipurile de semne care nu mergeau
# deloc pana acum: "Yield", "Traffic Signals", "priority road", curbe,
# sens interzis etc. (verificat direct din model.names). Codul vechi
# arunca complet aceasta informatie -- lua doar bbox-ul si incredere de la
# YOLO, apoi reclasifica de la zero prin CNN-ul mic (model_semne_v2.h5) +
# euristica de forma/culoare, care s-a dovedit fragila pt forme cu chenar
# subtire (triunghi/romb). Testat direct: YOLO singur clasifica CORECT un
# triunghi "Traffic Signals" simulat, cu incredere rezonabila.
#
# Solutie: pt semnele care NU sunt limita de viteza, folosim DIRECT clasa
# proprie a lui YOLO (mult mai fiabil pt pictograme decat euristica), fara
# sa mai trecem deloc prin CNN-ul mic / shape-color/OCR -- mai rapid SI mai
# corect. Pt limitele de viteza, pipeline-ul rama NESCHIMBAT (CNN + OCR),
# pt ca deja functioneaza foarte bine si nu vrem sa-l stricam.
#
# Mapare index YOLO (model.names) -> class_id GTSRB folosit de restul
# sistemului (gtsrb_labels.GTSRB_LABELS_RO). Indecsii 0/1/2 din model
# ("20"/"21"/"22") sunt ambigui/nefolositi (resturi din antrenare, nu
# corespund unor clase GTSRB valide) -- ii lasam nemapati intentionat, ca
# sa cada pe calea veche (CNN + euristica) daca YOLO ii prezice vreodata.
YOLO_CLASS_TO_GTSRB = {
    3: 35, 4: 30, 5: 22, 6: 28, 7: 19, 8: 20, 9: 21, 10: 32, 11: 42, 12: 41,
    13: 18, 14: 37, 15: 36, 16: 39, 17: 38, 18: 17, 19: 9, 20: 10, 21: 15,
    22: 27, 23: 11, 24: 24, 25: 25, 26: 40, 27: 23, 28: 26, 29: 34, 30: 33,
    31: 31, 32: 13, 33: 35, 34: 29, 35: 28, 36: 6, 37: 12, 38: 40,
    39: 7, 40: 8, 41: 0, 42: 1, 43: 2, 44: 3, 45: 4, 46: 5,
    47: 14, 48: 34, 49: 16,
}
# Indecsii YOLO care sunt EI INSISI limite de viteza -- pt astea pastram
# calea veche (CNN + OCR), NU calea rapida de mai sus, ca sa nu stricam
# nimic din ce am reparat deja pt 20/30/50/60/70/80/90/100/110/120/130.
SPEED_YOLO_CLASS_IDS = {39, 40, 41, 42, 43, 44, 45, 46}
# Cat de increzator trebuie sa fie YOLO in PROPRIA lui clasa ca sa o
# folosim direct (fara sa mai trecem prin CNN-ul mic). Daca YOLO nu e
# suficient de sigur, cadem pe calea veche (safety net), nu pierdem nimic.
YOLO_CLASS_CONF_THRESHOLD = 0.35

# Cand un semn NU apare deloc pe ecran (mai ales de la distanta), nu se
# poate sti fara sa vezi "in interiorul" pipeline-ului daca (a) YOLO nici nu
# a gasit vreo cutie acolo, sau (b) a gasit-o, dar a fost respinsa mai
# departe (CNN nesigur, sau forma/culoarea nu se potrivesc). Cu asta pe
# True, se tiparesc in consola toate cutiile respinse, cu motivul exact.
# Pune False cand nu mai ai nevoie (umple consola).
DEBUG_PRINT_REJECTIONS = False  # pus pe True doar temporar, cat am cautat bug-ul cu "romb" -- lasat pornit incetinea camera (print() e lent, in special in terminal grafic), acum ca bug-ul e reparat il lasam oprit

# --- praguri de detectie / clasificare ---
YOLO_CONF_THRESHOLD = 0.25          # cobort de la 0.35 -> prinde si semnele mici/departate
CLASSIFIER_CONF_THRESHOLD = 0.45    # cobort de la 0.60 -> decizia finala vine din tracker (vot ponderat), nu dintr-un cadru
BOX_PADDING_RATIO = 0.12
BOX_PADDING_RATIO_SMALL = 0.25      # padding mai mare pt semne mici (mai mult context pt clasificator)
SMALL_BOX_SIZE_PX = 45              # sub cati pixeli (latura mica a bbox-ului) consideram semnul "de departe"
USE_SHAPE_COLOR_PRIOR = True
SHAPE_COLOR_PENALTY = 0.7           # forma+culoarea sunt valide, dar pt alta categorie de semn decat a zis CNN-ul
SHAPE_COLOR_NO_MATCH_PENALTY = 0.15 # forma+culoarea NU corespund niciunui semn real (perete, haine, etc.)
SHAPE_COLOR_UNKNOWN_PENALTY = 0.35  # nu am reusit sa extragem deloc o forma/culoare clara din decupaj
MIN_COLOR_COVERAGE_RATIO = 0.25     # cat % din decupaj trebuie sa fie efectiv rosu/albastru/galben (nu doar nuanta medie) -- pt forme cu CHENAR GROS (cerc/octogon)
# Triunghiurile de avertizare (cedeaza trecerea, semafoare, pietoni etc.) si
# rombul galben (drum cu prioritate) au un chenar SUBTIRE pe un interior ALB
# -- culoarea reala acopera mult sub 25% din cutie, spre deosebire de cercul
# de la limitele de viteza (inel rosu gros). Cu un singur prag de 0.25,
# aproape orice semn triunghiular/romb era respins de acest filtru, oricat
# de bine il clasifica CNN-ul -- de-aia nu se detectau deloc. Prag separat,
# mult mai permisiv, pt formele astea.
MIN_COLOR_COVERAGE_RATIO_THIN_BORDER = 0.08
MIN_BOX_SIZE_FOR_SHAPE_PRIOR = 40
# Pragurile astea doua erau tinute prea stranse (0.6-1.6 aspect, 30% arie),
# calibrate initial doar impotriva unui perete/hartie goala care umplea
# cadrul -- dar acelasi filtru respingea si semne REALE tinute aproape de
# camera (cutia depaseste usor 30% din cadru la distanta mica) sau vazute
# putin oblic/lateral (perspectiva schimba aspectul bbox-ului fata de un
# patrat perfect). Acum ca poarta forma+culoare e principala aparare
# impotriva fals-pozitivelor, astea doua raman doar un plafon de bun-simt
# impotriva cazurilor absurde (cutie aproape cat tot cadrul, sau extrem de
# alungita), nu mai trebuie sa faca toata munca singure.
MIN_BOX_ASPECT_RATIO = 0.45         # semnele reale (cerc/triunghi/octogon/romb) sunt aprox. patrate in bbox, dar tolerant la unghi
MAX_BOX_ASPECT_RATIO = 2.2          # -- resping doar cutii FOARTE alungite (muchii de perete, haine, etc.)
MAX_BOX_AREA_RATIO = 0.60           # un semn tinut aproape de camera poate umple usor jumatate din cadru -- plafon doar impotriva cazurilor absurde
# YOLO_IMGSZ = rezolutia la care ruleaza trecerea de baza, PE FIECARE cadru.
# Scazut de la 1280 -> 960 ca sa castigam viteza (costul YOLO pe CPU creste
# aprox. patratic cu rezolutia, deci 960 e considerabil mai rapid ca 1280).
# NU afecteaza calitatea detectiei la distanta: semnele mici/departate tot
# sunt prinse de scanarea pe tile-uri (FAR_SCAN_IMGSZ ramane 1280, neschimbat
# mai jos), care ruleaza separat, periodic, exact pt cazul asta.
YOLO_IMGSZ = 960                     # inainte: 1280. Poti urca inapoi la 1280 daca ai nevoie de mai multa precizie si nu de viteza.

# --- corectie OCR pt limitele de viteza (vezi explicatia de la inceputul fisierului) ---
ENABLE_SPEED_OCR_OVERRIDE = True     # pune False daca vrei sa revii la comportamentul dinainte (fara OCR)
SPEED_OCR_MIN_DIGIT_CONF = 0.50      # cat de sigur trebuie sa fie template matching-ul pe FIECARE cifra (usor coborat de la 0.55, acum ca avem si mai multe fonturi sablon)
# Cand OCR-ul chiar a citit cifrele (nu doar a "castigat" fata de CNN), acea
# citire conteaza ca dovada mult mai directa decat un simplu vot CNN --
# mai ales pt 90/110/130, pe care CNN-ul nu le poate spune NICIODATA din
# constructie. O ponderam mai mult in istoricul tracker-ului (inmultind
# increderea trimisa la vot), ca eticheta corecta sa castige rapid votul
# ponderat chiar daca au fost deja cateva cadre gresite de la CNN inainte
# sa prindem un citit OCR clar -- asta e principalul motiv pt care semnele
# 90/110/130 pareau ca "dureaza mult" sa fie recunoscute corect.
OCR_VOTE_BOOST = 1.6

FRAME_FPS = 30

# ---- adancime (distanta pana la semn) prin senzorul stereo al ZED 2 -------
# IMPORTANT: camera nu mai e deschisa prin cv2.VideoCapture(index) (acces
# UVC brut, care doar citea imaginea stereo alaturata fara nicio calibrare/
# rectificare) -- e deschisa prin SDK-ul ZED (pyzed.sl), singurul mod prin
# care putem cere si harta de adancime (Z) calculata de camera din
# perechea stereo. SDK-ul gestioneaza el insusi rezolutia/FPS-ul camerei
# fizice; ZED_RESOLUTION de mai jos e rezolutia PE OCHI (nu latimea totala
# a perechii stereo, cum era FRAME_WIDTH inainte).
ZED_RESOLUTION = sl.RESOLUTION.HD720        # 1280x720 pe ochi -- acelasi cadru ca inainte (2560/2 x 720)
# Am incercat QUALITY pt citiri de adancime mai stabile, dar zed.grab()
# ASTEAPTA sincron pana se termina calculul de adancime al cadrului curent
# -- deci un mod de adancime mai lent incetineste direct TOATA bucla (nu
# doar partea de distanta, cum credeam), facand camera sa se simta lenta/
# incetinita. Revenim la PERFORMANCE pt viteza maxima -- stabilitatea
# distantei o pastram in continuare prin filtrare software (istoric +
# mediana + netezire exponentiala in _Track.update(), vezi mai jos), care
# functioneaza indiferent de modul de adancime folosit.
ZED_DEPTH_MODE = sl.DEPTH_MODE.PERFORMANCE
# Urcat de la 0.3 -> 0.5 -- testat direct pe camera: sub 0.5m, ZED-ul nu mai
# poate calcula corect adancimea (cei doi ochi stereo n-au cum sa "compare"
# corect imaginea la distanta prea mica) si intoarce valori aiurea (mari,
# fara legatura cu distanta reala), nu doar zgomot mic. Aceasta valoare e
# folosita SI ca prag pt SDK-ul ZED insusi (init_params.depth_minimum_
# distance, mai jos) -- deci camera nici nu mai incearca sa calculeze
# adancime sub 0.5m, in loc sa "ghiceasca" gresit si sa ne dea un numar mare
# si fals pe care ar trebui sa-l filtram noi ulterior.
ZED_DEPTH_MIN_M = 0.5                  # sub atat, adancimea ZED e oricum nesigura (prea aproape de senzor)
ZED_DEPTH_MAX_M = 20.0                      # peste atat, nu ne intereseaza (semnul oricum abia se distinge)
# La distanta mica, stereo matching-ul poate sa se "agate" de o potrivire
# gresita si sa intoarca un numar FALS dar CONSISTENT intre pixeli vecini
# (nu doar zgomot) -- SDK-ul ZED are un indicator de incredere per-pixel
# pt exact asta; ii cerem sa arunce (NaN) pixelii sub acest prag, la sursa.
ZED_CONFIDENCE_THRESHOLD = 80                # 0-100; SDK implicit 100 (accepta tot, inclusiv nesigur)
DISTANCE_BOX_MARGIN_RATIO = 0.25            # ignoram marginea cutiei la esantionarea adancimii (fundal/contur semn)
MIN_VALID_DEPTH_COVERAGE = 0.25             # cat % din zona centrala trebuie sa aiba citiri valide
MAX_RELATIVE_DEPTH_MAD = 0.25               # imprastiere maxima acceptata (relativ la mediana) intr-un grup de citiri
DISTANCE_NEAR_PERCENTILE = 20               # semnul e mereu suprafata din FATA -- percentil mic, nu mediana (50)
MIN_NEAR_CLUSTER_FRACTION = 0.15            # trebuie sa existe un grup coerent de pixeli langa reperul "apropiat"
# A DOUA metoda, INDEPENDENTA de stereo: distanta din marimea APARENTA
# (in pixeli) a cutiei semnului, folosind distanta focala reala a camerei
# (din calibrare) si o dimensiune reala presupusa pt semn. Formula clasica
# de camera obscura: distanta = (marime_reala_m * focala_px) / marime_px.
# Nu sufera de acelasi mod de defectare ca stereo la distanta mica (nu
# "aliaseaza" catre o valoare mare gresita) -- e mai putin precisa in
# general (depinde de o dimensiune presupusa, nu una masurata exact), dar
# e o a doua parere independenta, utila exact cand stereo o ia razna.
# Masurat direct de utilizator: semnele de test (printate, tinute in mana)
# au diametrul de 6cm (raza 3cm) -- NU un semn real de circulatie (60-90cm).
# Cu presupunerea gresita de 0.60m, distanta monoculara ieșea de ~10x prea
# mare (confirmat: 7m afisat pt 1m real). Daca schimbi tipul de semn de
# test (alta dimensiune), actualizeaza valoarea asta la fel.
ASSUMED_SIGN_SIZE_M = 0.06                  # diametrul REAL al semnului de test (m) -- masurat, 6cm
MAX_STEREO_MONO_DISAGREEMENT_RATIO = 1.8    # daca stereo si monocular difera cu mai mult de atat, avem incredere in monocular
# O SINGURA citire de adancime poate sari mult intre cadre (zgomot de
# stereo matching, gauri in harta de adancime) -- pastram un mic istoric de
# citiri BRUTE recente per track si folosim MEDIANA lor (robusta la un
# outlier izolat) inainte de netezirea exponentiala finala. Coborat si mai
# mult (0.25 -> 0.15 -> 0.10), plus istoric usor mai lung (5 -> 7), pt o
# citire vizibil mai lina -- raspunde ceva mai incet la schimbari reale de
# distanta, dar tremura mult mai putin.
DISTANCE_HISTORY_LEN = 7
DISTANCE_SMOOTHING_ALPHA = 0.10             # netezire intre cadre (media exponentiala), dupa filtrarea prin mediana

# ---- setari pentru tracker-ul anti-flicker ----
TRACK_IOU_MATCH_THRESHOLD = 0.30    # usor mai permisiv (semnele mici se misca mai mult relativ la marimea lor)
TRACK_HISTORY_LEN = 15              # cate predictii recente tine minte fiecare semn urmarit
MIN_VOTE_RATIO = 0.55               # (folosit cat timp track-ul NU e inca "blocat")
TRACK_MAX_MISSED_FRAMES = 10
# Numarul MINIM de cicluri (cadre) in care semnul trebuie sa fi fost vazut
# la rand inainte sa dam vreun verdict (sa desenam eticheta). Le tinusem
# ridicate (5/10) cat timp verificarea forma+culoare avea o gaura (nuanta
# medie, fara saturatie) care lasa pereti/haine sa treaca drept semne --
# atunci singura aparare era sa cerem multe cadre la rand. Acum ca filtrele
# PE CADRU sunt solide (masca HSV cu prag de acoperire, plafon de arie,
# aspect ratio -- vezi mai jos), nu mai avem nevoie de atata persistenta
# temporala doar ca sa respingem fals-pozitive, asa ca le-am scazut la loc,
# ca sa dam un verdict mult mai repede pt semnele reale.
CONFIRM_FRAMES_NEAR = 2             # cadre de confirmare pt semne aproape/mari (detectie sigura)
CONFIRM_FRAMES_FAR = 4              # cadre de confirmare pt semne mici/departate (mai predispuse la fals-pozitiv)
BOX_SMOOTHING_ALPHA = 0.30

# ---- "blocarea" etichetei dupa recunoastere clara (anti-schimbare de "focus") ----
LOCK_MIN_FRAMES = 4         # dupa cate cadre de vot clar consideram eticheta stabila (redus de la 8, vezi motivul de mai sus)
LOCK_MIN_RATIO = 0.70       # ponderea (din increderi) pe care clasa dominanta trebuie sa o aiba ca sa se blocheze
LOCK_MIN_AVG_CONF = 0.60    # increderea medie minima a clasei dominante ca sa se blocheze
UNLOCK_MIN_CONF = 0.75      # o clasa noua trebuie sa apara cu incredere mare ca sa "sparga" blocajul...
UNLOCK_CONSECUTIVE = 5      # ...CONSECUTIV, atatea cadre la rand...
UNLOCK_MIN_RATIO = 0.80     # ...si sa domine clar istoricul recent

# ---- scanare pe TILE-uri pt semne FOARTE mici / la distanta mare ----
# NESCHIMBATA (frecventa + rezolutie) -- e mecanismul care garanteaza
# detectia semnelor mici/departate, nu vrem sa-i scadem calitatea sau sa-l
# rulam mai rar doar ca sa castigam viteza. Viteza am castigat-o din
# YOLO_IMGSZ (mai sus), care nu afecteaza deloc scanarea asta.
ENABLE_FAR_SCAN = True       # pune False daca vrei sa dezactivezi (revii la comportamentul dinainte)
FAR_SCAN_EVERY_N_FRAMES = 3  # scaneaza pe tile-uri o data la atatea cadre
TILE_GRID = (2, 2)           # (randuri, coloane) -- 2x2 = imaginea taiata in 4 bucati care se suprapun putin
TILE_OVERLAP_RATIO = 0.15    # suprapunere intre tile-uri vecine, ca un semn de la marginea unui tile sa nu fie ratat
FAR_YOLO_CONF_THRESHOLD = 0.15  # prag de incredere YOLO, mai permisiv DOAR pt scanarea pe tile-uri
FAR_SCAN_IMGSZ = 1280        # rezolutia la care e marit FIECARE tile inainte sa intre in YOLO
MERGE_IOU_THRESHOLD = 0.55   # cat de mult trebuie sa se suprapuna doua bbox-uri ca sa fie combinate (evita chenare duble)
# NOTA: marit usor de la 0.45 -- daca pui MAI MULTE semne alaturate/apropiate
# in fata camerei, cutiile lor pot sa se atinga/suprapuna partial fara sa
# fie de fapt acelasi semn; un prag prea mic le-ar combina gresit intr-una
# singura, pierzand semnele individuale din grup.

# semnul ramane desenat pe ecran atatea cadre dupa ULTIMA detectie reala,
# ca sa nu "clipeasca" intre doua scanari pe tile-uri
DISPLAY_GRACE_FRAMES = FAR_SCAN_EVERY_N_FRAMES


# =====================================================================
# ADANCIME (distanta pana la semn) -- citita din harta de adancime a ZED 2
# =====================================================================
# Distanta focala reala a camerei (in pixeli), citita din calibrarea ZED
# dupa ce camera se deschide (vezi open_zed_camera()) -- folosita pt
# estimarea monoculara de mai jos. Ramane None daca nu s-a putut citi
# (ex. testare fara camera reala), caz in care folosim doar stereo.
_CAMERA_FOCAL_PX = None


def _estimate_distance_from_box_size_m(bbox):
    """A DOUA metoda, independenta de harta de adancime: distanta din
    marimea APARENTA (in pixeli) a cutiei semnului, cu formula clasica de
    camera obscura: distanta = (marime_reala_m * focala_px) / marime_px.

    Nu e la fel de precisa ca stereo (depinde de o dimensiune presupusa a
    semnului, nu una masurata), dar NU sufera de modul de defectare specific
    stereo la distanta mica (stereo matching care "aliaseaza" catre o
    valoare mare gresita) -- e o a doua parere independenta, folosita ca
    plasa de siguranta cand cele doua metode nu sunt de acord.
    """
    if _CAMERA_FOCAL_PX is None:
        return None
    _, _, w, h = bbox
    apparent_px = max(w, h)
    if apparent_px <= 0:
        return None
    return (ASSUMED_SIGN_SIZE_M * _CAMERA_FOCAL_PX) / apparent_px


def estimate_distance_m(depth_map, bbox):
    """Citeste distanta (in metri) pana la semnul din `bbox`, combinand DOUA
    metode independente:

    1. STEREO (harta de adancime ZED): mai precisa in general, dar poate
       "alia" catre o valoare mare gresita la distanta mica (stereo
       matching-ul se "agata" de o potrivire incorecta). Folosim un
       percentil mic (nu mediana) ca reper -- semnul e mereu suprafata din
       FATA fata de orice fundal vizibil prin marginile cutiei -- plus
       verificari de acoperire minima si coerenta (MAD) a grupului gasit.

    2. MONOCULAR (marimea aparenta a cutiei in pixeli + distanta focala a
       camerei): nu sufera de acelasi mod de defectare, dar e mai putin
       precisa (presupune o dimensiune tipica de semn).

    Cand cele doua NU sunt de acord (raport peste
    MAX_STEREO_MONO_DISAGREEMENT_RATIO), avem incredere in monocular --
    stereo e cea care se defecteaza tipic la distanta mica, nu monocular.

    Returneaza distanta in metri (float) sau None daca nicio metoda nu a
    putut da o citire.
    """
    mono_estimate = _estimate_distance_from_box_size_m(bbox)
    stereo_estimate = None

    if depth_map is not None:
        x, y, w, h = bbox
        mx, my = int(w * DISTANCE_BOX_MARGIN_RATIO), int(h * DISTANCE_BOX_MARGIN_RATIO)
        x0, y0 = max(0, x + mx), max(0, y + my)
        x1, y1 = min(depth_map.shape[1], x + w - mx), min(depth_map.shape[0], y + h - my)

        if x1 > x0 and y1 > y0:
            region = depth_map[y0:y1, x0:x1]
            finite_mask = np.isfinite(region) & (region >= ZED_DEPTH_MIN_M) & (region <= ZED_DEPTH_MAX_M)
            valid = region[finite_mask]

            if valid.size > 0 and (valid.size / finite_mask.size) >= MIN_VALID_DEPTH_COVERAGE:
                near_estimate = float(np.percentile(valid, DISTANCE_NEAR_PERCENTILE))
                near_cluster = valid[np.abs(valid - near_estimate) <= near_estimate * MAX_RELATIVE_DEPTH_MAD]
                if near_cluster.size / valid.size >= MIN_NEAR_CLUSTER_FRACTION:
                    stereo_estimate = float(np.median(near_cluster))

    if stereo_estimate is None:
        return mono_estimate
    if mono_estimate is None:
        return stereo_estimate

    # daca cele doua metode sunt de acord (in limita raportului), stereo e
    # mai precisa -- o folosim. Daca NU sunt de acord, stereo e cea
    # suspecta (modul ei de defectare e specific distantei mici); avem
    # incredere in monocular.
    ratio = max(stereo_estimate, mono_estimate) / max(min(stereo_estimate, mono_estimate), 1e-6)
    if ratio > MAX_STEREO_MONO_DISAGREEMENT_RATIO:
        return mono_estimate
    return stereo_estimate


# =====================================================================
# TRACKER ANTI-FLICKER
# =====================================================================
def _iou(box_a, box_b):
    """Intersection-over-Union intre doua bbox-uri (x, y, w, h)."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class _Track:
    """Un singur semn urmarit de-a lungul mai multor cadre."""
    _next_id = 1

    def __init__(self, detection):
        self.id = _Track._next_id
        _Track._next_id += 1

        self.bbox = detection["bbox"]                       # bbox netezit (afisat)
        self.distance_m = detection.get("distance_m")        # distanta netezita (afisata)
        # istoric scurt de citiri BRUTE de adancime -- vezi update(), unde
        # folosim mediana lor (robusta la un outlier izolat) inainte de
        # netezirea exponentiala
        self.distance_history = deque(maxlen=DISTANCE_HISTORY_LEN)
        if self.distance_m is not None:
            self.distance_history.append(self.distance_m)
        # istoricul retine (class_id, confidence) -- confidence e folosita ca
        # pondere in vot, nu doar o numaratoare bruta
        self.class_history = deque(maxlen=TRACK_HISTORY_LEN)
        self.class_history.append((detection["class_id"], detection["confidence"]))

        self.stable_class_id = detection["class_id"]
        self.stable_label = detection["label_ro"]
        self.last_confidence = detection["confidence"]

        self.missed_frames = 0
        self.seen_frames = 1

        # cate cadre de confirmare sunt necesare inainte de a desena semnul
        # (mai multe pt semnele mici/departate, ca sa nu iasa fals-pozitive)
        self.confirm_frames_needed = detection.get("confirm_frames_needed", CONFIRM_FRAMES_NEAR)
        self.confirmed = self.confirm_frames_needed <= 1

        # stare de "blocare" a etichetei (anti-flicker intre clase asemanatoare,
        # ex. limitele de viteza 100 vs 120)
        self.locked = False
        self.locked_frames_at_top = 1
        self.challenger_class = None
        self.challenger_count = 0

    def _weighted_vote(self):
        """Calculeaza ponderea (suma increderilor) pt fiecare clasa din
        istoric si returneaza (clasa_dominanta, raport, incredere_medie_clasa)."""
        weights = {}
        conf_sums = {}
        counts = {}
        for cid, conf in self.class_history:
            weights[cid] = weights.get(cid, 0.0) + conf
            conf_sums[cid] = conf_sums.get(cid, 0.0) + conf
            counts[cid] = counts.get(cid, 0) + 1

        total = sum(weights.values())
        if total <= 0:
            return self.stable_class_id, 1.0, self.last_confidence

        top_class = max(weights, key=weights.get)
        ratio = weights[top_class] / total
        avg_conf = conf_sums[top_class] / counts[top_class]
        return top_class, ratio, avg_conf

    def _weighted_vote_recent(self, n):
        """La fel ca _weighted_vote(), dar calculat DOAR pe ultimele n
        predictii. Folosit la verificarea de "unlock"."""
        recent = list(self.class_history)[-n:]
        weights = {}
        for cid, conf in recent:
            weights[cid] = weights.get(cid, 0.0) + conf
        total = sum(weights.values())
        if total <= 0:
            return self.stable_class_id, 1.0
        top_class = max(weights, key=weights.get)
        ratio = weights[top_class] / total
        return top_class, ratio

    def update(self, detection):
        # netezeste bbox-ul (media ponderata intre pozitia veche si cea noua)
        ox, oy, ow, oh = self.bbox
        nx, ny, nw, nh = detection["bbox"]
        a = BOX_SMOOTHING_ALPHA
        self.bbox = (
            int(ox + a * (nx - ox)),
            int(oy + a * (ny - oy)),
            int(ow + a * (nw - ow)),
            int(oh + a * (nh - oh)),
        )

        # netezeste distanta la fel ca bbox-ul -- o singura citire de
        # adancime poate sari (gauri in harta de adancime, zgomot stereo la
        # distanta mare), asa ca o mediem exponential intre cadre in loc sa
        # afisam bruta ultima valoare citita
        new_distance = detection.get("distance_m")
        if new_distance is not None:
            self.distance_history.append(new_distance)
            # mediana ultimelor DISTANCE_HISTORY_LEN citiri BRUTE -- respinge
            # un singur cadru cu zgomot (gaura in harta de adancime, citire
            # aiurea) inainte sa ajunga la netezirea exponentiala de mai jos
            filtered_distance = float(np.median(self.distance_history))
            if self.distance_m is None:
                self.distance_m = filtered_distance
            else:
                b = DISTANCE_SMOOTHING_ALPHA
                self.distance_m = self.distance_m + b * (filtered_distance - self.distance_m)

        new_cls = detection["class_id"]
        new_conf = detection["confidence"]

        self.class_history.append((new_cls, new_conf))
        self.last_confidence = new_conf
        self.missed_frames = 0
        self.seen_frames += 1
        if not self.confirmed and self.seen_frames >= self.confirm_frames_needed:
            self.confirmed = True

        top_class, ratio, avg_conf = self._weighted_vote()

        if not self.locked:
            # comportament ca inainte (vot majoritar), dar ponderat cu increderea
            if ratio >= MIN_VOTE_RATIO:
                self.stable_class_id = top_class
                self.stable_label = label_for_class(top_class)

            # verificam daca eticheta a devenit suficient de stabila ca sa o "blocam"
            if top_class == self.stable_class_id:
                self.locked_frames_at_top += 1
            else:
                self.locked_frames_at_top = 1

            if (self.locked_frames_at_top >= LOCK_MIN_FRAMES
                    and ratio >= LOCK_MIN_RATIO
                    and avg_conf >= LOCK_MIN_AVG_CONF):
                self.locked = True
                self.challenger_class = None
                self.challenger_count = 0

        else:
            # eticheta e "blocata": o schimbam DOAR daca apare un provocator
            # clar, cu incredere mare, sustinut mai multe cadre la rand
            if new_cls != self.stable_class_id and new_conf >= UNLOCK_MIN_CONF:
                if self.challenger_class == new_cls:
                    self.challenger_count += 1
                else:
                    self.challenger_class = new_cls
                    self.challenger_count = 1
            else:
                self.challenger_class = None
                self.challenger_count = 0

            if (self.challenger_class is not None
                    and self.challenger_count >= UNLOCK_CONSECUTIVE):
                recent_top, recent_ratio = self._weighted_vote_recent(UNLOCK_CONSECUTIVE)
                if recent_top == self.challenger_class and recent_ratio >= UNLOCK_MIN_RATIO:
                    self.stable_class_id = self.challenger_class
                    self.stable_label = label_for_class(self.challenger_class)
                    self.locked = False
                    self.locked_frames_at_top = 1
                    self.challenger_class = None
                    self.challenger_count = 0

    def mark_missed(self):
        self.missed_frames += 1

    def is_dead(self):
        return self.missed_frames > TRACK_MAX_MISSED_FRAMES

    def as_display_dict(self):
        return {
            "bbox": self.bbox,
            "class_id": self.stable_class_id,
            "label_ro": self.stable_label,
            "confidence": self.last_confidence,
            "track_id": self.id,
            "locked": self.locked,
            "distance_m": self.distance_m,
        }


class SignTracker:
    """Potriveste detectiile brute (de la YOLO+clasificator) cu semne
    urmarite intre cadre, ca eticheta afisata sa nu mai sara de la un
    cadru la altul."""

    def __init__(self):
        self.tracks = []

    def update(self, detections):
        unmatched_tracks = list(self.tracks)
        unmatched_detections = list(detections)
        matches = []  # (track, detection)

        pairs = []
        for t in unmatched_tracks:
            for d in unmatched_detections:
                iou = _iou(t.bbox, d["bbox"])
                if iou >= TRACK_IOU_MATCH_THRESHOLD:
                    pairs.append((iou, t, d))
        pairs.sort(key=lambda p: -p[0])

        used_tracks, used_dets = set(), set()
        for iou, t, d in pairs:
            if id(t) in used_tracks or id(d) in used_dets:
                continue
            matches.append((t, d))
            used_tracks.add(id(t))
            used_dets.add(id(d))

        for t, d in matches:
            t.update(d)
            unmatched_tracks.remove(t)
            unmatched_detections.remove(d)

        for t in unmatched_tracks:
            t.mark_missed()

        for d in unmatched_detections:
            self.tracks.append(_Track(d))

        self.tracks = [t for t in self.tracks if not t.is_dead()]

        return [
            t.as_display_dict()
            for t in self.tracks
            if t.confirmed and t.missed_frames <= DISPLAY_GRACE_FRAMES
        ]


# =====================================================================
# INITIALIZARE MODELE
# =====================================================================
def load_models():
    if not os.path.exists(YOLO_MODEL_PATH):
        print(f"Eroare: nu gasesc modelul YOLO '{YOLO_MODEL_PATH}' in acest folder!")
        sys.exit(1)
    if not os.path.exists(CLASSIFIER_MODEL_PATH):
        print(f"Eroare: nu gasesc modelul de clasificare '{CLASSIFIER_MODEL_PATH}' in acest folder!")
        sys.exit(1)

    print("Se incarca YOLO (detectie semne)...")
    detector = YOLO(YOLO_MODEL_PATH)
    detector.to("cpu")

    print("Se incarca MobileNetV2 (clasificare semne)... poate dura cateva secunde.")
    classifier = TrafficSignClassifier(CLASSIFIER_MODEL_PATH)

    print("Ambele modele au fost incarcate cu succes.")
    return detector, classifier


# =====================================================================
# DETECTIE PE TILE-URI (pt semne foarte mici / la distanta mare)
# =====================================================================
def _generate_tiles(w_img, h_img, grid=TILE_GRID, overlap_ratio=TILE_OVERLAP_RATIO):
    """Imparte imaginea in `grid` = (randuri, coloane) bucati care se
    suprapun putin intre ele."""
    rows, cols = grid
    tile_w = w_img / cols
    tile_h = h_img / rows
    overlap_w = tile_w * overlap_ratio
    overlap_h = tile_h * overlap_ratio

    tiles = []
    for r in range(rows):
        for c in range(cols):
            x0 = max(0, int(c * tile_w - overlap_w))
            y0 = max(0, int(r * tile_h - overlap_h))
            x1 = min(w_img, int((c + 1) * tile_w + overlap_w))
            y1 = min(h_img, int((r + 1) * tile_h + overlap_h))
            tiles.append((x0, y0, x1, y1))
    return tiles


def _run_yolo_on_regions(detector, frame_bgr, regions, conf, imgsz):
    """Ruleaza YOLO pe toate tile-urile DINTR-O DATA (batched inference),
    nu unul cate unul -- acelasi rezultat (aceleasi cutii, aceeasi
    rezolutie/prag per tile), dar un singur apel catre model in loc de
    N apeluri separate e mult mai eficient (mai putin overhead per apel)."""
    crops, offsets = [], []
    for (x0, y0, x1, y1) in regions:
        crop = frame_bgr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crops.append(crop)
        offsets.append((x0, y0))

    if not crops:
        return []

    all_results = detector.predict(
        crops, conf=conf, imgsz=imgsz, verbose=False, device="cpu",
    )

    boxes = []
    for results, (x0, y0) in zip(all_results, offsets):
        if results.boxes is None or len(results.boxes) == 0:
            continue
        xyxy = results.boxes.xyxy.cpu().numpy()
        confs = results.boxes.conf.cpu().numpy()
        clss = results.boxes.cls.cpu().numpy().astype(int)
        for (bx1, by1, bx2, by2), c, k in zip(xyxy, confs, clss):
            boxes.append((bx1 + x0, by1 + y0, bx2 + x0, by2 + y0, float(c), int(k)))
    return boxes


def _merge_boxes_nms(boxes, iou_thresh=MERGE_IOU_THRESHOLD):
    """Combina bbox-urile venite din trecerea normala (tot cadrul) cu cele
    din tile-uri, eliminand duplicatele."""
    boxes_sorted = sorted(boxes, key=lambda b: -b[4])
    kept = []
    for bx1, by1, bx2, by2, bconf, bcls in boxes_sorted:
        bw, bh = bx2 - bx1, by2 - by1
        is_dup = False
        for kx1, ky1, kx2, ky2, _, _ in kept:
            iou = _iou((bx1, by1, bw, bh), (kx1, ky1, kx2 - kx1, ky2 - ky1))
            if iou >= iou_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append((bx1, by1, bx2, by2, bconf, bcls))
    return kept


def _detect_shape_color(roi_strict):
    """Calculeaza forma si culoarea dominante dintr-un decupaj STRICT (fara
    padding) al unui candidat de semn. Returneaza (shape_name, color_name)
    -- oricare poate fi None daca nu s-a putut determina clar (nu e neaparat
    un semn real, ex. perete/hartie alba/haine).

    ATENTIE: aceasta e verificarea de siguranta principala impotriva
    fals-pozitivelor (nu doar un "bonus" de acuratete) -- vezi cum e
    folosita mai jos, in ambele cai (rapida SI veche), din detect_and_
    classify_hybrid().
    """
    if roi_strict is None or roi_strict.size == 0:
        return None, None
    try:
        gray = cv2.cvtColor(roi_strict, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        shape_name = None
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            shape_name = _classify_shape(biggest)

        hsv_roi = cv2.cvtColor(roi_strict, cv2.COLOR_BGR2HSV)
        color_masks_roi = _color_masks(hsv_roi)
        roi_pixel_count = roi_strict.shape[0] * roi_strict.shape[1]
        best_color, best_coverage = None, 0.0
        for cname, cmask in color_masks_roi.items():
            coverage = float(np.count_nonzero(cmask)) / roi_pixel_count
            if coverage > best_coverage:
                best_coverage, best_color = coverage, cname

        min_coverage_needed = (
            MIN_COLOR_COVERAGE_RATIO_THIN_BORDER
            if shape_name in ("triangle", "diamond")
            else MIN_COLOR_COVERAGE_RATIO
        )
        color_name = best_color if best_coverage >= min_coverage_needed else None

        # "romb" e valid DOAR cu galben (drum cu prioritate) -- niciun semn
        # real nu e romb+rosu sau romb+albastru. Testat direct (log de
        # depanare): un semn rotund, afisat pe ecranul unui telefon (cu
        # chenar dreptunghiular de pagina web in jur), era detectat gresit
        # ca "diamond" -- aproximarea de contur (approxPolyDP) prinde usor
        # 4 colturi cand fundalul e aglomerat (marginea telefonului, alte
        # poze de semne alaturate etc.), nu doar la un romb real. Daca
        # vedem "diamond" cu alta culoare decat galben, e aproape sigur o
        # greseala de contur, nu o forma reala -- o tratam ca "necunoscuta"
        # (penalizare mai blanda), nu ca "forma gresita confirmata"
        # (penalizare foarte dura), ca sa nu prabusim o clasificare CNN
        # foarte sigura (85-100%) doar din cauza unui contur gresit citit.
        if shape_name == "diamond" and color_name != "yellow":
            shape_name = None

        return shape_name, color_name
    except Exception:
        return None, None


# =====================================================================
# PIPELINE: YOLO detecteaza -> crop -> MobileNetV2 clasifica -> OCR corecteaza viteza
# =====================================================================
def detect_and_classify_hybrid(frame_bgr, detector, classifier, frame_idx=0,
                                yolo_conf=YOLO_CONF_THRESHOLD,
                                cls_conf=CLASSIFIER_CONF_THRESHOLD,
                                use_shape_prior=USE_SHAPE_COLOR_PRIOR,
                                yolo_imgsz=YOLO_IMGSZ,
                                depth_map=None):
    h_img, w_img = frame_bgr.shape[:2]

    # --- 1) trecerea normala, pe tot cadrul ---
    yolo_results = detector.predict(
        frame_bgr,
        conf=yolo_conf,
        imgsz=yolo_imgsz,
        verbose=False,
        device="cpu",
    )[0]

    raw_boxes = []
    if yolo_results.boxes is not None and len(yolo_results.boxes) > 0:
        boxes_xyxy = yolo_results.boxes.xyxy.cpu().numpy()
        yolo_confs = yolo_results.boxes.conf.cpu().numpy()
        yolo_clss = yolo_results.boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, k in zip(boxes_xyxy, yolo_confs, yolo_clss):
            raw_boxes.append((float(x1), float(y1), float(x2), float(y2), float(c), int(k)))

    # --- 2) din cand in cand, o trecere suplimentara PE TILE-URI ---
    if ENABLE_FAR_SCAN and (frame_idx % FAR_SCAN_EVERY_N_FRAMES == 0):
        raw_boxes.extend(
            _run_yolo_on_regions(detector, frame_bgr, _generate_tiles(w_img, h_img),
                                  FAR_YOLO_CONF_THRESHOLD, FAR_SCAN_IMGSZ)
        )

    # IMPORTANT: filtram forma/aria PE CUTIILE BRUTE, INAINTE de combinarea
    # (dedup) intre trecerea de baza si tile-uri. Motiv: daca mai multe
    # semne sunt puse alaturat/apropiat (ex. toate semnele deodata in fata
    # camerei), YOLO poate desena din greseala O cutie mare peste tot
    # grupul. Daca am fi filtrat DUPA combinare, acea cutie mare (gresita)
    # ar fi "castigat" dedup-ul fata de cutiile mici si corecte ale
    # semnelor individuale (IOU mare intre ele) -- pierzand toate semnele
    # din grup, chiar daca filtrul de arie oricum ar fi respins-o imediat
    # dupa. Filtrand INAINTE, cutia mare gresita e eliminata devreme si nu
    # mai apuca sa suprime alternativele bune la combinare.
    def _is_plausible_sign_box(x1, y1, x2, y2):
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            return False
        aspect_ratio = w / float(h)
        if aspect_ratio < MIN_BOX_ASPECT_RATIO or aspect_ratio > MAX_BOX_ASPECT_RATIO:
            return False
        if (w * h) > MAX_BOX_AREA_RATIO * (w_img * h_img):
            return False
        return True

    boxes_before_shape_filter = len(raw_boxes)
    raw_boxes = [b for b in raw_boxes if _is_plausible_sign_box(b[0], b[1], b[2], b[3])]
    if DEBUG_PRINT_REJECTIONS and boxes_before_shape_filter > len(raw_boxes):
        print(f"[debug] YOLO a gasit {boxes_before_shape_filter} cutii brute, "
              f"{boxes_before_shape_filter - len(raw_boxes)} respinse de filtrul "
              f"aspect/arie (probabil prea alungite sau prea mari)")

    # status periodic (o data pe ~secunda, nu la fiecare cadru) -- util ca sa
    # vezi in consola daca YOLO gaseste MACAR o cutie candidat cand tii
    # semnul departe. Daca numarul asta scade la 0 exact cand semnul e
    # departe, problema e la LOCALIZARE (YOLO nu-l mai vede deloc acolo), nu
    # la clasificare -- iar liniile "[debug] respins" de mai jos nu vor mai
    # aparea deloc pt semnul ala (nu ajunge pana acolo in pipeline).
    if DEBUG_PRINT_REJECTIONS and frame_idx % 30 == 0:
        print(f"[debug] cadru {frame_idx}: {len(raw_boxes)} cutii candidat dupa filtrul aspect/arie")

    merged_boxes = _merge_boxes_nms(raw_boxes)

    detections = []
    if not merged_boxes:
        return detections

    for (x1, y1, x2, y2, yolo_conf_score, yolo_cls_id) in merged_boxes:
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        w, h = x2 - x1, y2 - y1
        if w <= 0 or h <= 0:
            continue

        is_small = min(w, h) < SMALL_BOX_SIZE_PX
        roi_strict = frame_bgr[y1:y2, x1:x2]
        box_big_enough = min(w, h) >= MIN_BOX_SIZE_FOR_SHAPE_PRIOR

        # Calculam forma+culoarea O SINGURA DATA (folosita mai jos si de
        # calea rapida, si de calea veche) -- vezi _detect_shape_color().
        shape_name, color_name = (None, None)
        if use_shape_prior and box_big_enough:
            shape_name, color_name = _detect_shape_color(roi_strict)

        # --- Calea RAPIDA: semne care NU sunt limita de viteza -------------
        # YOLO stie deja singur ce clasa e (a fost antrenat cu 50 de clase
        # proprii) -- pt pictograme (cedeaza trecerea, semafoare, drum cu
        # prioritate, curbe etc.) e mult mai fiabil decat sa reclasificam de
        # la zero cu CNN-ul mic. O folosim direct, dar NUMAI daca forma+
        # culoarea decupajului CONFIRMA independent categoria prezisa de
        # YOLO (ex. YOLO zice "Cedeaza trecerea" -> trebuie sa vedem chiar
        # noi un triunghi rosu in decupaj).
        #
        # ATENTIE, aceasta verificare NU e optionala -- fara ea, doua lucruri
        # se strica: (1) YOLO poate "vota" cu incredere peste pragul minim
        # pt o zona complet goala (hartie alba, perete), dand o eticheta
        # fals-pozitiva fara nicio proba independenta; (2) daca YOLO
        # CONFUNDA un semn de viteza real cu alta clasa (ii ghiceste gresit
        # PICTOGRAMA), calea rapida l-ar "fura" de la pipeline-ul robust
        # CNN+OCR care stie sa-l corecteze, blocand o eticheta gresita.
        # Verificarea forma+culoare respinge ambele cazuri: (1) nu gaseste
        # nicio forma/culoare valida -> refuza calea rapida; (2) gaseste o
        # forma/culoare care NU corespunde categoriei asteptate pt clasa
        # zisa de YOLO (ex. semnul e de fapt un cerc rosu, nu triunghiul pe
        # care-l astepta YOLO) -> refuza calea rapida, lasa CNN-ul sa decida.
        mapped_gtsrb = YOLO_CLASS_TO_GTSRB.get(yolo_cls_id)
        category_for_yolo_guess = (
            shape_color_to_category(shape_name, color_name)
            if shape_name is not None and color_name is not None else None
        )
        # Familia "rotund rosu" (cerc SAU octogon, nu putem distinge fiabil
        # intre ele -- vezi likely_classes_for_category) NU intra NICIODATA
        # pe calea rapida, chiar daca YOLO e sigur pe clasa lui: verificat
        # direct pe un cadru real din videoclipul de test, YOLO a confundat
        # un semn REAL de 130 km/h (cerc rosu) cu "stop", cu 52% incredere!
        # Toata familia asta (limite de viteza, interdictii, STOP) ramane pe
        # calea lenta/robusta (CNN + OCR), care e special construita si
        # testata sa distinga fin intre semne rotunde rosii -- exact ce
        # YOLO singur nu poate face de incredere.
        category_needs_slow_path = category_for_yolo_guess in ("circle_red", "octagon_red")
        yolo_guess_confirmed_by_shape_color = (
            category_for_yolo_guess is not None
            and not category_needs_slow_path
            and mapped_gtsrb in likely_classes_for_category(category_for_yolo_guess)
        )
        if (mapped_gtsrb is not None
                and yolo_cls_id not in SPEED_YOLO_CLASS_IDS
                and mapped_gtsrb not in SPEED_LIMIT_CLASSES
                and yolo_conf_score >= YOLO_CLASS_CONF_THRESHOLD
                and yolo_guess_confirmed_by_shape_color):
            distance_m = estimate_distance_m(depth_map, (x1, y1, w, h))
            detections.append({
                "bbox": (x1, y1, w, h),
                "class_id": mapped_gtsrb,
                "label_ro": label_for_class(mapped_gtsrb),
                "confidence": float(yolo_conf_score),
                "yolo_confidence": float(yolo_conf_score),
                "shape": shape_name,
                "color": color_name,
                "is_small": is_small,
                "confirm_frames_needed": CONFIRM_FRAMES_FAR if is_small else CONFIRM_FRAMES_NEAR,
                "distance_m": distance_m,
            })
            continue

        # --- Calea VECHE (neschimbata): limite de viteza + rezerva pt ------
        # clase YOLO nemapate/nesigure (CNN mic + shape/color + OCR) --------

        padding_ratio = BOX_PADDING_RATIO_SMALL if is_small else BOX_PADDING_RATIO

        pad = int(padding_ratio * max(w, h))
        px0, py0 = max(0, x1 - pad), max(0, y1 - pad)
        px1, py1 = min(w_img, x2 + pad), min(h_img, y2 + pad)

        roi = frame_bgr[py0:py1, px0:px1]
        if roi.size == 0:
            continue

        cls_id, conf = classifier.predict(roi)
        raw_cnn_cls_id, raw_cnn_conf = cls_id, conf   # pt debug, inainte de orice penalizare

        # shape_name/color_name au fost DEJA calculate mai sus (o singura
        # data, refolosite si de calea rapida) -- doar le aplicam ca
        # penalizare pe decizia CNN-ului, ca inainte.
        if use_shape_prior and box_big_enough:
            if shape_name is not None and color_name is not None:
                category = shape_color_to_category(shape_name, color_name)
                if category is None:
                    conf *= SHAPE_COLOR_NO_MATCH_PENALTY
                elif cls_id not in likely_classes_for_category(category):
                    conf *= SHAPE_COLOR_PENALTY
            elif color_name is not None:
                # Culoarea e cunoscuta cu incredere, doar forma nu s-a putut
                # determina clar (contur ambiguu -- fundal aglomerat, ecran
                # de telefon etc.). Verificat direct (log de depanare): un
                # "Sens interzis" clasificat de CNN cu 100% incredere era
                # prabusit la 15% pt ca forma iesise gresit "diamond" -- desi
                # CULOAREA (rosu) era corect citita si prin ea insasi exclude
                # deja multe clase gresite (ex. rosu nu poate fi niciodata
                # "Drum cu prioritate", mereu galben). Penalizare mult mai
                # blanda cand doar culoarea confirma clasa.
                if cls_id in likely_classes_for_color(color_name):
                    conf *= SHAPE_COLOR_PENALTY
                else:
                    conf *= SHAPE_COLOR_NO_MATCH_PENALTY
            else:
                # nici macar culoarea nu s-a putut determina -- cel mai
                # nesigur caz, penalizare cea mai dura
                conf *= SHAPE_COLOR_UNKNOWN_PENALTY

        if ENABLE_SPEED_OCR_OVERRIDE and (
            (shape_name == "circle" and color_name == "red") or cls_id in SPEED_LIMIT_CLASSES
        ):
            cls_id, conf, ocr_used = classify_speed_limit(
                roi, roi_strict, cls_id, conf, min_digit_conf=SPEED_OCR_MIN_DIGIT_CONF
            )
            if ocr_used:
                # citirea directa a cifrelor conteaza mai mult decat un
                # simplu vot CNN in istoricul tracker-ului (vezi
                # OCR_VOTE_BOOST mai sus) -- asa converge rapid la valoarea
                # corecta chiar daca au fost deja cateva cadre gresite de
                # la CNN inainte sa prindem un citit OCR clar
                conf = min(1.0, conf * OCR_VOTE_BOOST)

        if conf < cls_conf:
            if DEBUG_PRINT_REJECTIONS:
                print(f"[debug] RESPINS: CNN a zis '{label_for_class(raw_cnn_cls_id)}' "
                      f"({raw_cnn_conf*100:.0f}% brut -> {conf*100:.0f}% dupa penalizari) "
                      f"-- prag necesar {cls_conf*100:.0f}%. "
                      f"cutie={w}x{h}px forma={shape_name} culoare={color_name}")
            continue

        # --- 4) distanta pana la semn (adancime Z), din harta ZED ----------
        distance_m = estimate_distance_m(depth_map, (x1, y1, w, h))

        detections.append({
            "bbox": (x1, y1, w, h),
            "class_id": cls_id,
            "label_ro": label_for_class(cls_id),
            "confidence": conf,
            "yolo_confidence": float(yolo_conf_score),
            "shape": shape_name,
            "color": color_name,
            "is_small": is_small,
            "confirm_frames_needed": CONFIRM_FRAMES_FAR if is_small else CONFIRM_FRAMES_NEAR,
            "distance_m": distance_m,
        })

    detections.sort(key=lambda d: -(d["bbox"][2] * d["bbox"][3]))
    for i, d in enumerate(detections):
        d["position"] = i
    return detections


def draw_hybrid_detections(frame_bgr, detections):
    """Deseneaza chenarele + eticheta STABILA (venita din tracker, nu bruta)."""
    out = frame_bgr.copy()
    for det in detections:
        x, y, w, h = det["bbox"]
        color = (0, 200, 0) if det.get("locked") else (0, 220, 255)

        cv2.rectangle(out, (x, y), (x + w, y + h), color, 3)

        lock_tag = " [LOCK]" if det.get("locked") else ""
        distance_m = det.get("distance_m")
        distance_tag = f" - {distance_m:.2f}m" if distance_m is not None else " - ?m"
        text = f"{det['label_ro']} ({det['confidence']*100:.0f}%){distance_tag}{lock_tag}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(out, (x, max(0, y - th - 10)), (x + tw + 6, y), color, -1)
        cv2.putText(out, text, (x + 3, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return out


def debug_dump_distance_histogram(frame_bgr, depth_map, det, out_path):
    """Diagnostic vizual pt distanta: salveaza o imagine cu (1) cutia YOLO
    intreaga vs. zona INTERNA folosita efectiv la calculul adancimii, si
    (2) histograma valorilor de adancime din acea zona, cu percentila
    "apropiata" folosita ca reper, mediana simpla (pt comparatie) si
    rezultatul final afisat marcate cu linii verticale.

    Apelata din main() cand apesi tasta 'h' in timpul rularii -- vezi acolo.
    """
    import matplotlib
    matplotlib.use("Agg")   # fara fereastra separata -- doar salvam fisierul
    import matplotlib.pyplot as plt

    x, y, w, h = det["bbox"]
    mx, my = int(w * DISTANCE_BOX_MARGIN_RATIO), int(h * DISTANCE_BOX_MARGIN_RATIO)
    x0, y0 = max(0, x + mx), max(0, y + my)
    x1, y1 = min(depth_map.shape[1], x + w - mx), min(depth_map.shape[0], y + h - my)

    vis = frame_bgr.copy()
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 220, 255), 2)       # cutia YOLO INTREAGA
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 2)             # zona INTERNA (fara margine) folosita la adancime
    pad = 25
    y0c, y1c = max(0, y - pad), min(frame_bgr.shape[0], y + h + pad)
    x0c, x1c = max(0, x - pad), min(frame_bgr.shape[1], x + w + pad)
    crop_vis = vis[y0c:y1c, x0c:x1c]

    region = depth_map[y0:y1, x0:x1] if (x1 > x0 and y1 > y0) else np.array([])
    finite_mask = np.isfinite(region) & (region >= ZED_DEPTH_MIN_M) & (region <= ZED_DEPTH_MAX_M) if region.size else np.array([])
    valid = region[finite_mask] if region.size else np.array([])

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].imshow(cv2.cvtColor(crop_vis, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Galben = cutia YOLO intreaga\nRosu = zona folosita la calculul adancimii")
    axes[0].axis("off")

    if valid.size > 0:
        axes[1].hist(valid, bins=30, color="#4c72b0", edgecolor="white")
        near_estimate = float(np.percentile(valid, DISTANCE_NEAR_PERCENTILE))
        median = float(np.median(valid))
        axes[1].axvline(near_estimate, color="green", linestyle="--",
                         label=f"percentila {DISTANCE_NEAR_PERCENTILE} (reper 'apropiat') = {near_estimate:.2f}m")
        axes[1].axvline(median, color="orange", linestyle="--",
                         label=f"mediana simpla (pt comparatie) = {median:.2f}m")
        final = det.get("distance_m")
        if final is not None:
            axes[1].axvline(final, color="red", linewidth=2,
                             label=f"AFISAT pe ecran = {final:.2f}m")
        axes[1].set_xlabel("adancime citita (m)")
        axes[1].set_ylabel("numar de pixeli")
        axes[1].legend(fontsize=8, loc="upper right")
        axes[1].set_title(f"{valid.size} pixeli valizi din {finite_mask.size} in zona (rosie)")
    else:
        axes[1].text(0.5, 0.5, "Niciun pixel valid\nin zona esantionata\n(prea aproape / gaura totala)",
                      ha="center", va="center")
        axes[1].axis("off")

    mono = _estimate_distance_from_box_size_m(det["bbox"])
    subtitle = f"{det['label_ro']}"
    if mono is not None:
        subtitle += f"  |  estimare monoculara (din marimea cutiei) = {mono:.2f}m"
    fig.suptitle(subtitle)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)

# MAIN (camera) -- deschisa prin SDK-ul ZED, ca sa avem si harta de adancime

def open_zed_camera():
    """Deschide camera ZED 2 prin SDK-ul oficial (pyzed.sl), NU prin
    cv2.VideoCapture (acces UVC brut, cum era inainte) -- doar SDK-ul poate
    calcula harta de adancime (distanta pana la semn) din perechea stereo."""
    print("Pornim camera ZED 2 (prin SDK)...")
    zed = sl.Camera()

    init_params = sl.InitParameters()
    init_params.camera_resolution = ZED_RESOLUTION
    init_params.camera_fps = FRAME_FPS
    init_params.depth_mode = ZED_DEPTH_MODE
    init_params.coordinate_units = sl.UNIT.METER
    init_params.depth_minimum_distance = ZED_DEPTH_MIN_M
    init_params.depth_maximum_distance = ZED_DEPTH_MAX_M

    status = zed.open(init_params)
    if status != sl.ERROR_CODE.SUCCESS:
        print(f"Eroare: nu pot deschide camera ZED 2 ({status}). "
              "Verifica daca e conectata pe USB si daca alt proces n-o mai foloseste.")
        sys.exit(1)

    cam_info = zed.get_camera_information()
    res = cam_info.camera_configuration.resolution
    print(f"Camera ZED 2 pornita -- rezolutie pe ochi: {res.width}x{res.height} "
          f"@ {cam_info.camera_configuration.fps:.0f} FPS, mod adancime: {ZED_DEPTH_MODE}.")

    # citim distanta focala reala (px) din calibrare, o singura data, pt
    # estimarea monoculara de rezerva din estimate_distance_m()
    global _CAMERA_FOCAL_PX
    try:
        _CAMERA_FOCAL_PX = float(
            cam_info.camera_configuration.calibration_parameters.left_cam.fx
        )
        print(f"Distanta focala citita din calibrare: {_CAMERA_FOCAL_PX:.1f}px "
              "(folosita ca rezerva/verificare pt distanta).")
    except Exception:
        print("Atentie: nu am putut citi distanta focala din calibrare -- "
              "estimarea de rezerva (monoculara) pt distanta e dezactivata.")
        _CAMERA_FOCAL_PX = None

    return zed


def main():
    detector, classifier = load_models()
    zed = open_zed_camera()
    tracker = SignTracker()

    runtime_params = sl.RuntimeParameters()
    runtime_params.confidence_threshold = ZED_CONFIDENCE_THRESHOLD
    image_mat = sl.Mat()
    depth_mat = sl.Mat()

    prev_time = time.time()
    frame_idx = 0

    try:
        while True:
            if zed.grab(runtime_params) != sl.ERROR_CODE.SUCCESS:
                continue

            # imaginea stanga, DEJA rectificata de SDK (spre deosebire de
            # cv2.VideoCapture pe indexul brut, care dadea perechea stereo
            # nerectificata, taiata manual la jumatate)
            zed.retrieve_image(image_mat, sl.VIEW.LEFT)
            cadru_stang = cv2.cvtColor(image_mat.get_data(), cv2.COLOR_BGRA2BGR)

            # harta de adancime (metri), aliniata pixel-cu-pixel cu imaginea stanga
            zed.retrieve_measure(depth_mat, sl.MEASURE.DEPTH)
            depth_map = depth_mat.get_data()

            detectii_brute = detect_and_classify_hybrid(
                cadru_stang, detector, classifier, frame_idx=frame_idx, depth_map=depth_map,
            )
            frame_idx += 1
            detectii_stabile = tracker.update(detectii_brute)
            cadru_final = draw_hybrid_detections(cadru_stang, detectii_stabile)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            cv2.putText(cadru_final, f"FPS: {fps:.1f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow("Sistem Hibrid - YOLO + MobileNetV2", cadru_final)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('h') and detectii_stabile:
                # 'h' = salveaza un diagnostic vizual (cutie + zona folosita
                # + histograma adancimii) pt cel mai mare semn de pe ecran
                biggest = max(detectii_stabile, key=lambda d: d["bbox"][2] * d["bbox"][3])
                ts = time.strftime("%Y%m%d_%H%M%S")
                out_path = f"debug_distanta_{ts}.png"
                try:
                    debug_dump_distance_histogram(cadru_stang, depth_map, biggest, out_path)
                    print(f"Diagnostic distanta salvat: {out_path}")
                except Exception as e:
                    print(f"Nu am putut salva diagnosticul: {e}")
    finally:
        zed.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()