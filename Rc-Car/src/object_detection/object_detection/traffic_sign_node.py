# traffic_sign_node.py
#
# Nod ROS2 care ruleaza pipeline-ul de detectie a semnelor de circulatie
# (sistem_hibrid.py, testat separat pe laptop) si publica rezultatul pe
# topicul /traffic_signs, ca sa poata fi folosit de alte noduri (viteza,
# directie) fara ca ele sa stie nimic despre camera ZED, YOLO sau CNN.
#
# De ce deschidem camera ZED direct prin SDK-ul pyzed (ca in sistem_hibrid.py)
# si NU prin topicul /ZEDcam/image_raw (folosit de lateral_control): topicul
# ala venea de la usb_cam, care trateaza ZED-ul ca pe o camera 2D obisnuita
# si NU calculeaza harta de adancime. Fara harta de adancime nu putem
# calcula distanta reala pana la semn (vezi estimate_distance_m in
# sistem_hibrid.py).
#
# Consecinta: camera fizica poate fi deschisa de UN SINGUR proces odata, deci
# acest nod NU mai poate rula in acelasi timp cu instanta ZEDcam (usb_cam)
# din lateral_control.launch.py -- s-ar bate pe cameria. Solutia: acest nod
# devine SINGURUL care deschide camera, si el insusi RE-PUBLICA imaginea
# stanga (VIEW.LEFT) pe /ZEDcam/image_raw, ca sa continue s-o primeasca
# in_lane_positioning/lane_information, exact ca inainte -- doar sursa
# imaginii se schimba, nu si topicul/formatul. Harta de adancime (care are
# nevoie de AMBII ochi, calculata intern de SDK) ramane doar aici, folosita
# intern pt distanta la semne -- linia de scanare (line detection) nu are
# nevoie de ea, deci nu se publica separat.
import os
import sys

# Folderul unde stau sistem_hibrid.py, sign_detector.py, gtsrb_labels.py si
# modelele (.pt / .h5) -- codul de detectie foloseste cai RELATIVE la acest
# folder (ex. "yolov8_semne.pt"), asa ca facem chdir() acolo, nu doar
# sys.path. Poate fi suprascris cu variabila de mediu TRAFFIC_SIGN_DETECTION_DIR
# (setata din launch file) daca structura de foldere difera pe alt calculator.
DEFAULT_DETECTION_DIR = os.path.expanduser(
    "~/Rusu_Alexandra_Maria/rc-car/Rc-Car-Chimera/Rc-Car"
)
_detection_dir = os.environ.get("TRAFFIC_SIGN_DETECTION_DIR", DEFAULT_DETECTION_DIR)
if os.path.isdir(_detection_dir):
    if _detection_dir not in sys.path:
        sys.path.insert(0, _detection_dir)
    os.chdir(_detection_dir)

import rclpy
from rclpy.node import Node
from std_msgs.msg import Header
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from traffic_sign_msgs.msg import TrafficSign, TrafficSignArray

import cv2
import pyzed.sl as sl

import sistem_hibrid as sh


class TrafficSignNode(Node):

    def __init__(self):
        super().__init__('traffic_sign_node')

        self.declare_parameter('debug_display', False)
        self.debug_display = self.get_parameter('debug_display').value

        self.get_logger().info(f"Incarcam modelele din: {_detection_dir}")
        self.detector, self.classifier = sh.load_models()
        self.zed = sh.open_zed_camera()
        self.tracker = sh.SignTracker()

        self.runtime_params = sl.RuntimeParameters()
        self.runtime_params.confidence_threshold = sh.ZED_CONFIDENCE_THRESHOLD
        self.image_mat = sl.Mat()
        self.depth_mat = sl.Mat()
        self.frame_idx = 0

        self.publisher = self.create_publisher(TrafficSignArray, '/traffic_signs', 10)

        # re-publicam imaginea stanga pe /ZEDcam/image_raw -- acelasi topic
        # pe care il astepta deja in_lane_positioning/lane_information de la
        # usb_cam, ca line detection sa continue sa functioneze neschimbat,
        # chiar daca acum camera fizica e deschisa doar aici
        self.bridge = CvBridge()
        self.image_publisher = self.create_publisher(Image, '/ZEDcam/image_raw', 10)

        # perioada calculata din FPS-ul configurat in sistem_hibrid.py, ca
        # sa nu incercam sa citim cadre mai repede decat poate camera
        period_s = 1.0 / float(getattr(sh, 'FRAME_FPS', 15))
        self.timer = self.create_timer(period_s, self._on_timer)

        self.get_logger().info("Nod de detectie semne pornit, public pe /traffic_signs")

    def destroy_node(self):
        self.zed.close()
        if self.debug_display:
            cv2.destroyAllWindows()
        super().destroy_node()

    def _on_timer(self):
        if self.zed.grab(self.runtime_params) != sl.ERROR_CODE.SUCCESS:
            return

        self.zed.retrieve_image(self.image_mat, sl.VIEW.LEFT)
        frame_bgr = cv2.cvtColor(self.image_mat.get_data(), cv2.COLOR_BGRA2BGR)

        stamp = self.get_clock().now().to_msg()
        img_msg = self.bridge.cv2_to_imgmsg(frame_bgr, encoding='bgr8')
        img_msg.header.stamp = stamp
        img_msg.header.frame_id = "zed_left_camera"
        self.image_publisher.publish(img_msg)

        self.zed.retrieve_measure(self.depth_mat, sl.MEASURE.DEPTH)
        depth_map = self.depth_mat.get_data()

        raw_detections = sh.detect_and_classify_hybrid(
            frame_bgr, self.detector, self.classifier,
            frame_idx=self.frame_idx, depth_map=depth_map,
        )
        self.frame_idx += 1
        stable_detections = self.tracker.update(raw_detections)

        self._publish(stable_detections)

        if self.debug_display:
            frame_out = sh.draw_hybrid_detections(frame_bgr, stable_detections)
            cv2.imshow("traffic_sign_node - debug", frame_out)
            cv2.waitKey(1)

    def _publish(self, detections):
        # pozitia 0 = cel mai apropiat. Sortam dupa distanta_m cand o avem
        # (mult mai fiabila decat marimea cutiei, vezi tot lucrul de
        # calibrare stereo+monocular din sistem_hibrid.py); pt semnele fara
        # o distanta valida (inca neconfirmata), le trecem la coada, ordonate
        # dupa cutia cea mai mare (aproximeaza "mai aproape" cand nu avem altceva).
        def sort_key(d):
            dist = d.get("distance_m")
            if dist is not None:
                return (0, dist)
            _, _, w, h = d["bbox"]
            return (1, -(w * h))

        ordered = sorted(detections, key=sort_key)

        msg = TrafficSignArray()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "zed_left_camera"

        for position, d in enumerate(ordered):
            sign = TrafficSign()
            sign.label = d["label_ro"]
            sign.class_id = int(d["class_id"])
            sign.confidence = float(d["confidence"])
            sign.distance_m = float(d["distance_m"]) if d.get("distance_m") is not None else -1.0
            sign.position = position
            msg.signs.append(sign)

        self.publisher.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TrafficSignNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
