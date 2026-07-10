#!/bin/bash
# Script de verificare -- ruleaza-l PE MASINA (Jetson-ul de pe RC-Car), nu pe alt calculator.
# Nu instaleaza nimic, doar ITI SPUNE ce exista deja si ce lipseste.
# Rulare:  bash check_instalare.sh
# Trimite-mi tot ce apare in terminal dupa ce ruleaza, ca sa stiu exact ce trebuie instalat.

echo "=================================================="
echo " 0. Sistem de operare + arhitectura (important -- ROS2 Humble"
echo "    se instaleaza diferit pe Ubuntu 20.04 fata de 22.04)"
echo "=================================================="
cat /etc/os-release | grep -E "^(NAME|VERSION)="
echo "Arhitectura: $(uname -m)"
echo ""

echo "=================================================="
echo " 1. ROS2 -- e instalat pe masina asta?"
echo "=================================================="
if [ -d /opt/ros ]; then
    echo "OK  -- gasit /opt/ros, distributii instalate:"
    ls /opt/ros
    if [ -n "$ROS_DISTRO" ]; then
        echo "OK  -- ROS2 e activat in acest terminal: ROS_DISTRO=$ROS_DISTRO"
    else
        echo "ATENTIE -- ROS2 e instalat dar NU e activat in acest terminal."
        echo "          (de obicei trebuie: source /opt/ros/<nume>/setup.bash)"
    fi
else
    echo "LIPSA -- nu exista /opt/ros deloc, ROS2 nu e instalat pe masina asta."
fi
echo ""

echo "=================================================="
echo " 2. colcon (unealta cu care se compileaza pachetele ROS2)"
echo "=================================================="
if command -v colcon >/dev/null 2>&1; then
    echo "OK  -- colcon gasit: $(colcon version-check 2>/dev/null || echo 'instalat')"
else
    echo "LIPSA -- colcon nu e instalat"
fi
echo ""

echo "=================================================="
echo " 3. Workspace-ul vostru (Rc-Car/src) -- e deja compilat?"
echo "=================================================="
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/src/install/setup.bash" ]; then
    echo "OK  -- exista $SCRIPT_DIR/src/install/setup.bash (workspace-ul a fost compilat aici)"
else
    echo "LIPSA -- nu exista install/setup.bash in src/, workspace-ul nu a fost compilat (inca) pe masina asta"
fi
echo ""

echo "=================================================="
echo " 4. Python -- ce versiune foloseste ROS2 aici"
echo "=================================================="
python3 --version
echo ""

echo "=================================================="
echo " 5. Pachete Python de care are nevoie sistem_hibrid.py"
echo "=================================================="
check_py() {
    python3 -c "import $1" >/dev/null 2>&1 && echo "OK    -- $1" || echo "LIPSA -- $1  (pachet: $2)"
}
check_py "cv2" "opencv-python"
check_py "numpy" "numpy"
check_py "ultralytics" "ultralytics (YOLOv8)"
check_py "tensorflow" "tensorflow"
check_py "tf_keras" "tf_keras"
check_py "pyzed.sl" "ZED Python API (vine cu ZED SDK, NU e pe pip)"
check_py "cv_bridge" "cv_bridge (ros-<distro>-cv-bridge)"
check_py "rclpy" "rclpy (vine cu ROS2)"
echo ""

echo "=================================================="
echo " 6. ZED SDK (programul de baza, nu doar libraria de Python)"
echo "=================================================="
if [ -d /usr/local/zed ]; then
    echo "OK  -- gasit /usr/local/zed (ZED SDK e instalat)"
    if [ -f /usr/local/zed/bin/ZED_Diagnostic ]; then
        echo "     -- poti verifica separat camera cu: /usr/local/zed/bin/ZED_Diagnostic"
    fi
else
    echo "LIPSA -- nu exista /usr/local/zed, ZED SDK nu pare instalat"
fi
echo ""

echo "=================================================="
echo " GATA. Copiaza tot ce a aparut mai sus si trimite-mi-l."
echo "=================================================="
