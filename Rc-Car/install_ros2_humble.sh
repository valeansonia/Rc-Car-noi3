#!/bin/bash
# Instaleaza ROS2 Humble + uneltele de care avem nevoie pt nodul de
# detectie a semnelor (colcon, cv_bridge, pytest).
#
# RULEAZA-L PE JETSON (masina), nu pe alt calculator. Foloseste "sudo",
# deci iti va cere parola ta de pe Jetson.
#
# Rulare:  bash install_ros2_humble.sh
set -e

# --- 0. Verificare de siguranta: ROS2 Humble e facut oficial pentru
#     Ubuntu 22.04 (nume de cod "jammy"). Daca masina are alta versiune,
#     ne oprim aici -- comenzile de mai jos NU merg garantat pe alta
#     versiune, mai bine ne oprim decat sa stricam ceva.
UBUNTU_CODENAME=$(. /etc/os-release && echo "$VERSION_CODENAME")
if [ "$UBUNTU_CODENAME" != "jammy" ]; then
    echo "STOP: acest script e facut pentru Ubuntu 22.04 (jammy)."
    echo "      Masina asta are: $UBUNTU_CODENAME"
    echo "      Trimite-mi rezultatul lui 'cat /etc/os-release' inainte sa continuam,"
    echo "      ca sa-ti dau comenzile corecte pt versiunea voastra."
    exit 1
fi

echo "== Ubuntu 22.04 (jammy) confirmat, continuam =="

echo "== 1. Activam suportul pt UTF-8 (cerut de ROS2) =="
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

echo "== 2. Adaugam sursa oficiala ROS2 (repo-ul de unde se instaleaza) =="
sudo apt install -y software-properties-common curl
sudo add-apt-repository universe -y
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $UBUNTU_CODENAME main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

echo "== 3. Instalam ROS2 Humble (partea 'desktop' -- include rviz, exemple etc.) =="
sudo apt update
sudo apt install -y ros-humble-desktop

echo "== 4. Instalam colcon (compilatorul de pachete ROS2) =="
sudo apt install -y python3-colcon-common-extensions

echo "== 5. Instalam cv_bridge (translator intre imagini ROS si OpenCV) =="
sudo apt install -y ros-humble-cv-bridge

echo "== 6. Instalam pytest (pt testele cerute in PDF) =="
sudo apt install -y python3-pytest

echo "== 7. Activam ROS2 automat la fiecare terminal nou =="
if ! grep -q "source /opt/ros/humble/setup.bash" ~/.bashrc; then
    echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
    echo "Am adaugat activarea ROS2 in ~/.bashrc (efect DUPA ce deschizi un terminal nou)."
else
    echo "Era deja adaugat in ~/.bashrc, nu mai adaug o data."
fi

echo ""
echo "================================================================"
echo " GATA. Inchide si redeschide terminalul (sau ruleaza:"
echo "   source /opt/ros/humble/setup.bash"
echo " ) si verifica cu:"
echo "   ros2 --version"
echo "================================================================"
