# Un singur semn de circulatie detectat intr-un cadru.

string label            # eticheta in romana, ex "Limita 80 km/h", "STOP", "Cedeaza trecerea"
int32 class_id           # id-ul clasei GTSRB (vezi gtsrb_labels.py in Rc-Car/);
                          # negativ = viteza citita direct prin OCR, care nu exista ca clasa GTSRB
                          # (conventie: class_id = -viteza, deci -90 inseamna "Limita 90 km/h")
float32 confidence       # incredere finala a clasificarii, intre 0.0 si 1.0
float32 distance_m       # distanta estimata pana la semn, in metri (camera stereo ZED + rezerva monoculara)
int32 position           # rang dupa distanta in cadrul curent: 0 = cel mai apropiat semn
