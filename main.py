import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from fruitContour import buildMasks, classifyContour

# Podstawowe parametry kolorów dla owoców
defaultHSV = {
    "Apple": {
        "lower": (0, 95, 45),
        "upper": (15, 225, 230),
        "lower2": (111, 70, 35),
        "upper2": (179, 255, 255),
    },
    "Orange": {"lower": (5, 203, 45), "upper": (24, 255, 255)},
    "Bannana": {"lower": (21, 100, 150), "upper": (40, 255, 255)},
}

WINDOW_SUWAKI_OGOLNE = "Suwaki ogolne"
WINDOW_SUWAKI_BANAN = "Suwaki banan"
WINDOW_SUWAKI_POM = "Suwaki pomarancz"
WINDOW_SUWAKI_JABLKO = "Suwaki jablko"

kliknete_roi = None
klikniety_owoc = ""

aktualne_zdjecie = 0
liczba_zdjec = 10

def Skalowanie(obraz, max_szerokosc):
    wysokosc, szerokosc = obraz.shape[:2]

    if szerokosc <= max_szerokosc:
        return obraz

    skala = max_szerokosc / szerokosc
    obraz_scaled = cv2.resize(obraz, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    return obraz_scaled

def wczytaj_obraz(numer_zdjecia):
    sciezka = Path(f".\PiAOData\PiAOData\{numer_zdjecia:02d}.jpg") # ścieżla do edycji
    obraz = cv2.imread(str(sciezka))

    if obraz is None:
        print(f"Nie udało się wczytać {sciezka}")
        return None
    return Skalowanie(obraz, 500)


def nic(x):
    pass


# Tworzy suwaki dla Wszystkich mozliwych wartosci ktore mozna zmieniac w funkcjach seg_filtr_owoc (dlatego tak ich duzo)
def utworz_suwaki():
    for nazwa_okna, szerokosc in (
        (WINDOW_SUWAKI_OGOLNE, 320),
        (WINDOW_SUWAKI_BANAN, 320),
        (WINDOW_SUWAKI_POM, 320),
        (WINDOW_SUWAKI_JABLKO, 320),
    ):
        cv2.namedWindow(nazwa_okna, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(nazwa_okna, szerokosc, 280)

    cv2.moveWindow(WINDOW_SUWAKI_OGOLNE, 0, 0)
    cv2.moveWindow(WINDOW_SUWAKI_BANAN, 340, 0)
    cv2.moveWindow(WINDOW_SUWAKI_POM, 680, 0)
    cv2.moveWindow(WINDOW_SUWAKI_JABLKO, 1020, 0)

    # Parametry ogólne
    cv2.createTrackbar("blur", WINDOW_SUWAKI_OGOLNE, 5, 25, nic)
    cv2.createTrackbar("morph_open", WINDOW_SUWAKI_OGOLNE, 5, 25, nic)
    cv2.createTrackbar("morph_close", WINDOW_SUWAKI_OGOLNE, 13, 31, nic)


    # Banan    
    cv2.createTrackbar("banan_H_min", WINDOW_SUWAKI_BANAN, defaultHSV["Bannana"]["lower"][0], 179, nic)
    cv2.createTrackbar("banan_H_max", WINDOW_SUWAKI_BANAN, defaultHSV["Bannana"]["upper"][0], 179, nic)
    cv2.createTrackbar("banan_S_min", WINDOW_SUWAKI_BANAN, defaultHSV["Bannana"]["lower"][1], 255, nic)
    cv2.createTrackbar("banan_S_max", WINDOW_SUWAKI_BANAN, defaultHSV["Bannana"]["upper"][1], 255, nic)
    cv2.createTrackbar("banan_V_min", WINDOW_SUWAKI_BANAN, defaultHSV["Bannana"]["lower"][2], 255, nic)
    cv2.createTrackbar("banan_V_max", WINDOW_SUWAKI_BANAN, defaultHSV["Bannana"]["upper"][2], 255, nic)

    # Pomarańcza
    cv2.createTrackbar("pom_H_min", WINDOW_SUWAKI_POM, defaultHSV["Orange"]["lower"][0], 179, nic)
    cv2.createTrackbar("pom_H_max", WINDOW_SUWAKI_POM, defaultHSV["Orange"]["upper"][0], 179, nic)
    cv2.createTrackbar("pom_S_min", WINDOW_SUWAKI_POM, defaultHSV["Orange"]["lower"][1], 255, nic)
    cv2.createTrackbar("pom_S_max", WINDOW_SUWAKI_POM, defaultHSV["Orange"]["upper"][1], 255, nic)
    cv2.createTrackbar("pom_V_min", WINDOW_SUWAKI_POM, defaultHSV["Orange"]["lower"][2], 255, nic)
    cv2.createTrackbar("pom_V_max", WINDOW_SUWAKI_POM, defaultHSV["Orange"]["upper"][2], 255, nic)

    # Jabłko, zakres czerwieni 1
    cv2.createTrackbar("jab1_H_min", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["lower"][0], 179, nic)
    cv2.createTrackbar("jab1_H_max", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["upper"][0], 179, nic)
    cv2.createTrackbar("jab1_S_min", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["lower"][1], 255, nic)
    cv2.createTrackbar("jab1_S_max", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["upper"][1], 255, nic)
    cv2.createTrackbar("jab1_V_min", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["lower"][2], 255, nic)
    cv2.createTrackbar("jab1_V_max", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["upper"][2], 255, nic)

    # Jabłko, zakres czerwieni 2
    cv2.createTrackbar("jab2_H_min", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["lower2"][0], 179, nic)
    cv2.createTrackbar("jab2_H_max", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["upper2"][0], 179, nic)
    cv2.createTrackbar("jab2_S_min", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["lower2"][1], 255, nic)
    cv2.createTrackbar("jab2_S_max", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["upper2"][1], 255, nic)
    cv2.createTrackbar("jab2_V_min", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["lower2"][2], 255, nic)
    cv2.createTrackbar("jab2_V_max", WINDOW_SUWAKI_JABLKO, defaultHSV["Apple"]["upper2"][2], 255, nic)

    # Floor, aby odrzucić male kontury będace szumem, a nie prawdziwymi owocami
    cv2.createTrackbar("min_pole", WINDOW_SUWAKI_OGOLNE, 1000, 10000, nic)

# Pobieraz wartość z suwakuw (hsv odpowieniego owoca)
def pobierz_zakres(prefix, okno):
    h_min = cv2.getTrackbarPos(f"{prefix}_H_min", okno)
    h_max = cv2.getTrackbarPos(f"{prefix}_H_max", okno)
    s_min = cv2.getTrackbarPos(f"{prefix}_S_min", okno)
    s_max = cv2.getTrackbarPos(f"{prefix}_S_max", okno)
    v_min = cv2.getTrackbarPos(f"{prefix}_V_min", okno)
    v_max = cv2.getTrackbarPos(f"{prefix}_V_max", okno)

    dolny = np.array([h_min, s_min, v_min])
    gorny = np.array([h_max, s_max, v_max])

    return dolny, gorny


# pobiera wartosc blura i do kernela (tylko nieparzystą)
def pobierz_nieparzysty(nazwa, okno, domyslna=3):
    wartosc = cv2.getTrackbarPos(nazwa, okno)

    if wartosc < 1:
        wartosc = domyslna

    if wartosc % 2 == 0:
        wartosc += 1

    return wartosc


def pobierz_zakresy_owocow():
    return {
        "Bannana": (
            *pobierz_zakres("banan", WINDOW_SUWAKI_BANAN),
            None,
            None,
        ),
        "Orange": (
            *pobierz_zakres("pom", WINDOW_SUWAKI_POM),
            None,
            None,
        ),
        "Apple": (
            *pobierz_zakres("jab1", WINDOW_SUWAKI_JABLKO),
            *pobierz_zakres("jab2", WINDOW_SUWAKI_JABLKO),
        ),
    }

def mouse_callback(event, x, y, flags, param):
    global kliknete_roi, klikniety_owoc

    if event == cv2.EVENT_LBUTTONDOWN:
        for det in clicked_detections:
            if (det["x"] <= x <= det["x"] + det["w"]
                and det["y"] <= y <= det["y"] + det["h"]):

                kliknete_roi = obraz[det["y"]:det["y"] + det["h"],
                                    det["x"]:det["x"] + det["w"]].copy()

                klikniety_owoc = det["fruit"]
                break

obraz = wczytaj_obraz(aktualne_zdjecie)
if obraz is None:
    exit()
utworz_suwaki()
counted = False

cv2.namedWindow("Obraz")
cv2.setMouseCallback("Obraz", mouse_callback)

while True:
    blur = pobierz_nieparzysty("blur", WINDOW_SUWAKI_OGOLNE, 5)
    obraz_blur = cv2.GaussianBlur(obraz, (blur, blur), 0)
    obraz_hsv = cv2.cvtColor(obraz_blur, cv2.COLOR_BGR2HSV)

    zakresy = pobierz_zakresy_owocow()
    masks = buildMasks(obraz_hsv, zakresy, showWindows=False)
    maska_banan = masks["Bannana"]
    maska_pomarancz = masks["Orange"]
    maska_jablko = masks["Apple"]

    obraz_kontury = obraz.copy()

    min_pole = cv2.getTrackbarPos("min_pole", WINDOW_SUWAKI_OGOLNE)
    detections = []
    maska_wszystko = cv2.bitwise_or(cv2.bitwise_or(maska_banan, maska_pomarancz), maska_jablko)
    kontury, _ = cv2.findContours(maska_wszystko, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for kontur in kontury:
        classifyContour(kontur, obraz_hsv, masks, min_pole, obraz_kontury, detections)
    clicked_detections = detections.copy()
    if not counted:
        print(f"Obraz: {aktualne_zdjecie:02d}.jpg")
        print("Wykryte owoce:")
        print(f"\tBanany: {sum(1 for d in detections if d['fruit'] == 'Bannana')}")
        print(f"\tPomarańcze: {sum(1 for d in detections if d['fruit'] == 'Orange')}")
        print(f"\tJabłka: {sum(1 for d in detections if d['fruit'] == 'Apple')}")
        print(f"\tIlość wszystkich owoców: {sum(1 for d in detections)}")
        print("-----------------------------------")
        counted = True
    cv2.imshow("Obraz", obraz_kontury)
    cv2.imshow("Maska banan", maska_banan)
    cv2.imshow("Maska pomarancz", maska_pomarancz)
    cv2.imshow("Maska jablko", maska_jablko)

    if kliknete_roi is not None:
        roi_rgb = cv2.cvtColor(kliknete_roi, cv2.COLOR_BGR2RGB)
        plt.figure("Histogram ROI")
        plt.clf()

        for i, color in enumerate(("r", "g", "b")):
            hist = cv2.calcHist([roi_rgb], [i], None, [256], [0, 256])
            plt.plot(hist, color=color)

        plt.title(f"Histogram kanałów RGB - {klikniety_owoc}")
        plt.xlabel("Wartość")
        plt.ylabel("Liczba pikseli")

        plt.show(block=False)
        plt.pause(0.01)

        kliknete_roi = None

    key = cv2.waitKeyEx(30)

    if key in [27, ord("q")]: # 27 = ESC
        break

    # strzałka w prawo
    elif key == 2555904:
        aktualne_zdjecie = (aktualne_zdjecie + 1) % liczba_zdjec
        obraz = wczytaj_obraz(aktualne_zdjecie)

        plt.close("Histogram ROI")

        counted = False
        kliknete_roi = None

    # strzałka w lewo
    elif key == 2424832:
        aktualne_zdjecie = (aktualne_zdjecie - 1) % liczba_zdjec
        obraz = wczytaj_obraz(aktualne_zdjecie)

        plt.close("Histogram ROI")

        counted = False
        kliknete_roi = None

cv2.destroyAllWindows()