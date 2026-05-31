import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def Skalowanie(obraz, max_szerokosc):
    wysokosc, szerokosc = obraz.shape[:2]

    if szerokosc <= max_szerokosc:
        return obraz

    skala = max_szerokosc / szerokosc
    obraz_scaled = cv2.resize(obraz, None, fx=skala, fy=skala, interpolation=cv2.INTER_AREA)
    return obraz_scaled


def seg_filtr_banan(obraz):
    blur = pobierz_nieparzysty('blur', 5)
    obraz_GB = cv2.GaussianBlur(obraz, (blur, blur),
                                0)  # (blur,blur) - rozmiar rozmycia im wieksze to wieksze rozmycie bdz; wart tylko niie parzyste
    obraz_hsv = cv2.cvtColor(obraz_GB, cv2.COLOR_BGR2HSV)
    dol_zolty, gora_zolty = pobierz_zakres("banan")

    maskab = cv2.inRange(obraz_hsv, dol_zolty, gora_zolty)

    start_rozmiar = pobierz_nieparzysty("morph_open", 5)
    koniec_rozmiar = pobierz_nieparzysty("morph_close", 13)

    kernel_start = np.ones((start_rozmiar, start_rozmiar), np.uint8)
    kernel_koniec = np.ones((koniec_rozmiar, koniec_rozmiar), np.uint8)

    maskab = cv2.morphologyEx(maskab, cv2.MORPH_OPEN, kernel_start)
    maskab = cv2.morphologyEx(maskab, cv2.MORPH_CLOSE, kernel_koniec)
    return maskab


def seg_filtr_pomarancz(obraz):
    blur = pobierz_nieparzysty('blur', 5)
    obraz_GB = cv2.GaussianBlur(obraz, (blur, blur), 0)
    obraz_hsv = cv2.cvtColor(obraz_GB, cv2.COLOR_BGR2HSV)

    dol_pomarancz, gora_pomarancz = pobierz_zakres("pom")

    maskap = cv2.inRange(obraz_hsv, dol_pomarancz, gora_pomarancz)

    start_rozmiar = pobierz_nieparzysty("morph_open", 5)
    koniec_rozmiar = pobierz_nieparzysty("morph_close", 13)

    kernel_start = np.ones((start_rozmiar, start_rozmiar), np.uint8)
    kernel_koniec = np.ones((koniec_rozmiar, koniec_rozmiar), np.uint8)

    maskap = cv2.morphologyEx(maskap, cv2.MORPH_OPEN, kernel_start)
    maskap = cv2.morphologyEx(maskap, cv2.MORPH_CLOSE, kernel_koniec)

    return maskap


def seg_filtr_jablko(obraz):
    blur = pobierz_nieparzysty("blur", 5)
    obraz_GB = cv2.GaussianBlur(obraz, (blur, blur), 0)
    obraz_hsv = cv2.cvtColor(obraz_GB, cv2.COLOR_BGR2HSV)

    dol_czerwony_1, gora_czerwony_1 = pobierz_zakres("jab1")
    dol_czerwony_2, gora_czerwony_2 = pobierz_zakres("jab2")

    maskaj_1 = cv2.inRange(obraz_hsv, dol_czerwony_1, gora_czerwony_1)
    maskaj_2 = cv2.inRange(obraz_hsv, dol_czerwony_2, gora_czerwony_2)

    maskaj = cv2.bitwise_or(maskaj_1,
                            maskaj_2)  # funkcja bitwise_or operacja logiczna na pikselach czyli połączenie dwóch masek.

    start_rozmiar = pobierz_nieparzysty("morph_open", 5)
    koniec_rozmiar = pobierz_nieparzysty("morph_close", 13)

    kernel_start = np.ones((start_rozmiar, start_rozmiar), np.uint8)
    kernel_koniec = np.ones((koniec_rozmiar, koniec_rozmiar), np.uint8)

    maskaj = cv2.morphologyEx(maskaj, cv2.MORPH_OPEN, kernel_start)
    maskaj = cv2.morphologyEx(maskaj, cv2.MORPH_CLOSE, kernel_koniec)

    return maskaj


def nic(x):
    pass


# Tworzy suwaki dla Wszystkich mozliwych wartosci ktore mozna zmieniac w funkcjach seg_filtr_owoc (dlatego tak ich duzo)
def utworz_suwaki():
    cv2.namedWindow("Suwaki", cv2.WINDOW_NORMAL)

    # Parametry ogólne
    cv2.createTrackbar("blur", "Suwaki", 5, 25, nic)
    cv2.createTrackbar("morph_open", "Suwaki", 5, 25, nic)
    cv2.createTrackbar("morph_close", "Suwaki", 13, 31, nic)

    # Banan
    cv2.createTrackbar("banan_H_min", "Suwaki", 23, 179, nic)
    cv2.createTrackbar("banan_H_max", "Suwaki", 36, 179, nic)
    cv2.createTrackbar("banan_S_min", "Suwaki", 45, 255, nic)
    cv2.createTrackbar("banan_S_max", "Suwaki", 255, 255, nic)
    cv2.createTrackbar("banan_V_min", "Suwaki", 80, 255, nic)
    cv2.createTrackbar("banan_V_max", "Suwaki", 255, 255, nic)

    # Pomarańcza
    cv2.createTrackbar("pom_H_min", "Suwaki", 9, 179, nic)
    cv2.createTrackbar("pom_H_max", "Suwaki", 17, 179, nic)
    cv2.createTrackbar("pom_S_min", "Suwaki", 120, 255, nic)
    cv2.createTrackbar("pom_S_max", "Suwaki", 255, 255, nic)
    cv2.createTrackbar("pom_V_min", "Suwaki", 80, 255, nic)
    cv2.createTrackbar("pom_V_max", "Suwaki", 255, 255, nic)

    # Jabłko, zakres czerwieni 1
    cv2.createTrackbar("jab1_H_min", "Suwaki", 0, 179, nic)
    cv2.createTrackbar("jab1_H_max", "Suwaki", 10, 179, nic)
    cv2.createTrackbar("jab1_S_min", "Suwaki", 70, 255, nic)
    cv2.createTrackbar("jab1_S_max", "Suwaki", 255, 255, nic)
    cv2.createTrackbar("jab1_V_min", "Suwaki", 50, 255, nic)
    cv2.createTrackbar("jab1_V_max", "Suwaki", 255, 255, nic)

    # Jabłko, zakres czerwieni 2
    cv2.createTrackbar("jab2_H_min", "Suwaki", 165, 179, nic)
    cv2.createTrackbar("jab2_H_max", "Suwaki", 179, 179, nic)
    cv2.createTrackbar("jab2_S_min", "Suwaki", 70, 255, nic)
    cv2.createTrackbar("jab2_S_max", "Suwaki", 255, 255, nic)
    cv2.createTrackbar("jab2_V_min", "Suwaki", 50, 255, nic)
    cv2.createTrackbar("jab2_V_max", "Suwaki", 255, 255, nic)

    # Floor aby odrzucić male kontury będace szumem, a nie prawdziwymi owocami
    cv2.createTrackbar("min_pole", "Suwaki", 500, 10000, nic)

# Pobieraz wartość z suwakuw (hsv odpowieniego owoca)
def pobierz_zakres(prefix):
    h_min = cv2.getTrackbarPos(f"{prefix}_H_min", "Suwaki")
    h_max = cv2.getTrackbarPos(f"{prefix}_H_max", "Suwaki")
    s_min = cv2.getTrackbarPos(f"{prefix}_S_min", "Suwaki")
    s_max = cv2.getTrackbarPos(f"{prefix}_S_max", "Suwaki")
    v_min = cv2.getTrackbarPos(f"{prefix}_V_min", "Suwaki")
    v_max = cv2.getTrackbarPos(f"{prefix}_V_max", "Suwaki")

    dolny = np.array([h_min, s_min, v_min])
    gorny = np.array([h_max, s_max, v_max])

    return dolny, gorny


# pobiera wartosc blura i do kernela (tylko nieparzystą)
def pobierz_nieparzysty(nazwa, domyslna=3):
    wartosc = cv2.getTrackbarPos(nazwa, "Suwaki")

    if wartosc < 1:
        wartosc = domyslna

    if wartosc % 2 == 0:
        wartosc += 1

    return wartosc

def wykryj_kontury_i_opisz(obraz, maska, nazwa, kolor):
    min_pole = cv2.getTrackbarPos("min_pole", "Suwaki")

    kontury, _ = cv2.findContours(maska, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for kontur in kontury:
        pole = cv2.contourArea(kontur)

        """Dla np. min_pole = 500 mamy 120000 > 500 -> zostaw banana... , 40 < 500 -> wyrzuć szum"""

        if pole < min_pole:
            continue

        obwod = cv2.arcLength(kontur, True)

        if obwod == 0:
            continue

        okraglosc = 4 * np.pi * pole / (obwod ** 2)

        x, y, w, h = cv2.boundingRect(kontur)

        # Rysowanie na obrazie
        cv2.drawContours(obraz, [kontur], -1, kolor, 2)
        cv2.rectangle(obraz, (x, y), (x + w, y + h), kolor, 2)

        tekst = f"{nazwa}: P={int(pole)} O={int(obwod)} C={okraglosc:.2f}"
        cv2.putText(obraz, tekst, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, kolor, 2)



sciezka = Path(r"D:\pythonProject11\images\05.jpg") #SCIEZKA - TODO (SZYMON,PAWEL) - FOREM PO OBRAZACH

obraz = cv2.imread(str(sciezka))
if obraz is None:
    print("Nie udało się wczytać obrazu!")
    print("Sprawdzana ścieżka:", sciezka)
    exit()
obraz = Skalowanie(obraz, 900)
utworz_suwaki()
while True:
    maska_banan = seg_filtr_banan(obraz)
    maska_pomarancz = seg_filtr_pomarancz(obraz)
    maska_jablko = seg_filtr_jablko(obraz)

    obraz_kontury = obraz.copy()

    wykryj_kontury_i_opisz(obraz_kontury, maska_banan, "banan", (0, 255, 255))
    wykryj_kontury_i_opisz(obraz_kontury, maska_pomarancz, "pomarancz", (0, 165, 255))
    wykryj_kontury_i_opisz(obraz_kontury, maska_jablko, "jablko", (0, 0, 255))

    cv2.imshow("Obraz", obraz_kontury)
    cv2.imshow("Maska banan", maska_banan)
    cv2.imshow("Maska pomarancz", maska_pomarancz)
    cv2.imshow("Maska jablko", maska_jablko)

    key = cv2.waitKey(30) & 0xFF

    if key == ord("q"):
        break

cv2.destroyAllWindows()