"""
Moduł narzędzi do wykrywania i klasyfikacji owoców na podstawie konturów i masek kolorów.

Zawiera funkcje do budowania masek HSV dla poszczególnych gatunków owoców,
oceny cech kształtu, tekstury i koloru oraz klasyfikacji wykrytych konturów.
"""

import math

import cv2
import numpy as np


fruits = ["Orange", "Apple", "Bannana"]

COLORMAP = {
    "Apple": (0, 0, 255),
    "Orange": (0, 165, 255),
    "Bannana": (0, 255, 255),
}

BROWNLOWER = np.array((5, 35, 20), dtype=np.uint8)
BROWNUPPER = np.array((28, 255, 210), dtype=np.uint8)

APPLEREDRANGES = ((0, 20), (160, 180))
ORANGERANGE = (5, 30)
BANANARANGE = (20, 40)

APPLEHUELOWER2 = np.array((160, 60, 35), dtype=np.uint8)
APPLEHUEUPPER2 = np.array((179, 255, 255), dtype=np.uint8)
ORANGEHUELOWER = np.array((5, 70, 50), dtype=np.uint8)
ORANGEHUEUPPER = np.array((30, 255, 255), dtype=np.uint8)


def buildMasks(hsvImg, ranges, showWindows=True):
    kernelClose = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernelOpen = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernelErode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    masks = {}

    for fruit in fruits:
        lower, upper, lower2, upper2 = ranges[fruit]
        # Budujemy bazową maskę dla danego owocu z głównego zakresu HSV.
        mask = cv2.inRange(hsvImg, lower, upper)
        if fruit == "Apple" and lower2 is not None and upper2 is not None:
            # Jabłko ma dwa zakresy czerwieni, więc łączymy je w jedną maskę.
            mask2 = cv2.inRange(hsvImg, lower2, upper2)
            mask = cv2.bitwise_or(mask, mask2)

        # Oczyszczamy maskę z drobnych szumów i dziur.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernelClose)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernelOpen)
        if fruit in ("Apple", "Orange"):
            # Dla jabłka i pomarańczy delikatnie zacieśniamy granice obiektu.
            mask = cv2.erode(mask, kernelErode, iterations=1)
        masks[fruit] = mask

    # Jeśli maski jabłka i pomarańczy nachodzą na siebie, rozdzielamy wspólne piksele.
    appleMask = masks["Apple"]
    orangeMask = masks["Orange"]
    overlap = cv2.bitwise_and(appleMask, orangeMask)

    if cv2.countNonZero(overlap) > 0:
        appleSeed = cv2.bitwise_and(appleMask, cv2.bitwise_not(orangeMask))
        orangeSeed = cv2.bitwise_and(orangeMask, cv2.bitwise_not(appleMask))

        if cv2.countNonZero(appleSeed) == 0:
            appleSeed = appleMask
        if cv2.countNonZero(orangeSeed) == 0:
            orangeSeed = orangeMask

    if showWindows:
        cv2.imshow("Apple Mask", masks["Apple"])
        cv2.imshow("Orange Mask", masks["Orange"])
        cv2.imshow("Bannana Mask", masks["Bannana"])

    return masks


def contourFillMask(contour, shapeHw):
    mask = np.zeros(shapeHw, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
    return mask


def tightClassRegion(fruitRoiMask, fillMask):
    classFill = cv2.bitwise_and(fruitRoiMask, fillMask)
    contours, _ = cv2.findContours(classFill, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, None

    bestContour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(bestContour) <= 0:
        return None, None, None

    rx, ry, rw, rh = cv2.boundingRect(bestContour)
    return bestContour, (rx, ry, rw, rh), classFill




def bandRatio(hsvRoi, fillMask, lower, upper):
    if hsvRoi.size == 0:
        return 0.0

    bandMask = cv2.inRange(hsvRoi, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8))
    overlap = cv2.bitwise_and(bandMask, fillMask)
    fillArea = cv2.countNonZero(fillMask)
    if fillArea == 0:
        return 0.0
    return cv2.countNonZero(overlap) / fillArea


def colorBandFeatures(hsvRoi, fillMask):
    if hsvRoi.size == 0:
        return 0.0, 0.0, 0.0

    redRatio = sum(bandRatio(hsvRoi, fillMask, (low, 40, 40), (high - 1, 255, 255)) for low, high in APPLEREDRANGES)
    orangeRatio = bandRatio(hsvRoi, fillMask, (ORANGERANGE[0], 70, 70), (ORANGERANGE[1], 255, 255))
    bananaRatio = bandRatio(hsvRoi, fillMask, (BANANARANGE[0], 70, 90), (BANANARANGE[1], 255, 255))
    return redRatio, orangeRatio, bananaRatio

def scoreFruit(fruit, overlapRatio, shareRatio, circularity, aspectRatio, hueScore):
    if fruit == "Apple":
        shapeScore = 0.65 * circularity + 0.35 * (1.0 - min(abs(aspectRatio - 1.0) / 1.7, 1.0))
        
        redRatio, orangeRatio, bananaRatio = hueScore
        colorScore = 1.10 * redRatio + 0.20 * min(redRatio, orangeRatio) - 0.85 * orangeRatio - 0.12 * bananaRatio
        return 0.28 * overlapRatio + 0.11 * shareRatio + 0.22 * shapeScore + 0.27 * colorScore

    if fruit == "Orange":
        shapeScore = 0.75 * circularity + 0.25 * (1.0 - min(abs(aspectRatio - 1.0) / 1.5, 1.0))
        
        redRatio, orangeRatio, bananaRatio = hueScore
        colorScore = 1.25 * orangeRatio + 0.15 * min(redRatio, orangeRatio) - 0.90 * redRatio - 0.12 * bananaRatio
        return 0.24 * overlapRatio + 0.08 * shareRatio + 0.20 * shapeScore   + 0.30 * colorScore

    elongation = min(max(aspectRatio - 1.0, 0.0) / 2.7, 1.0)
    shapeScore = 0.65 * elongation + 0.35 * (1.0 - circularity)
   
    redRatio, orangeRatio, bananaRatio = hueScore
    colorScore = 1.10 * bananaRatio - 0.45 * orangeRatio - 0.25 * redRatio
    return 0.36 * overlapRatio + 0.12 * shareRatio + 0.28 * shapeScore  + 0.14 * colorScore


def addDetection(detections, fruit, x, y, w, h, score):
    detections.append({
        "fruit": fruit,
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h),
        "score": float(score),
    })


def drawDetectionDetails(outputImg, x, y, w, h, label):
    infoy = max(18, y - 28)
    cv2.putText(outputImg, label, (x, infoy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(outputImg, f"({x}, {y}) {w}x{h}", (x, infoy + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def classifyContour(
    contour,
    hsvImg,
    masks,
    minArea,
    outputImg,
    detections,
    bestScoreThreshold=0.42,
    fallbackScoreThreshold=0.18,
    subAreaRatio=0.3,
    subScoreThreshold=0.25,
    debug=True,
):
    area = cv2.contourArea(contour)
    if area <= minArea:
        return False

    # Najpierw liczymy podstawowe cechy kształtu i wycinamy ROI z obrazu.
    perimeter = cv2.arcLength(contour, True)
    circularity = (4.0 * math.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    x, y, w, h = cv2.boundingRect(contour)
    fillMask = contourFillMask(contour - [x, y], (h, w))
    roiScores = {}
    overlapCounts = {}
    totalOverlap = 0

    for fruit in fruits:
        fruitRoi = masks[fruit][y:y + h, x:x + w]
        overlap = cv2.bitwise_and(fruitRoi, fillMask)
        overlapCount = cv2.countNonZero(overlap)
        overlapCounts[fruit] = overlapCount
        totalOverlap += overlapCount

    if totalOverlap == 0:
        return False

    # Jeśli kontur nie ma sensownego wypełnienia, nie ma czego klasyfikować.
    fillArea = cv2.countNonZero(fillMask)
    if fillArea == 0:
        return False

    aspectRatio = max(w, h) / max(1, min(w, h))
    hsvRoi = hsvImg[y:y + h, x:x + w]
    colorFeatures = colorBandFeatures(hsvRoi, fillMask)

    for fruit in fruits:
        overlapRatio = overlapCounts[fruit] / fillArea
        shareRatio = overlapCounts[fruit] / totalOverlap
        # Składamy kilka prostych sygnałów w jedną ocenę dla każdego owocu.
        roiScores[fruit] = scoreFruit(
            fruit,
            overlapRatio,
            shareRatio,
            circularity,
            aspectRatio,
            colorFeatures,
        )

    bestFruit = max(fruits, key=lambda fruit: roiScores[fruit])
    bestScore = roiScores[bestFruit]

    if bestScore >= bestScoreThreshold:
        color = COLORMAP[bestFruit]
        fruitRoiMask = masks[bestFruit][y:y + h, x:x + w]
        # Dla najlepszego dopasowania szukamy możliwie najciaśniejszego konturu klasy.
        tightContour, tightRect, tightMask = tightClassRegion(fruitRoiMask, fillMask)
        if tightRect is not None:
            rx, ry, rw, rh = tightRect
            globalx = x + rx
            globaly = y + ry
            tightArea = cv2.contourArea(tightContour) if tightContour is not None else area
            tightPerimeter = cv2.arcLength(tightContour, True) if tightContour is not None else perimeter
            cv2.rectangle(outputImg, (globalx, globaly), (globalx + rw, globaly + rh), color, 2)
            cv2.putText(outputImg, bestFruit, (globalx, globaly - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            if debug:
                cv2.putText(outputImg, f"Area: {int(tightArea)}", (globalx, globaly + rh + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                cv2.putText(outputImg, f"perimeter: {tightPerimeter:.2f}", (globalx, globaly + rh + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
                cv2.putText(outputImg, f"Circ: {circularity:.2f}", (globalx, globaly + rh + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
            addDetection(detections, bestFruit, globalx, globaly, rw, rh, bestScore)
        else:
            # Gdy nie uda się zawęzić konturu, rysujemy cały bounding box ROI.
            cv2.rectangle(outputImg, (x, y), (x + w, y + h), color, 2)
            cv2.putText(outputImg, bestFruit, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            addDetection(detections, bestFruit, x, y, w, h, bestScore)
            if debug:
                cv2.putText(outputImg, f"Area: {int(area)}", (x, y + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                cv2.putText(outputImg, f"perimeter: {perimeter:.2f}", (x, y + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
                cv2.putText(outputImg, f"Circ: {circularity:.2f}", (x, y + h + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
                cv2.putText(
                    outputImg,
                    f"A:{roiScores['Apple']:.2f} O:{roiScores['Orange']:.2f} B:{roiScores['Bannana']:.2f}",
                    ((x if tightRect is None else x + tightRect[0]), (y if tightRect is None else y + tightRect[1] + (tightRect[3] if tightRect else h) + 60)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (200, 200, 200),
                    1,
                )
        return True

    foundAny = False
    for fruit in fruits:
        fruitRoiMask = masks[fruit][y:y + h, x:x + w]
        # Szukamy także mniejszych fragmentów, jeśli jeden kontur zawiera kilka owoców.
        fruitContours, _ = cv2.findContours(fruitRoiMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for fruitContour in fruitContours:
            subArea = cv2.contourArea(fruitContour)
            if subArea <= minArea * subAreaRatio:
                continue

            fx, fy, fw, fh = cv2.boundingRect(fruitContour)
            subMask = fruitRoiMask[fy:fy + fh, fx:fx + fw]
            subScore = cv2.countNonZero(subMask) / max(1, fw * fh)

            if subScore <= subScoreThreshold:
                continue

            globalx = x + fx
            globaly = y + fy
            color = COLORMAP[fruit]
            cv2.rectangle(outputImg, (globalx, globaly), (globalx + fw, globaly + fh), color, 2)
            cv2.putText(outputImg, fruit, (globalx, globaly - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            if debug:
                drawDetectionDetails(outputImg, globalx, globaly, fw, fh, fruit)
            addDetection(detections, fruit, globalx, globaly, fw, fh, subScore)
            if debug:
                cv2.putText(outputImg, f"Area: {int(subArea)}", (globalx, globaly + fh + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
                cv2.putText(outputImg, f"Score: {subScore:.2f}", (globalx, globaly + fh + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
            foundAny = True

    if not foundAny and bestScore > fallbackScoreThreshold:
        # Awaryjnie oznaczamy ROI, jeśli wynik jest słabszy, ale nadal sensowny.
        color = COLORMAP[bestFruit]
        cv2.rectangle(outputImg, (x, y), (x + w, y + h), color, 2)
        cv2.putText(outputImg, bestFruit, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        if debug:
            drawDetectionDetails(outputImg, x, y, w, h, bestFruit)
        addDetection(detections, bestFruit, x, y, w, h, bestScore)
        if debug:
            cv2.putText(outputImg, f"Area: {int(area)}", (x, y + h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            cv2.putText(
                outputImg,
                f"A:{roiScores['Apple']:.2f} O:{roiScores['Orange']:.2f} B:{roiScores['Bannana']:.2f}",
                (x, y + h + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (200, 200, 200),
                1,
            )

    return True
