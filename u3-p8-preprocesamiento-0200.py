import math
import cv2
import numpy as np

print("Alejandra Rivera Valenzuela NC = 0200")

# Cargar clasificadores en cascada pre-entrenados
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eyes_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# Imagen solicitada
nombre_archivo = "yayoi_0200_k.JPG"
base = nombre_archivo.rsplit(".", 1)[0]

print(f"\n{'='*55}")
print(f"[0200] INICIANDO PROCESAMIENTO DE IMAGEN: {nombre_archivo}")
print(f"{'='*55}")

# 1. Carga en color y muestra
img = cv2.imread(nombre_archivo, cv2.IMREAD_COLOR)
if img is None:
    print(
        f"[0200] ERROR: No se encontró el archivo '{nombre_archivo}' en la carpeta."
    )
    raise SystemExit

print(f"[0200] Dimensiones (alto, ancho, canales): {img.shape}")
face_orig = img.copy()
cv2.imshow("0200 - Original (Color)", img)
cv2.waitKey(0)

# Canales aislados: Azul (B), Verde (G), Rojo (R)
img_azul = img.copy()
img_azul[:, :, 1] = 0
img_azul[:, :, 2] = 0
cv2.imshow("0200 - Canal Azul (blue channel)", img_azul)
cv2.waitKey(0)

img_verde = img.copy()
img_verde[:, :, 0] = 0
img_verde[:, :, 2] = 0
cv2.imshow("0200 - Canal Verde (green channel)", img_verde)
cv2.waitKey(0)

img_rojo = img.copy()
img_rojo[:, :, 0] = 0
img_rojo[:, :, 1] = 0
cv2.imshow("0200 - Canal Rojo (red channel)", img_rojo)
cv2.waitKey(0)

# 2. Versión en escala de grises (1 canal)
img_gray = cv2.imread(nombre_archivo, cv2.IMREAD_GRAYSCALE)
print(f"[0200] Escala de grises (alto, ancho): {img_gray.shape}")
cv2.imshow("0200 - Escala de Grises", img_gray)
cv2.waitKey(0)

# 3. Detección de rostro (rectángulo verde) y ojos (rectángulos blancos)
faces_detected = face_cascade.detectMultiScale(
    img_gray, scaleFactor=1.1, minNeighbors=5
)
print(f"[0200] Rostros detectados: {len(faces_detected)}")

img_deteccion = face_orig.copy()
x, y, w, h = 0, 0, 0, 0
angle = 0.0

if len(faces_detected) > 0:
    (x, y, w, h) = faces_detected[0]
    cv2.rectangle(img_deteccion, (x, y), (x + w, y + h), (0, 255, 0), 1)
    cv2.imshow("0200 - Rostro detectado", img_deteccion)
    cv2.waitKey(0)

    # Búsqueda de ojos dentro del rectángulo de la cara
    eyes = eyes_cascade.detectMultiScale(img_gray[y : y + h, x : x + w])
    print(f"[0200] Ojos detectados: {len(eyes)}")
    centros_ojos = []
    for ex, ey, ew, eh in eyes:
        cv2.rectangle(
            img_deteccion,
            (x + ex, y + ey),
            (x + ex + ew, y + ey + eh),
            (255, 255, 255),
            1,
        )
        centros_ojos.append((x + ex + ew // 2, y + ey + eh // 2))

    cv2.imshow("0200 - Rostro y ojos detectados", img_deteccion)
    cv2.waitKey(0)

    if len(centros_ojos) >= 2:
        ojo1, ojo2 = centros_ojos[0], centros_ojos[1]
        if ojo1[0] > ojo2[0]:
            ojo1, ojo2 = ojo2, ojo1
        dy = ojo2[1] - ojo1[1]
        dx = ojo2[0] - ojo1[0]
        angle = math.degrees(math.atan2(dy, dx))
else:
    print(
        "[0200] Aviso: No se detectó rostro con Haar Cascade; se usarán valores por defecto."
    )

# 4. Rotación afín (original vs rotated)
rows, cols = img_gray.shape[:2]
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
img_rotated = cv2.warpAffine(face_orig, M, (cols, rows))
print(f"[0200] Ángulo de rotación aplicado: {angle:.2f}°")

comparacion_rotacion = np.hstack((face_orig, img_rotated))
cv2.imshow("0200 - original vs rotated", comparacion_rotacion)
cv2.waitKey(0)

# 5. Recorte con padding (p) y guardado en 'crop.jpg'
p = 10
if len(faces_detected) > 0:
    y1 = max(0, y - p + 1)
    y2 = min(rows, y + h + p)
    x1 = max(0, x - p + 1)
    x2 = min(cols, x + w + p)
    img_crop = img_rotated[y1:y2, x1:x2]
    cv2.imwrite("crop.jpg", img_crop)
else:
    img_crop = img_rotated.copy()
    cv2.imwrite("crop.jpg", img_crop)

print(f"[0200] Recorte guardado en 'crop.jpg' con dimensiones: {img_crop.shape}")
cv2.imshow("0200 - Crop (recorte con padding)", img_crop)
cv2.waitKey(0)

# 6. Redimensionamiento e interpolaciones (cubic, lanczos, linear, area)
width = 300
height = 300
img_cubic = cv2.resize(
    img_crop, (width, height), interpolation=cv2.INTER_CUBIC
)
img_lanczos = cv2.resize(
    img_crop, (width, height), interpolation=cv2.INTER_LANCZOS4
)
img_linear = cv2.resize(
    img_crop, (width, height), interpolation=cv2.INTER_LINEAR
)
img_area = cv2.resize(
    img_crop, (width, height), interpolation=cv2.INTER_AREA
)

fila_superior = np.hstack((img_cubic, img_lanczos))
fila_inferior = np.hstack((img_linear, img_area))
mosaico_resize = np.vstack((fila_superior, fila_inferior))
cv2.imshow("0200 - cubic | lanczos | linear | area", mosaico_resize)
cv2.waitKey(0)

# 7. Normalización
norm_img = np.zeros((300, 300))
norm_img = cv2.normalize(img_linear, norm_img, 0, 255, cv2.NORM_MINMAX)
cv2.imshow("0200 - Normalizada", norm_img)
cv2.waitKey(0)

cv2.destroyAllWindows()
print("\n[0200] Proceso finalizado para yayoi_0200_k.JPG.")
print("Alejandra Rivera Valenzuela NC = 0200")