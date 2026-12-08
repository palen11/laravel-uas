# bandingkan_3_gambar.py
# Latihan modifikasi: membandingkan TIGA gambar menggunakan Cosine Similarity
import cv2
import numpy as np


def ekstrak_fitur(nama_file):
    gambar = cv2.imread(nama_file)
    if gambar is None:
        print("Gagal membaca", nama_file)
        exit()

    gambar = cv2.resize(gambar, (256, 256))
    hsv = cv2.cvtColor(gambar, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    fitur = hist.flatten()
    total = fitur.sum()
    if total == 0:
        return fitur
    return fitur / total


def cosine_similarity(a, b):
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


nama_gambar = ["gambar1.jpg", "gambar2.jpg", "gambar3.jpg"]
fitur_gambar = {nama: ekstrak_fitur(nama) for nama in nama_gambar}

print("=== HASIL PERBANDINGAN 3 GAMBAR (COSINE SIMILARITY) ===")
for i in range(len(nama_gambar)):
    for j in range(i + 1, len(nama_gambar)):
        g1 = nama_gambar[i]
        g2 = nama_gambar[j]
        skor = cosine_similarity(fitur_gambar[g1], fitur_gambar[g2])
        print(f"{g1} vs {g2} : {skor:.4f} ({skor * 100:.2f}%)")

print("\n=== CEK KEMIRIPAN DENGAN DIRI SENDIRI ===")
for nama in nama_gambar:
    skor_sendiri = cosine_similarity(fitur_gambar[nama], fitur_gambar[nama])
    print(f"{nama} vs {nama} : {skor_sendiri:.4f} ({skor_sendiri * 100:.2f}%)")