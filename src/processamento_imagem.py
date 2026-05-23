# ============================================================
# PRÉ-PROCESSAMENTO DE IMAGENS COM OPENCV
# ============================================================

# ============================================================
# 1. IMPORTAÇÃO DAS BIBLIOTECAS
# ============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# ============================================================
# 2. CRIAÇÃO DA PASTA DE RESULTADOS
# ============================================================

os.makedirs("../resultados", exist_ok=True)


# ============================================================
# 3. CARREGAMENTO DA IMAGEM
# ============================================================

imagem_bgr = cv2.imread("../imagens/peca.png")

if imagem_bgr is None:
    print("Erro ao carregar a imagem.")
    exit()

print("Imagem carregada com sucesso.")


# ============================================================
# 4. CONVERSÃO BGR -> RGB
# ============================================================

imagem_rgb = cv2.cvtColor(
    imagem_bgr,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# 5. PROPRIEDADES DA IMAGEM
# ============================================================

altura = imagem_bgr.shape[0]
largura = imagem_bgr.shape[1]
canais = imagem_bgr.shape[2]

print("\n===== PROPRIEDADES DA IMAGEM =====")

print(f"Altura: {altura} pixels")
print(f"Largura: {largura} pixels")
print(f"Canais: {canais}")

print(f"Tipo de dados: {imagem_bgr.dtype}")

print(f"Valor mínimo: {imagem_bgr.min()}")
print(f"Valor máximo: {imagem_bgr.max()}")


# ============================================================
# 6. ESCALA DE CINZA
# ============================================================

imagem_cinza = cv2.cvtColor(
    imagem_bgr,
    cv2.COLOR_BGR2GRAY
)


# ============================================================
# 7. SUAVIZAÇÃO
# ============================================================

imagem_suavizada = cv2.GaussianBlur(
    imagem_cinza,
    (5,5),
    0
)


# ============================================================
# 8. LIMIARIZAÇÃO SIMPLES
# ============================================================

_, limiar_simples = cv2.threshold(
    imagem_suavizada,
    127,
    255,
    cv2.THRESH_BINARY
)


# ============================================================
# 9. LIMIARIZAÇÃO OTSU
# ============================================================

_, limiar_otsu = cv2.threshold(
    imagem_suavizada,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)


# ============================================================
# 10. SALVANDO RESULTADOS
# ============================================================

cv2.imwrite(
    "../resultados/imagem_cinza.jpg",
    imagem_cinza
)

cv2.imwrite(
    "../resultados/imagem_suavizada.jpg",
    imagem_suavizada
)

cv2.imwrite(
    "../resultados/limiar_simples.jpg",
    limiar_simples
)

cv2.imwrite(
    "../resultados/limiar_otsu.jpg",
    limiar_otsu
)

print("\nImagens processadas salvas com sucesso.")


# ============================================================
# 11. VISUALIZAÇÃO COM SUBPLOTS
# ============================================================

plt.figure(figsize=(15,10))


# ------------------------------------------------------------
# ORIGINAL
# ------------------------------------------------------------

plt.subplot(2,3,1)

plt.imshow(imagem_rgb)

plt.title("Original")

plt.axis('off')


# ------------------------------------------------------------
# CINZA
# ------------------------------------------------------------

plt.subplot(2,3,2)

plt.imshow(imagem_cinza, cmap='gray')

plt.title("Escala de Cinza")

plt.axis('off')


# ------------------------------------------------------------
# SUAVIZADA
# ------------------------------------------------------------

plt.subplot(2,3,3)

plt.imshow(imagem_suavizada, cmap='gray')

plt.title("Suavizada")

plt.axis('off')


# ------------------------------------------------------------
# LIMIARIZAÇÃO SIMPLES
# ------------------------------------------------------------

plt.subplot(2,3,4)

plt.imshow(limiar_simples, cmap='gray')

plt.title("Limiarização Simples")

plt.axis('off')


# ------------------------------------------------------------
# OTSU
# ------------------------------------------------------------

plt.subplot(2,3,5)

plt.imshow(limiar_otsu, cmap='gray')

plt.title("Limiarização OTSU")

plt.axis('off')


# ------------------------------------------------------------
# AJUSTE FINAL
# ------------------------------------------------------------

plt.tight_layout()

plt.show()


# ============================================================
# 12. ANÁLISE DOS RESULTADOS
# ============================================================

print("\n===== ANÁLISE DOS RESULTADOS =====")

print("""
A conversão para escala de cinza simplificou a imagem,
reduzindo a quantidade de informações necessárias para
o processamento.

A aplicação do filtro GaussianBlur reduziu ruídos e
pequenas variações de intensidade.

Na limiarização simples, algumas regiões foram separadas
do fundo, porém houve influência da iluminação.

O método OTSU apresentou melhor separação entre objeto
e fundo devido ao cálculo automático do limiar.
""")


# ============================================================
# 13. CONCLUSÃO
# ============================================================

print("\n===== CONCLUSÃO =====")

print("""
As técnicas utilizadas demonstraram como o
pré-processamento pode melhorar imagens
para aplicações de visão computacional.

Essas etapas são fundamentais em sistemas
de inspeção industrial automatizada.
""")