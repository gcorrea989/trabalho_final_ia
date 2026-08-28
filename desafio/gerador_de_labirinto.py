import random

linhas = 1000
colunas = 1000

matriz = [[random.choices([0, 1], weights=[25, 75])[0] for _ in range(colunas)] for _ in range(linhas)]
matriz[0][0] = 1

with open("mapa_1000.txt", "w") as arquivo:
    for linha in matriz:
        arquivo.write(" ".join(map(str, linha)) + "\n")