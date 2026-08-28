import os
import math
import numpy as np
import matplotlib.pyplot as plt
from icecream import ic

DIR = os.path.dirname(os.path.abspath(__file__))
caminho_mapa = os.path.join(DIR, 'mapa_7.txt')

class Labirinto():
    def __init__(self, arquivo):
        self.arquivo = arquivo
        self.tamanho = 0
        self.matriz = self.carregar_mapa()
        self.alvo = self._localiza_alvo()


    def carregar_mapa(self):
        with open(self.arquivo, 'r') as f:
            estrutura_mapa = f.read().split()

        dados = [int(x) for x in estrutura_mapa if x not in ('') and not x.endswith(']')]
        self.tamanho = int(math.sqrt(len(dados)))
        #ic(maze_size)
        #ic(dados)

        print(f'Matriz: {self.tamanho}x{self.tamanho}')

        matriz = []
        for i in range(0, len(dados), self.tamanho):
            matriz.append(dados[i:i + self.tamanho])
            #ic(matriz)
        return matriz
    

    def _localiza_alvo(self):
        matriz_np = np.array(self.matriz)
        alvo = np.where(matriz_np == -1)
        #ic(alvo)
        if len(alvo[0]) > 0:
            linha = int(alvo[0][0])
            coluna= int(alvo[1][0])
            return (linha, coluna)
    
    def eh_parede(self, x, y):
        return self.matriz[x][y] == 0

    def eh_alvo(self, x, y):
        return self.matriz[x][y] == -1
    
    def limites_mapa(self, x, y):
        return 0 <= x < self.tamanho and 0 <= y < self.tamanho

    # Paleta da plotagem. Como as casas exploradas viram pixels de fundo, o
    # caminho passou a ser desenhado em VERDE para nao competir com o vermelho
    # da fronteira de tras. Trocar aqui muda em todos os gráficos.
    COR_PAREDE  = (0.13, 0.13, 0.13)
    COR_LIVRE   = (0.97, 0.97, 0.96)
    COR_FRENTE  = (0.12, 0.47, 0.71)   # azul  - fronteira que partiu da origem
    COR_TRAS    = (0.84, 0.15, 0.16)   # vermelho - fronteira que partiu do alvo
    COR_CAMINHO = '#139D56'
    COR_ENCONTRO = '#E8FF47'

    def _tamanho_marcador(self, fatorcelula=1.5):
        """Area do marcador em pt2, dimensionada para cobrir ~1,5 celula.

        A figura tem 10 polegadas = 720 pt de largura para `tamanho` celulas,
        logo cada celula mede 720/tamanho pt. Marcador um pouco MAIOR que a
        celula e o que faz a fronteira aparecer em volta da linha do caminho,
        em vez de ficar escondida embaixo dela.
        """
        lado_celula = 720.0 / self.tamanho
        return max(1.0, (fatorcelula * lado_celula) ** 2)

    def _plotar_fronteira(self, casas, cor, rotulo, tamanho_marcador):
        """Desenha um conjunto de casas expandidas como marcadores quadrados."""
        if not casas:
            return
        colunas = [c[1] for c in casas]
        linhas = [c[0] for c in casas]
        plt.scatter(colunas, linhas, s=tamanho_marcador, c=[cor], marker='s',
                    linewidths=0, label=rotulo, zorder=2)

    def _pintar_exploracao(self, exploracao):
        """Desenha a(s) fronteira(s) por cima do fundo, ABAIXO do caminho."""
        frente = exploracao.get('frente') or set()
        tras = exploracao.get('tras')
        marcador = self._tamanho_marcador()

        # Bidirecional: duas fronteiras, logo dois rotulos distintos.
        # Unidirecional: uma so, e nao faz sentido chamar de "da origem".
        if tras:
            self._plotar_fronteira(frente, self.COR_FRENTE,
                                   f'Fronteira da origem ({len(frente)} casas)', marcador)
            self._plotar_fronteira(tras, self.COR_TRAS,
                                   f'Fronteira do alvo ({len(tras)} casas)', marcador)
        else:
            self._plotar_fronteira(frente, self.COR_FRENTE,
                                   f'Casas expandidas ({len(frente)})', marcador)

    def exibir_labirinto(self, caminho=None, algoritmo='', exploracao=None):
        """Desenha o labirinto, o caminho e - se `exploracao` for passada - as
        casas que cada fronteira expandiu.

        exploracao e o dict produzido por Teseu._registrar_exploracao:
            {'frente': set, 'tras': set|None, 'encontro': (x,y)|None}
        Com 'tras' preenchido (caso bidirecional) as duas fronteiras aparecem
        em cores separadas e o ponto de encontro ganha uma estrela.
        """
        matriz_np = np.array(self.matriz)

        # fundo em RGB: mais simples de compor do que varias camadas com alpha
        imagem = np.empty((self.tamanho, self.tamanho, 3), dtype=float)
        imagem[:] = self.COR_LIVRE
        imagem[matriz_np == 0] = self.COR_PAREDE

        plt.figure(figsize=(10, 10))
        plt.title(f'Resolução do Labirinto - Algoritmo {algoritmo}', fontsize=15)
        plt.imshow(imagem, interpolation='nearest')

        # ordem de empilhamento: fundo < fronteiras < caminho < marcos
        if exploracao:
            self._pintar_exploracao(exploracao)

        if caminho:
            linhas_y = [p[0] for p in caminho]
            colunas_x = [p[1] for p in caminho]

            plt.plot(colunas_x, linhas_y, color=self.COR_CAMINHO, linewidth=1.6,
                     label=f'Caminho ({len(caminho) - 1} passos)', zorder=4)
            plt.scatter(colunas_x[0], linhas_y[0], color='black', s=80, marker='o',
                        label='Início (0,0)', zorder=6)
            plt.scatter(colunas_x[-1], linhas_y[-1], color='black', s=80, marker='s',
                        label='Alvo (-1)', zorder=6)
        else:
            print('Caminho não encontrado ou labirinto não resolvido.')

        # o encontro vai por ultimo, para ficar acima de tudo
        if exploracao and exploracao.get('encontro'):
            ex, ey = exploracao['encontro']
            plt.scatter(ey, ex, s=200, marker='*', color=self.COR_ENCONTRO,
                        edgecolors='black', linewidths=.8, zorder=7,
                        label=f'Encontro ({ex}, {ey})')

        manipuladores, _ = plt.gca().get_legend_handles_labels()
        if manipuladores:
            plt.legend(handles=manipuladores, loc='lower left',
                       fontsize=9, framealpha=.92, markerscale=1)

        plt.axis('off')
        plt.tight_layout()
        plt.show()

if __name__ == '__main__':
    #ic(caminho_mapa)
    mapa = Labirinto(caminho_mapa)
    ic(mapa.alvo)
    mapa.exibir_labirinto()