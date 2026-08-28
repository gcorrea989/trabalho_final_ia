import os
import gzip
import math
import numpy as np
import matplotlib.pyplot as plt
from icecream import ic

DIR = os.path.dirname(os.path.abspath(__file__))
PASTA_INSTANCIAS = os.path.join(DIR, 'tsps')


class Instancia():
    """Uma instancia do Caixeiro Viajante lida de um arquivo .tsp (TSPLIB95).

    Espelha o papel que o Labirinto tinha no desafio anterior: as
    meta-heuristicas NAO leem coordenadas nem matriz direto, elas perguntam.
    Toda consulta passa por `distancia`, `custo_rota` e `vizinhos_proximos`.
    Trocar a metrica ou a representacao interna nao exige mexer em nenhum
    algoritmo.
    """

    # ------------------------------------------------------------------
    # ARREDONDAMENTO: a TSPLIB define nint(x) = int(x + 0.5), truncando.
    # O round() do Python arredonda para o PAR mais proximo (2.5 -> 2), o que
    # produz custos com 1 ou 2 unidades de diferenca no tour inteiro e faz o
    # otimo conhecido "nao fechar". Por isso o nint proprio abaixo.
    #
    # Consequencia pratica: com EUC_2D as distancias sao INTEIRAS. Uma
    # variacao de 1 unidade no custo e uma diferenca real de rota, nao ruido
    # de ponto flutuante.
    # ------------------------------------------------------------------
    RRR = 6378.388          # raio da Terra usado pela TSPLIB na metrica GEO
    PI_TSPLIB = 3.141592    # o pi truncado que a especificacao manda usar

    # ------------------------------------------------------------------
    # TRAVA DE TAMANHO. A matriz de distancias e pre-calculada e ocupa
    # n^2 * 8 bytes:
    #     n = 1.000  ->    8 MB
    #     n = 3.000  ->   72 MB
    #     n = 14.051 -> 1,6 GB   (brd14051.tsp)
    #     n = 85.900 ->  59 TB   (pla85900.tsp)
    # Sem esta trava, escolher uma instancia grande no menu nao da erro: a
    # maquina simplesmente comeca a paginar e trava. Melhor recusar com uma
    # conta explicita do que congelar o notebook no meio da apresentacao.
    # ------------------------------------------------------------------
    LIMITE_DIMENSAO = 3000

    # Metricas oficiais da TSPLIB (as que produzem custo inteiro). Sao as
    # unicas em que o custo do .opt.tour bate com o valor publicado, logo as
    # unicas em que o GAP faz sentido.
    METRICAS_OFICIAIS = ('EUC_2D', 'CEIL_2D', 'MAN_2D', 'MAX_2D', 'ATT', 'GEO',
                         'EXPLICIT')

    # Metricas extras, para experimentacao. Mudar a metrica muda o PROBLEMA: o
    # otimo de 426 do eil51 vale para EUC_2D e mais nada. Quando uma destas
    # esta ativa, o gap e desligado (ver `metrica_oficial`).
    METRICAS_EXTRAS = ('EUC_REAL', 'CHEBYSHEV', 'MINKOWSKI')

    MINKOWSKI_P = 3   # mesma ordem p usada no desafio do labirinto

    # Formatos de matriz explicita suportados (EDGE_WEIGHT_FORMAT)
    FORMATOS_EXPLICITOS = ('FULL_MATRIX', 'UPPER_ROW', 'LOWER_ROW',
                           'UPPER_DIAG_ROW', 'LOWER_DIAG_ROW')

    def __init__(self, arquivo, metrica=None, arquivo_tour=None):
        self.arquivo = arquivo
        self.nome = os.path.basename(arquivo).replace('.tsp', '').replace('.gz', '')
        self.comentario = ''
        self.dimensao = 0
        self.metrica_declarada = 'EUC_2D'
        self.formato_pesos = 'FULL_MATRIX'
        self.coordenadas = None          # usadas para CALCULAR distancia
        self.coordenadas_desenho = None  # usadas apenas para DESENHAR
        self.pesos_explicitos = None

        self._ler_arquivo()

        if self.dimensao > self.LIMITE_DIMENSAO:
            bytes_matriz = self.dimensao ** 2 * 8
            if bytes_matriz >= 1024 ** 3:
                memoria = f'{bytes_matriz / 1024 ** 3:.1f} GB'
            else:
                memoria = f'{bytes_matriz / 1024 ** 2:.0f} MB'
            raise ValueError(
                f'{self.nome} tem {self.dimensao} cidades: a matriz de distancias '
                f'ocuparia {memoria} e o refinamento levaria horas. Limite atual: '
                f'{self.LIMITE_DIMENSAO} cidades (Instancia.LIMITE_DIMENSAO).'
            )

        # Metrica em uso. Com matriz explicita nao existe coordenada, logo nao
        # existe metrica alternativa: os pesos JA SAO o problema.
        if self.metrica_declarada == 'EXPLICIT':
            if metrica:
                print(f'Aviso: {self.nome} traz a matriz de pesos pronta '
                      f'(EXPLICIT). A metrica "{metrica}" foi ignorada.')
            self.metrica = 'EXPLICIT'
        else:
            self.metrica = (metrica or self.metrica_declarada).upper()

        self.matriz = self._montar_matriz()

        # cache preenchido sob demanda (usado por ACO e por 2-opt restrito)
        self._vizinhos = None
        self._k_vizinhos = None

        # Contadores de esforco. Reiniciados por cada *_alg antes de comecar.
        self.avaliacoes = 0   # rotas completas avaliadas -> e o ORCAMENTO
        self.consultas = 0    # pares (i,j) consultados avulso -> custo da busca local

        self.tour_referencia = None
        self.otimo_conhecido = None
        self.otimo_comentario = None
        self._carregar_tour_referencia(arquivo_tour)

    # ==================================================================
    # LEITURA DO ARQUIVO
    # ==================================================================

    @staticmethod
    def _abrir(arquivo):
        """Abre .tsp/.tour normal ou .gz de forma transparente. Os arquivos da
        TSPLIB vem compactados e nao vale a pena obrigar a descompactar na mao."""
        if arquivo.endswith('.gz'):
            return gzip.open(arquivo, 'rt', encoding='utf-8', errors='ignore')
        return open(arquivo, 'r', encoding='utf-8', errors='ignore')

    def _ler_arquivo(self):
        """Le cabecalho e secoes. Tres secoes interessam:

        NODE_COORD_SECTION   - coordenadas; definem a distancia
        EDGE_WEIGHT_SECTION  - matriz de pesos pronta (EDGE_WEIGHT_TYPE EXPLICIT)
        DISPLAY_DATA_SECTION - coordenadas SO PARA DESENHO

        A ultima e a que salva as instancias explicitas: elas nao tem
        coordenadas reais (os pesos podem ser tempo de viagem, tarifa, qualquer
        coisa), mas muitas trazem um layout de exibicao. Da para plotar a rota
        sem nunca usar esses pontos para calcular custo.
        """
        with self._abrir(self.arquivo) as f:
            linhas = f.read().splitlines()

        coordenadas, desenho, pesos = [], [], []
        secao = None

        for linha in linhas:
            linha = linha.strip()
            if not linha:
                continue

            nome_secao = linha.upper().replace(':', '').strip()
            if nome_secao.endswith('SECTION'):
                secao = nome_secao
                continue
            if nome_secao in ('EOF', '-1'):
                secao = None
                continue

            if ':' in linha:
                chave, valor = linha.split(':', 1)
                chave, valor = chave.strip().upper(), valor.strip()
                if chave == 'NAME':
                    self.nome = valor
                    continue
                if chave == 'COMMENT':
                    self.comentario = valor
                    continue
                if chave == 'DIMENSION':
                    self.dimensao = int(float(valor))
                    continue
                if chave == 'EDGE_WEIGHT_TYPE':
                    self.metrica_declarada = valor.upper()
                    continue
                if chave == 'EDGE_WEIGHT_FORMAT':
                    self.formato_pesos = valor.upper()
                    continue
                if chave == 'TYPE':
                    continue

            if secao == 'NODE_COORD_SECTION':
                partes = linha.split()
                coordenadas.append((int(float(partes[0])),
                                    float(partes[1]), float(partes[2])))
            elif secao == 'DISPLAY_DATA_SECTION':
                partes = linha.split()
                desenho.append((int(float(partes[0])),
                                float(partes[1]), float(partes[2])))
            elif secao == 'EDGE_WEIGHT_SECTION':
                pesos.extend(float(t) for t in linha.split())

        if coordenadas:
            coordenadas.sort(key=lambda c: c[0])
            self.coordenadas = np.array([[c[1], c[2]] for c in coordenadas],
                                        dtype=float)
            self.dimensao = len(self.coordenadas)
            self.coordenadas_desenho = self.coordenadas
        elif pesos:
            self.pesos_explicitos = pesos
            if desenho:
                desenho.sort(key=lambda c: c[0])
                self.coordenadas_desenho = np.array(
                    [[c[1], c[2]] for c in desenho], dtype=float)
        else:
            raise ValueError(
                f'{self.nome}: nao encontrei coordenadas nem matriz de pesos. '
                f'Tipo declarado: {self.metrica_declarada}.'
            )

        rotulo = ('matriz explicita' if self.coordenadas is None
                  else f'metrica declarada: {self.metrica_declarada}')
        print(f'Instancia: {self.nome} | {self.dimensao} cidades | {rotulo}')

    # ==================================================================
    # METRICAS
    # ==================================================================

    @staticmethod
    def _nint(matriz):
        """nint da TSPLIB: int(x + 0.5). Ver bloco no topo da classe."""
        return np.floor(matriz + 0.5)

    def _montar_matriz(self):
        """Pre-calcula a matriz n x n de distancias.

        Pre-calcular custa O(n^2) de memoria mas transforma toda consulta em
        leitura de array. Como as meta-heuristicas avaliam dezenas de milhares
        de rotas, recalcular raiz quadrada a cada aresta seria o gargalo. O teto
        de tamanho esta em LIMITE_DIMENSAO.
        """
        if self.metrica == 'EXPLICIT':
            return self._matriz_explicita()

        x = self.coordenadas[:, 0]
        y = self.coordenadas[:, 1]
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]

        metrica = self.metrica

        if metrica == 'EUC_2D':
            matriz = self._nint(np.sqrt(dx ** 2 + dy ** 2))
        elif metrica == 'CEIL_2D':
            matriz = np.ceil(np.sqrt(dx ** 2 + dy ** 2))
        elif metrica == 'MAN_2D':
            matriz = self._nint(np.abs(dx) + np.abs(dy))
        elif metrica == 'MAX_2D':
            matriz = np.maximum(self._nint(np.abs(dx)), self._nint(np.abs(dy)))
        elif metrica == 'ATT':
            # pseudo-euclidiana: divide por 10 antes da raiz e arredonda
            # sempre PARA CIMA quando o nint ficou abaixo do valor real
            rij = np.sqrt((dx ** 2 + dy ** 2) / 10.0)
            tij = self._nint(rij)
            matriz = np.where(tij < rij, tij + 1, tij)
        elif metrica == 'GEO':
            matriz = self._matriz_geo()
        elif metrica == 'EUC_REAL':
            # euclidiana sem arredondar: o problema "continuo". Serve para
            # mostrar que o arredondamento da TSPLIB nao e detalhe cosmetico.
            matriz = np.sqrt(dx ** 2 + dy ** 2)
        elif metrica == 'CHEBYSHEV':
            matriz = np.maximum(np.abs(dx), np.abs(dy))
        elif metrica == 'MINKOWSKI':
            p = self.MINKOWSKI_P
            matriz = (np.abs(dx) ** p + np.abs(dy) ** p) ** (1.0 / p)
        else:
            raise ValueError(f'Metrica nao suportada: {metrica}')

        np.fill_diagonal(matriz, 0.0)
        return matriz

    def _matriz_explicita(self):
        """Remonta a matriz a partir da lista corrida de pesos.

        A TSPLIB grava a matriz de varias formas para economizar espaco: cheia,
        so o triangulo de cima, so o de baixo, com ou sem a diagonal. O que muda
        e apenas a ORDEM em que os numeros aparecem, entao basta preencher na
        ordem certa e espelhar -- as instancias sao simetricas.
        """
        formato = self.formato_pesos
        if formato not in self.FORMATOS_EXPLICITOS:
            raise ValueError(
                f'{self.nome}: EDGE_WEIGHT_FORMAT "{formato}" nao suportado. '
                f'Suportados: {", ".join(self.FORMATOS_EXPLICITOS)}.'
            )

        n = self.dimensao
        matriz = np.zeros((n, n), dtype=float)
        valores = iter(self.pesos_explicitos)

        try:
            if formato == 'FULL_MATRIX':
                for i in range(n):
                    for j in range(n):
                        matriz[i, j] = next(valores)
            elif formato in ('UPPER_ROW', 'UPPER_DIAG_ROW'):
                for i in range(n):
                    inicio = i if formato == 'UPPER_DIAG_ROW' else i + 1
                    for j in range(inicio, n):
                        matriz[i, j] = next(valores)
            else:   # LOWER_ROW, LOWER_DIAG_ROW
                for i in range(n):
                    fim = i + 1 if formato == 'LOWER_DIAG_ROW' else i
                    for j in range(fim):
                        matriz[i, j] = next(valores)
        except StopIteration:
            raise ValueError(
                f'{self.nome}: a EDGE_WEIGHT_SECTION tem menos valores do que '
                f'o formato {formato} exige para {n} cidades.'
            )

        if formato != 'FULL_MATRIX':
            # zera a diagonal ANTES de espelhar: nos formatos com diagonal ela
            # seria somada a si mesma
            np.fill_diagonal(matriz, 0.0)
            matriz = matriz + matriz.T

        np.fill_diagonal(matriz, 0.0)
        return matriz

    def _matriz_geo(self):
        """Distancia geografica da TSPLIB: as coordenadas sao graus.minutos,
        nao graus decimais. Ignorar isso deforma o mapa inteiro."""
        graus = np.trunc(self.coordenadas)
        minutos = self.coordenadas - graus
        rad = self.PI_TSPLIB * (graus + 5.0 * minutos / 3.0) / 180.0
        lat, lon = rad[:, 0], rad[:, 1]

        q1 = np.cos(lon[:, None] - lon[None, :])
        q2 = np.cos(lat[:, None] - lat[None, :])
        q3 = np.cos(lat[:, None] + lat[None, :])
        arg = np.clip(0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3), -1.0, 1.0)
        return np.trunc(self.RRR * np.arccos(arg) + 1.0)

    @property
    def metrica_oficial(self):
        """True quando a metrica em uso e a declarada no arquivo. E a condicao
        para o otimo conhecido (e portanto o gap) significar algo."""
        return self.metrica == self.metrica_declarada

    @property
    def tem_desenho(self):
        """Se da para plotar a rota. Instancia explicita sem DISPLAY_DATA nao
        tem geometria nenhuma -- so a matriz."""
        return self.coordenadas_desenho is not None

    @property
    def custo_inteiro(self):
        return self.metrica in self.METRICAS_OFICIAIS

    def formatar_custo(self, custo):
        if custo is None:
            return '-'
        return f'{custo:.0f}' if self.custo_inteiro else f'{custo:.2f}'

    # ==================================================================
    # INTERFACE DE CONSULTA (o que as meta-heuristicas usam)
    # ==================================================================

    def distancia(self, i, j):
        """Distancia entre duas cidades. Conta em `consultas`."""
        self.consultas += 1
        return self.matriz[i, j]

    def registrar_consultas(self, quantidade):
        """Contabiliza um lote de consultas de aresta.

        A busca local le a matriz direto (`self.matriz`) porque chamar
        `distancia()` milhoes de vezes so pelo contador seria o gargalo. Em
        troca, ela declara aqui quantos pares olhou. O numero continua honesto,
        a contagem so deixa de ser automatica.
        """
        self.consultas += quantidade

    def custo_rota(self, rota):
        """Custo do ciclo fechado: soma das arestas + o retorno a origem.

        Conta em `avaliacoes`, que e a moeda do ORCAMENTO. Comparar algoritmos
        por avaliacoes (e nao por geracoes/iteracoes) e o que torna a
        comparacao justa: um AG com populacao 200 gasta o dobro de um com 100
        na mesma geracao.
        """
        self.avaliacoes += 1
        indices = np.asarray(rota)
        return float(self.matriz[indices, np.roll(indices, -1)].sum())

    def custo_silencioso(self, rota):
        """Mesmo calculo, sem contabilizar. Para relatorio e validacao, onde
        contar avaliacao poluiria a metrica de esforco do algoritmo."""
        indices = np.asarray(rota)
        return float(self.matriz[indices, np.roll(indices, -1)].sum())

    def vizinhos_proximos(self, k):
        """Matriz n x k com os k vizinhos mais proximos de cada cidade.

        Base das listas de candidatos: no ACO, restringir a escolha aos k mais
        proximos derruba a construcao de O(n^2) para O(nk) e quase nunca perde
        solucao, porque aresta boa em TSP euclidiano e aresta curta.
        """
        k = max(1, min(k, self.dimensao - 1))
        if self._vizinhos is None or self._k_vizinhos != k:
            # +1 porque a coluna 0 do argsort e a propria cidade (distancia 0)
            ordem = np.argsort(self.matriz, axis=1, kind='stable')
            self._vizinhos = ordem[:, 1:k + 1]
            self._k_vizinhos = k
        return self._vizinhos

    def reiniciar_contadores(self):
        self.avaliacoes = 0
        self.consultas = 0

    def gap(self, custo):
        """Excesso percentual sobre o otimo conhecido. None quando nao ha tour
        de referencia ou quando a metrica foi trocada (o otimo publicado deixa
        de valer para um problema que nao e mais o mesmo)."""
        if custo is None or self.otimo_conhecido in (None, 0) or not self.metrica_oficial:
            return None
        return 100.0 * (custo - self.otimo_conhecido) / self.otimo_conhecido

    # ==================================================================
    # TOUR DE REFERENCIA
    # ==================================================================

    def _nomes_candidatos_tour(self):
        base = os.path.join(os.path.dirname(self.arquivo),
                            os.path.basename(self.arquivo).split('.')[0])
        sufixos = ('.opt.tour', '.opt.tour.gz', '_opt.tour', '_opt.tour.gz',
                   '.tour', '.tour.gz')
        return [base + s for s in sufixos]

    def _carregar_tour_referencia(self, arquivo_tour=None):
        """Procura o .opt.tour irmao do .tsp e valida a implementacao contra ele.

        O COMMENT do arquivo de tour geralmente traz o custo publicado entre
        parenteses -- ex.: "Optimal tour for eil51.tsp (426)". Recalcular o
        custo desse tour e comparar com o numero publicado e um TESTE da
        metrica: se bater, o arredondamento nint e as formulas estao corretos.
        """
        candidatos = [arquivo_tour] if arquivo_tour else self._nomes_candidatos_tour()

        for caminho in candidatos:
            if not caminho or not os.path.exists(caminho):
                continue

            tour, comentario = self._ler_tour(caminho)
            if len(tour) != self.dimensao:
                print(f'Aviso: tour em {os.path.basename(caminho)} tem {len(tour)} '
                      f'cidades, instancia tem {self.dimensao}. Ignorando.')
                continue

            self.tour_referencia = tour
            self.otimo_comentario = self._extrair_custo_comentario(comentario)
            custo = self.custo_silencioso(tour)
            self.otimo_conhecido = custo

            if self.metrica_oficial:
                print(f'Tour otimo: {os.path.basename(caminho)} | custo '
                      f'recalculado: {self.formatar_custo(custo)}', end='')
                if self.otimo_comentario is not None:
                    confere = abs(custo - self.otimo_comentario) < 1e-9
                    print(f' | publicado: {self.otimo_comentario:.0f} | '
                          f'{"OK" if confere else "DIVERGENTE"}')
                    if not confere:
                        print('  (divergencia na metrica oficial indica erro de '
                              'arredondamento ou de leitura das coordenadas)')
                else:
                    print()
            else:
                # Nao chamar isso de "otimo": nesta metrica o tour publicado e
                # apenas UMA rota conhecida, e provavelmente nao a melhor.
                print(f'Metrica trocada ({self.metrica} != {self.metrica_declarada}).')
                print(f'  O tour otimo publicado custa '
                      f'{self.formatar_custo(custo)} nesta metrica, mas nao e o '
                      f'otimo dela: gap desligado.')
            return

        print('Nenhum tour de referencia encontrado (gap ficara indisponivel).')

    def _ler_tour(self, caminho):
        with self._abrir(caminho) as f:
            linhas = f.read().splitlines()

        tour, comentario, secao = [], '', False
        for linha in linhas:
            linha = linha.strip()
            if not linha:
                continue
            if linha.upper().startswith('COMMENT'):
                comentario = linha.split(':', 1)[-1].strip()
                continue
            if linha.upper().startswith('TOUR_SECTION'):
                secao = True
                continue
            if not secao:
                continue
            if linha.upper() == 'EOF':
                break
            for token in linha.split():
                valor = int(float(token))
                if valor == -1:
                    secao = False
                    break
                tour.append(valor - 1)   # TSPLIB e 1-based, aqui tudo e 0-based
        return tour, comentario

    @staticmethod
    def _extrair_custo_comentario(comentario):
        """Pesca o numero entre parenteses do COMMENT, se existir."""
        if '(' not in comentario or ')' not in comentario:
            return None
        trecho = comentario[comentario.rfind('(') + 1:comentario.rfind(')')]
        trecho = trecho.strip().replace(',', '')
        try:
            return float(trecho)
        except ValueError:
            return None

    # ==================================================================
    # PLOTAGEM
    # ==================================================================
    # Paleta unica: trocar aqui muda todos os graficos de rota.
    COR_CIDADE = '#B8B8B8'
    COR_ROTA = '#139D56'
    COR_OTIMO = '#C8C8C8'
    COR_ORIGEM = '#111111'
    COR_ARESTA_LONGA = '#D62728'

    def exibir_rota(self, rota, algoritmo='', custo=None, mostrar_otimo=True,
                    destacar_piores=0):
        """Desenha a rota fechada sobre as cidades.

        Ordem de empilhamento: cidades < tour otimo < rota < arestas
        destacadas < origem. O tour otimo entra em cinza claro por baixo para
        servir de gabarito visual -- da para ver EM QUE REGIAO a rota errou,
        que e mais informativo do que so o numero do gap.

        destacar_piores > 0 pinta as N arestas mais longas da rota. Em TSP
        euclidiano, aresta longa costuma ser sintoma de cruzamento, e cruzamento
        e o que o 2-opt existe para remover.
        """
        if rota is None:
            print('Sem rota para exibir.')
            return
        if not self.tem_desenho:
            print(f'{self.nome} nao tem coordenadas (matriz explicita sem '
                  f'DISPLAY_DATA): a rota nao pode ser desenhada.')
            return

        rota = list(rota)
        xs = self.coordenadas_desenho[:, 0]
        ys = self.coordenadas_desenho[:, 1]

        plt.figure(figsize=(9, 9))
        custo = custo if custo is not None else self.custo_silencioso(rota)
        titulo = f'{self.nome} - {algoritmo}\ncusto {self.formatar_custo(custo)}'
        gap = self.gap(custo)
        if gap is not None:
            titulo += (f' | otimo {self.formatar_custo(self.otimo_conhecido)}'
                       f' | gap {gap:+.2f}%')
        plt.title(titulo, fontsize=13)

        if mostrar_otimo and self.tour_referencia and self.metrica_oficial:
            ciclo = self.tour_referencia + [self.tour_referencia[0]]
            plt.plot(xs[ciclo], ys[ciclo], color=self.COR_OTIMO, linewidth=3.0,
                     zorder=2,
                     label=f'Otimo conhecido ({self.formatar_custo(self.otimo_conhecido)})')

        ciclo = rota + [rota[0]]
        plt.plot(xs[ciclo], ys[ciclo], color=self.COR_ROTA, linewidth=1.4,
                 zorder=3, label=f'Rota ({self.formatar_custo(custo)})')

        if destacar_piores > 0:
            arestas = [(self.matriz[ciclo[i], ciclo[i + 1]], ciclo[i], ciclo[i + 1])
                       for i in range(len(rota))]
            arestas.sort(reverse=True)
            for peso, a, b in arestas[:destacar_piores]:
                plt.plot([xs[a], xs[b]], [ys[a], ys[b]],
                         color=self.COR_ARESTA_LONGA, linewidth=2.2, zorder=4)
            plt.plot([], [], color=self.COR_ARESTA_LONGA, linewidth=2.2,
                     label=f'{destacar_piores} arestas mais longas')

        # marcador menor em instancia grande, senao os pontos se fundem
        tamanho = 26 if self.dimensao <= 200 else 8
        plt.scatter(xs, ys, s=tamanho, color=self.COR_CIDADE, edgecolors='#555555',
                    linewidths=.6, zorder=5, label=f'Cidades ({self.dimensao})')
        plt.scatter(xs[rota[0]], ys[rota[0]], s=130, marker='o',
                    color=self.COR_ORIGEM, zorder=6,
                    label=f'Origem (cidade {rota[0] + 1})')

        plt.legend(loc='best', fontsize=9, framealpha=.92)
        plt.axis('equal')
        plt.axis('off')
        plt.tight_layout()
        plt.show()


def listar_instancias(diretorio=PASTA_INSTANCIAS):
    """Arquivos .tsp (inclusive .tsp.gz) da pasta de instancias."""
    if not os.path.isdir(diretorio):
        return []
    arquivos = [f for f in os.listdir(diretorio)
                if f.endswith('.tsp') or f.endswith('.tsp.gz')]
    return sorted(arquivos)


if __name__ == '__main__':
    # Rodar este arquivo direto valida a leitura de TODA a pasta: quais
    # instancias abrem, quais tem tour de referencia e se o custo recalculado
    # bate com o publicado.
    abertas = recusadas = conferidas = 0
    for nome in listar_instancias():
        try:
            inst = Instancia(os.path.join(PASTA_INSTANCIAS, nome))
            abertas += 1
            if (inst.otimo_comentario is not None
                    and abs(inst.otimo_conhecido - inst.otimo_comentario) < 1e-9):
                conferidas += 1
        except ValueError as erro:
            recusadas += 1
            print(f'RECUSADA: {erro}')
    ic(abertas, recusadas, conferidas)