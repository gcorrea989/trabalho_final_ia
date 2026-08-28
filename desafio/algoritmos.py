import time
import math
import heapq
from collections import deque
from icecream import ic

class Teseu():

    # ------------------------------------------------------------------
    # MODELO DE CUSTO: todo movimento custa 1.0, inclusive as diagonais.
    # Cada movimento é uma iteração, então minimizar custo é literalmente
    # minimizar iterações. A diagonal sai "de graça": avança 1.41 de
    # deslocamento real pagando o mesmo 1 de uma reta.
    #
    # Consequência: a heurística exata passa a ser CHEBYSHEV, pois
    # max(|dx|,|dy|) é exatamente o nº mínimo de movimentos em grid 8-conexo.
    # ------------------------------------------------------------------
    HEURISTICA_EXATA = 'chebyshev'

    # Ordem p da Minkowski. E o unico parametro que "religa" as outras metricas:
    #   p = 1   -> Manhattan
    #   p = 2   -> Euclidiana
    #   p -> inf-> Chebyshev
    # Com 2 < p < inf ela fica ENTRE a euclidiana e a chebyshev, um meio-termo
    # que nenhuma das outras cobre. E exatamente essa faixa intermediaria que
    # pode reordenar os vizinhos de um jeito diferente no DFS.
    MINKOWSKI_P = 3

    def __init__(self):
        self.movimentos = {
            # 'direcionado' não é mais uma lista fixa, é calculada dinamicamente
            # em _movimentos_por_direcao_alvo
            'horario': [
                (0, 1), (1, 1), (1, 0), (1, -1),
                (0, -1), (-1, -1), (-1, 0), (-1, 1)
            ],
            'antihorario': [
                (0, 1), (-1, 1), (-1, 0), (-1, -1),
                (0, -1), (1, -1), (1, 0), (1, 1)
            ],
            'quatro_direcoes': [
                (1, 0), (-1, 0), (0, 1), (0, -1)
            ]
        }
        # Guarda o que a ULTIMA busca explorou, para a plotagem poder desenhar
        # a fronteira (e, no bidirecional, as duas fronteiras e o encontro).
        # Fica fora da tupla de retorno para nao quebrar a interface uniforme
        # dos cinco algoritmos, que o menu e o comparativo dependem.
        self.ultima_exploracao = None

        self.distancias = {
            'manhattan': self._dist_manhattan,
            'euclidiana': self._dist_euclidiana,
            'chebyshev': self._dist_chebyshev,
            'octile': self._dist_octile,
            'minkowski': self._dist_minkowski,
        }

    # ---- Funções de bússola ----
    
    @staticmethod
    def _dist_manhattan(x, y, tx, ty):
        return abs(tx - x) + abs(ty - y)

    @staticmethod
    def _dist_euclidiana(x, y, tx, ty):
        return math.hypot(tx - x, ty - y)

    @staticmethod
    def _dist_chebyshev(x, y, tx, ty):
        return max(abs(tx - x), abs(ty - y))

    @staticmethod
    def _dist_octile(x, y, tx, ty):
        dx, dy = abs(tx - x), abs(ty - y)
        return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)

    def _dist_minkowski(self, x, y, tx, ty):
        """Distancia de Minkowski de ordem p: (|dx|^p + |dy|^p)^(1/p).

        Generaliza as demais: p=1 vira Manhattan, p=2 vira Euclidiana e
        p->inf converge pra Chebyshev. Com p intermediario (3, 5...) ela
        pondera as diagonais de um jeito que fica entre as duas pontas.
        """
        p = self.MINKOWSKI_P
        dx, dy = abs(tx - x), abs(ty - y)
        return (dx ** p + dy ** p) ** (1.0 / p)

    @staticmethod
    def _angulo_bussola(dx, dy):
        """Converte um deslocamento em ângulo estilo bússola,
        Leste = 0°, Norte = 90°, Sul = -90°, Oeste = 180°.
        """
        return math.atan2(-dx, dy)

    def _movimentos_por_direcao_alvo(self, mapa, origem=(0, 0)):
        """Reordena as 8 direções pela proximidade angular ao vetor
        origem->alvo. Troca listas fixas (horário e anti-horário por dinâmissidade)."""
        ox, oy = origem
        tx, ty = mapa.alvo
        tdx, tdy = tx - ox, ty - oy

        angulo_alvo = self._angulo_bussola(tdx, tdy)
        base = self.movimentos['horario']

        def chave_ordenacao(mv):
            dx, dy = mv
            diff = (self._angulo_bussola(dx, dy) - angulo_alvo + math.pi) % (2 * math.pi) - math.pi
            # diff negativo = Sentido horário primeiro
            # diff positivo = Sentido anti-horário
            return (round(abs(diff), 9), diff)

        return sorted(base, key=chave_ordenacao)

    def _obter_movimentos(self, tipo_movimento, mapa, origem=(0, 0)):
        #Se o tipo de movimento for direcionado, vai entrar nas funções de
        #bússola. Do contrário, segue o direcionamento padrão horário ou anti-horário
        if tipo_movimento == 'direcionado':
            return self._movimentos_por_direcao_alvo(mapa, origem=origem)
        return self.movimentos[tipo_movimento]

    def _obtem_alvo(self, mapa):
        return mapa.alvo

    def _registrar_exploracao(self, nome, frente, tras=None, encontro=None):
        """Guarda as casas EXPANDIDAS (as que sairam da fronteira, uma por
        iteracao) para a plotagem. 'tras' e 'encontro' so existem no
        bidirecional."""
        self.ultima_exploracao = {
            'algoritmo': nome,
            'frente': set(frente),
            'tras': set(tras) if tras is not None else None,
            'encontro': encontro,
        }

    def bfs_alg(self, mapa, tipo_movimento='direcionado', tipo_distancia=None):

        if mapa.eh_parede(0, 0):
            return None, 0, 0, 0.0

        # Calcula uma vez para movimentos horários e anti-horários.
        # Para 'direcionado', recalcula a cada nó dentro do loop. 
        # Mas aqui só tem "utilidade" no último loop
        movimentos_fixos = None if tipo_movimento == 'direcionado' else self.movimentos[tipo_movimento]
        calc_distancia = self.distancias.get(tipo_distancia) if tipo_distancia else None
        tx, ty = self._obtem_alvo(mapa) if calc_distancia else (None, None)

        fila = deque([(0, 0)])
        visitados = {
            (0, 0): None,
        }
        expandidos = set()

        iteracoes = 0
        tempo_inicio = time.perf_counter()
        destino = None

        while fila:
            iteracoes += 1
            x, y = fila.popleft()
            expandidos.add((x, y))
            if mapa.eh_alvo(x, y):
                destino = (x, y)
                break

            movimentos = movimentos_fixos if movimentos_fixos is not None else self._movimentos_por_direcao_alvo(mapa, origem=(x, y))

            candidatos = movimentos
            if calc_distancia:
                candidatos = sorted(
                    movimentos,
                    key=lambda mv: calc_distancia(x + mv[0], y + mv[1], tx, ty)
                )

            for dx, dy in candidatos:
                nx, ny = x + dx, y + dy

                if mapa.limites_mapa(nx, ny):
                    if (nx, ny) not in visitados and not mapa.eh_parede(nx, ny):
                        visitados[(nx, ny)] = (x, y)
                        if mapa.eh_alvo(nx, ny):
                            destino = (nx, ny)
                            fila.clear()
                            break
                        fila.append((nx, ny))
                if destino is not None:
                    break

        tempo_fim = time.perf_counter()
        tempo_total = tempo_fim - tempo_inicio
        self._registrar_exploracao('BFS', expandidos)

        if destino is None:
            return None, iteracoes, len(visitados), tempo_total

        caminho = []
        atual = destino
        while atual is not None:
            caminho.append(atual)
            atual = visitados[atual]
        caminho.reverse()

        return caminho, iteracoes, len(visitados), tempo_total

    def dfs_alg(self, mapa, tipo_movimento='direcionado', tipo_distancia=None):

        if mapa.eh_parede(0, 0):
            return None, 0, 0, 0.0

        movimentos_fixos = None if tipo_movimento == 'direcionado' else self.movimentos[tipo_movimento]
        calc_distancia = self.distancias.get(tipo_distancia) if tipo_distancia else None
        tx, ty = self._obtem_alvo(mapa) if calc_distancia else (None, None)

        pilha = [(0, 0)]
        visitados = {
            (0, 0): None,
        }
        expandidos = set()

        iteracoes = 0
        tempo_inicio = time.perf_counter()
        destino = None

        while pilha:
            iteracoes += 1

            x, y = pilha.pop()
            expandidos.add((x, y))

            if mapa.eh_alvo(x, y):
                destino = (x, y)
                break

            movimentos = movimentos_fixos if movimentos_fixos is not None else self._movimentos_por_direcao_alvo(mapa, origem=(x, y))

            if calc_distancia:
                candidatos = sorted(
                    movimentos,
                    key=lambda mv: calc_distancia(x + mv[0], y + mv[1], tx, ty),
                    reverse=True
                )
            else:
                candidatos = reversed(movimentos)

            for dx, dy in candidatos:
                nx, ny = x + dx, y + dy

                if mapa.limites_mapa(nx, ny):
                    if (nx, ny) not in visitados and not mapa.eh_parede(nx, ny):
                        visitados[(nx, ny)] = (x, y)
                        if mapa.eh_alvo(nx, ny):
                            destino = (nx, ny)
                            pilha = []
                            break

                        pilha.append((nx, ny))

        tempo_fim = time.perf_counter()
        tempo_total = tempo_fim - tempo_inicio
        self._registrar_exploracao('DFS', expandidos)
        if destino is None:
            return None, iteracoes, len(visitados), tempo_total

        caminho = []
        atual = destino
        while atual is not None:
            caminho.append(atual)
            atual = visitados[atual]
        caminho.reverse()
        return caminho, iteracoes, len(visitados), tempo_total

    def peso_movimento(self, dx, dy):
        """Todo movimento custa 1: uma iteracao é uma iteracao, seja reta
        ou diagonal. É o que faz a diagonal valer a pena."""
        return 1.0

    # Fator que torna cada heuristica ADMISSIVEL (h <= custo real) com
    # custo unitario. Se h superestima, o A* deixa de ser otimo: ele fecha
    # o alvo antes de examinar rotas mais baratas.
    #
    # Com diagonal custando 1, o custo real de (0,0) a (10,10) e 10 movimentos,
    # mas a euclidiana estima 14.14 e a manhattan 20 -- ambas superestimam.
    # Chebyshev é preciso, por isso o fator 1.0.
    FATORES_ADMISSIBILIDADE = {
        'chebyshev':  1.0,
        'octile':     1.0 / math.sqrt(2),
        'euclidiana': 1.0 / math.sqrt(2),
        'manhattan':  0.5,
    }

    def _fator_admissibilidade(self, tipo_distancia):
        """Fator que torna a heuristica admissivel (h <= custo real) com custo
        unitario. Para a Minkowski o fator depende de p, entao e calculado na
        hora em vez de ficar fixo no dicionario.

        A pior superestimacao da Minkowski acontece na diagonal pura (dx == dy):
        la ela vale d * 2**(1/p), enquanto o custo real e apenas d (chebyshev).
        Dividir por 2**(1/p) puxa esse pior caso de volta pra <= custo real.
        """
        if tipo_distancia == 'minkowski':
            return 2 ** (-1.0 / self.MINKOWSKI_P)
        return self.FATORES_ADMISSIBILIDADE.get(tipo_distancia, 1.0)

    def _obter_heuristica(self, tipo_distancia, peso_heuristica=1.0):
        """Devolve (funcao_h, fator). A funcao ja vem escalada quando preciso.

        peso_heuristica (w) e o A* ponderado: h passa a valer w*h.
          w = 1.0 -> otimo garantido (padrao).
          w > 1.0 -> menos iteracoes, caminho no pior caso w vezes o otimo.
        Nao esta no menu; ajuste na chamada se quiser experimentar.
        """
        if tipo_distancia not in self.distancias:
            tipo_distancia = self.HEURISTICA_EXATA

        base = self.distancias[tipo_distancia]
        fator = self._fator_admissibilidade(tipo_distancia) * peso_heuristica

        if fator == 1.0:
            return base, 1.0
        return (lambda x, y, tx, ty: fator * base(x, y, tx, ty)), fator

    def dijkstra_alg(self, mapa, tipo_movimento='direcionado', tipo_distancia=None):
        if mapa.eh_parede(0, 0):
            return None, 0, 0, 0.0

        movimentos_fixos = None if tipo_movimento == 'direcionado' else self.movimentos[tipo_movimento]
        # Aqui o tipo_distancia não altera o resultado
        # é usado apenas como critério de desempate na ordem de expansão. 
        calc_distancia = self.distancias.get(tipo_distancia) if tipo_distancia else None
        tx, ty = self._obtem_alvo(mapa) if calc_distancia else (None, None)

        fila_prioridade = [(0.0, 0.0, (0, 0))]
        distancias = {(0, 0): 0.0}
        visitados = {(0, 0): None}
        fechados = set()

        iteracoes = 0
        tempo_inicio = time.perf_counter()
        destino = None

        while fila_prioridade:
            iteracoes += 1
            dist_atual, _, (x, y) = heapq.heappop(fila_prioridade)

            if (x, y) in fechados:
                continue
            fechados.add((x, y))

            if mapa.eh_alvo(x, y):
                destino = (x, y)
                break

            movimentos = movimentos_fixos if movimentos_fixos is not None else self._movimentos_por_direcao_alvo(mapa, origem=(x, y))

            for dx, dy in movimentos:
                nx, ny = x + dx, y + dy
                if mapa.limites_mapa(nx, ny):
                    if (nx, ny) not in fechados and not mapa.eh_parede(nx, ny):
                        peso = self.peso_movimento(dx, dy)
                        nova_dist = dist_atual + peso

                        if nova_dist < distancias.get((nx, ny), float('inf')):
                            distancias[(nx, ny)] = nova_dist
                            visitados[(nx, ny)] = (x, y)
                            # A forma de calculod e distância serve pra 
                            # desempatar no caso do Dijkstra
                            desempate = calc_distancia(nx, ny, tx, ty) if calc_distancia else 0.0
                            heapq.heappush(fila_prioridade, (nova_dist, desempate, (nx, ny)))

        tempo_fim = time.perf_counter()
        tempo_total = tempo_fim - tempo_inicio
        self._registrar_exploracao('Dijkstra', fechados)

        if destino is None:
            return None, iteracoes, len(visitados), tempo_total

        caminho = []
        atual = destino
        while atual is not None:
            caminho.append(atual)
            atual = visitados[atual]
        caminho.reverse()

        return caminho, iteracoes, len(visitados), tempo_total

    def astar_alg(self, mapa, tipo_movimento='direcionado', tipo_distancia=None,
                  peso_heuristica=1.0):
        """A*: custo real acumulado (g) + estimativa até o alvo (h) = f.

        Duas regras precisam valer juntas para o A* ser ótimo:
          1) g tem que ser o custo real acumulado (era aqui o bug: o desempate
             era empilhado como -novo_g e depois lido de volta como se fosse o
             próprio g, invertendo o sinal a cada nível);
          2) h não pode superestimar (ver _fator_admissibilidade).

        Com custo unitário, chebyshev é exata em campo aberto: o A* varre
        pouquíssimos nós e ainda entrega o mesmo nº de passos do BFS.
        """
        if mapa.eh_parede(0, 0):
            return None, 0, 0, 0.0

        movimentos_fixos = None if tipo_movimento == 'direcionado' else self.movimentos[tipo_movimento]
        heuristica, _fator = self._obter_heuristica(tipo_distancia, peso_heuristica)
        tx, ty = self._obtem_alvo(mapa)

        # fila: (f, -g, posição). O -g é só desempate (prefere o nó mais
        # profundo, que costuma estar mais perto do alvo). O g de verdade é
        # sempre lido de g_score, nunca da tupla da fila.
        inicio = (0, 0)
        g_score = {inicio: 0.0}
        visitados = {inicio: None}
        fila_prioridade = [(heuristica(0, 0, tx, ty), -0.0, inicio)]
        # Conjunto de fechados: sem ele um mesmo nó podia ser reaberto e cada
        # pop obsoleto ainda contava uma iteração. Não gerar sucessor já
        # fechado corta essas entradas na origem.
        fechados = set()

        iteracoes = 0
        tempo_inicio = time.perf_counter()
        destino = None

        while fila_prioridade:
            _f_atual, _desempate, (x, y) = heapq.heappop(fila_prioridade)

            if (x, y) in fechados:
                continue
            fechados.add((x, y))
            iteracoes += 1

            g_atual = g_score[(x, y)]
            if -_desempate > g_atual:
                # entrada obsoleta: já achamos um caminho mais barato até aqui
                continue

            if mapa.eh_alvo(x, y):
                destino = (x, y)
                break

            movimentos = movimentos_fixos if movimentos_fixos is not None else self._movimentos_por_direcao_alvo(mapa, origem=(x, y))

            for dx, dy in movimentos:
                nx, ny = x + dx, y + dy
                if (mapa.limites_mapa(nx, ny) and not mapa.eh_parede(nx, ny)
                        and (nx, ny) not in fechados):
                    novo_g = g_atual + self.peso_movimento(dx, dy)

                    if novo_g < g_score.get((nx, ny), float('inf')):
                        g_score[(nx, ny)] = novo_g
                        visitados[(nx, ny)] = (x, y)
                        novo_f = novo_g + heuristica(nx, ny, tx, ty)
                        heapq.heappush(fila_prioridade, (novo_f, -novo_g, (nx, ny)))

        tempo_fim = time.perf_counter()
        tempo_total = tempo_fim - tempo_inicio
        self._registrar_exploracao('A*', fechados)

        if destino is None:
            return None, iteracoes, len(visitados), tempo_total

        caminho = []
        atual = destino
        while atual is not None:
            caminho.append(atual)
            atual = visitados[atual]
        caminho.reverse()

        return caminho, iteracoes, len(visitados), tempo_total

    # ==================================================================
    # BUSCA BIDIRECIONAL
    # ==================================================================
    # Todo algoritmo aqui e celula-a-celula. Cada pop da fila avanca a
    # fronteira UMA casa, e o no k do caminho so e GERADO quando o no k-1 e
    # EXPANDIDO. Logo, para devolver um caminho de L passos, nenhum algoritmo
    # unidirecional consegue menos de L+1 iteracoes.
    #
    # Para furar esse piso e preciso mudar o que uma iteracao FAZ. Duas
    # fronteiras -- uma saindo da origem, outra do alvo -- cobrem os L passos
    # com ~L/2 pops CADA. Como uma passada do while avanca as duas, o numero de
    # LOOPS cai para ~L/2.
    #
    # O total de EXPANSOES continua ~L (nao existe almoco gratis). 
    # O que cai pela metade e o contador de iteracoes/lacos.
    # ==================================================================

    def bidirecional_alg(self, mapa, tipo_movimento='direcionado',
                         tipo_distancia=None, peso_heuristica=3.0):
        """A* ponderado bidirecional com mira na fronteira oposta.

        tipo_movimento e aceito por compatibilidade com o menu, mas nao altera
        o resultado: quem decide a ordem de expansao aqui e a fila de
        prioridade, nao a ordem em que os 8 vizinhos sao enumerados.

        peso_heuristica (w) vale 3.0 por padrao: cada fronteira avanca quase em
        linha reta, que é o que minimiza o numero de loops.

        Cada lado aponta sua heuristica para o ULTIMO no expandido pelo OUTRO
        lado, reapontando a cada `intervalo_refresco` expansoes. Mirar a
        fronteira oposta -- e nao a raiz dela -- e o que mantem as duas se
        perseguindo e faz o encontro cair no meio do caminho, onde ele
        efetivamente divide o trabalho pela metade.
        """
        if mapa.eh_parede(0, 0):
            return None, 0, 0, 0.0

        tipo_distancia = tipo_distancia or 'euclidiana'
        base = self.distancias.get(tipo_distancia, self._dist_euclidiana)
        movimentos = self.movimentos.get(
            tipo_movimento, self.movimentos['horario']
        ) if tipo_movimento != 'direcionado' else self.movimentos['horario']

        inicio = (0, 0)
        alvo = self._obtem_alvo(mapa)

        # De quantas em quantas expansoes a mira e reapontada. Escala com o
        # mapa: refrescar demais custa reconstruir a fila, refrescar de menos
        # deixa a mira velha e as fronteiras deixam de se perseguir.
        intervalo_refresh = max(4, mapa.tamanho // 25)

        def novo_lado(raiz, meta):
            return {
                'g': {raiz: 0.0},
                'pai': {raiz: None},
                'fila': [],
                'fechados': set(),
                'meta': meta,
                'ultimo': raiz,       # no mais recentemente expandido
            }

        frente = novo_lado(inicio, alvo)
        tras = novo_lado(alvo, inicio)

        def prioridade(lado, no, g):
            mx, my = lado['meta']
            return (g + peso_heuristica * base(no[0], no[1], mx, my), no)

        for lado in (frente, tras):
            heapq.heappush(lado['fila'], prioridade(lado, lado['ultimo'], 0.0))

        def reapontar(lado):
            """Recalcula as prioridades depois de a meta mudar. Aproveita para
            descartar entradas de nos ja fechados e colapsar duplicatas."""
            novas = []
            for entrada in lado['fila']:
                no = entrada[-1]
                if no in lado['fechados']:
                    continue
                novas.append(prioridade(lado, no, lado['g'][no]))
            heapq.heapify(novas)
            lado['fila'] = novas

        def expande(lado):
            """Faz UM pop util (descartando entradas obsoletas) e gera os
            vizinhos. Devolve o no expandido, ou None se a fila secou."""
            while lado['fila']:
                entrada = heapq.heappop(lado['fila'])
                no = entrada[-1]
                if no in lado['fechados']:
                    continue
                lado['fechados'].add(no)
                lado['ultimo'] = no

                x, y = no
                g_atual = lado['g'][no]

                for dx, dy in movimentos:
                    nx, ny = x + dx, y + dy
                    if not mapa.limites_mapa(nx, ny) or mapa.eh_parede(nx, ny):
                        continue
                    if (nx, ny) in lado['fechados']:
                        continue
                    novo_g = g_atual + self.peso_movimento(dx, dy)
                    if novo_g < lado['g'].get((nx, ny), float('inf')):
                        lado['g'][(nx, ny)] = novo_g
                        lado['pai'][(nx, ny)] = no
                        heapq.heappush(lado['fila'], prioridade(lado, (nx, ny), novo_g))
                return no
            return None

        iteracoes = 0
        desde_refresco = 0
        tempo_inicio = time.perf_counter()
        encontro = None

        while frente['fila'] and tras['fila'] and encontro is None:
            iteracoes += 1
            for lado, oposto in ((frente, tras), (tras, frente)):
                no = expande(lado)
                if no is None:
                    break
                # o encontro é detectado quando um lado pisa em casa que o
                # outro lado ja alcancou (mesmo que ainda nao expandiu)
                if no in oposto['g']:
                    encontro = no
                    break

            if encontro is None:
                desde_refresco += 1
                if desde_refresco >= intervalo_refresh:
                    desde_refresco = 0
                    # cada lado passa a mirar onde o outro esta AGORA
                    frente['meta'] = tras['ultimo']
                    tras['meta'] = frente['ultimo']
                    reapontar(frente)
                    reapontar(tras)

        tempo_fim = time.perf_counter()
        tempo_total = tempo_fim - tempo_inicio
        casas = len(frente['g']) + len(tras['g'])
        self._registrar_exploracao(
            'Bidirecional', frente['fechados'],
            tras=tras['fechados'], encontro=encontro
        )

        if encontro is None:
            return None, iteracoes, casas, tempo_total

        # Remonta: origem -> encontro pelos pais da frente,
        #          encontro -> alvo pelos pais de tras.
        caminho = []
        atual = encontro
        while atual is not None:
            caminho.append(atual)
            atual = frente['pai'][atual]
        caminho.reverse()

        atual = tras['pai'].get(encontro)
        while atual is not None:
            caminho.append(atual)
            atual = tras['pai'][atual]

        return caminho, iteracoes, casas, tempo_total