import time
import random
import numpy as np
from icecream import ic


class Caixeiro():
    """As meta-heuristicas do Caixeiro Viajante.

    ASSINATURA UNIFORME
        alg(instancia, busca_local=None, orcamento=None, semente=None, **params)

    RETORNO UNIFORME
        (rota, custo, iteracoes, avaliacoes, tempo)
        rota = None sinaliza falha, mantendo a mesma aridade.

    Tres algoritmos comparaveis: ag_alg, pso_alg e aco_alg. O vizinho mais
    proximo continua no arquivo, mas como CONSTRUTOR interno (`_vizinho_mais_proximo`):
    ele semeia a populacao do AG, o enxame do PSO e a escala inicial de
    feromonio do ACO. Como linha de base ele aparece via `referencia_gulosa`.

    A tupla ganhou um campo em relacao ao labirinto (custo) porque aqui o
    problema mudou de natureza: no labirinto o caminho otimo era unico e a
    pergunta era "com quanto esforco se acha"; no TSP nao existe "achou",
    existe "quao boa ficou a rota dentro do orcamento". Custo e esforco
    precisam aparecer juntos, senao a comparacao nao quer dizer nada.

    O historico de convergencia sai por canal lateral (`ultima_evolucao`), pelo
    mesmo motivo que a exploracao do labirinto saia: nao quebrar a tupla que o
    menu e o comparativo consomem.
    """

    # ------------------------------------------------------------------
    # ORCAMENTO: a moeda da comparacao e a AVALIACAO DE ROTA COMPLETA, nao a
    # geracao nem a iteracao. Um AG com populacao 200 gasta o dobro de um com
    # populacao 100 para chegar na mesma geracao; comparar por geracao premiaria
    # o mais gastador. Cada algoritmo converte o orcamento na sua propria
    # unidade (geracoes = orcamento / populacao, e assim por diante).
    #
    # Ressalva honesta: a busca local (2-opt) trabalha por delta de arestas e
    # nao avalia rotas inteiras, entao ela quase nao aparece em `avaliacoes`.
    # E por isso que o relatorio traz TAMBEM `consultas` e `tempo`: sem esses
    # dois, um algoritmo memetico pareceria barato de graca.
    # ------------------------------------------------------------------
    ORCAMENTO_AVALIACOES = 20000

    # ------------------------------------------------------------------
    # COMO O ORCAMENTO E COBRADO. Dois modos, e a diferenca entre eles e um
    # experimento em si:
    #
    #  'avaliacoes' - conta so rotas completas avaliadas. E a moeda classica,
    #                 mas tem um furo: o 2-opt trabalha por delta de arestas e
    #                 nunca avalia rota inteira, logo quase nao aparece aqui. O
    #                 AG memetico refina ~20% dos filhos por geracao, o ACO
    #                 refina uma formiga por iteracao e o PSO refina quase nunca
    #                 -- os tres gastam esforco real muito diferente dentro do
    #                 mesmo orcamento nominal. O sintoma aparece no tempo: no
    #                 eil51, AG 32s contra PSO 1,7s com as mesmas 200 mil
    #                 avaliacoes.
    #
    #  'esforco'    - converte tudo para a mesma unidade. Avaliar uma rota custa
    #                 n consultas de aresta, entao:
    #                     esforco = avaliacoes + consultas / n
    #                 Cada movimento testado pelo 2-opt (4 consultas) passa a
    #                 custar 4/n de avaliacao: quem refina mais, paga mais.
    #
    # Ressalva honesta: 'esforco' cobra trabalho de DISTANCIA, nao custo de
    # vetorizacao. A matriz de atracao do ACO e o argsort do PSO seguem de
    # graca, e e por isso que `tempo` continua no relatorio.
    # ------------------------------------------------------------------
    MODO_ORCAMENTO = 'avaliacoes'

    # Parar ao empatar com o otimo conhecido. Nao ajuda o algoritmo a achar
    # nada: so evita gastar orcamento depois que nao ha mais o que ganhar, e
    # deixa visivel em QUAL avaliacao cada tecnica chegou lá.
    PARAR_NO_OTIMO = True

    # --- Algoritmo Genetico ---
    AG_POPULACAO = 60          # 60 rendeu melhor que 100 no eil51 (mais geracoes
                               # dentro do mesmo orcamento vale mais que mais
                               # individuos por geracao)
    AG_ELITE = 2               # individuos que passam intactos
    AG_TORNEIO = 3             # pressao seletiva: 2 e fraca, 5 ja estrangula
    AG_TAXA_MUTACAO = 0.20     # probabilidade por FILHO, nao por gene
    AG_TAXA_CRUZAMENTO = 0.95
    AG_FRACAO_GULOSA = 0.15    # parte da populacao inicial vinda do vizinho mais proximo
    AG_FRACAO_MEMETICA = 0.20  # chance de cada FILHO receber busca local
    AG_PACIENCIA = 25          # geracoes sem melhora antes do reinicio parcial
    AG_MUTACAO = 'inversao'
    AG_SEM_CLONES = True       # nao admitir cromossomos identicos na populacao

    # --- PSO ---
    PSO_PARTICULAS = 60
    PSO_INERCIA_INICIAL = 0.90   # comeca exploratorio
    PSO_INERCIA_FINAL = 0.40     # termina intensificando
    PSO_COGNITIVO = 1.5          # c1 - atracao pelo proprio melhor
    PSO_SOCIAL = 1.5             # c2 - atracao pelo melhor global
    PSO_VELOCIDADE_MAX = 0.25    # limite de |v| no modo de chaves aleatorias
    PSO_MODO = 'chaves'
    PSO_FRACAO_GULOSA = 0.15     # mesma vantagem inicial dada ao AG, para a
                                 # comparacao medir a BUSCA e nao a semeadura
    PSO_FRACAO_TROCAS = 0.25     # teto da velocidade no modo discreto, como
                                 # fracao de n (ver comentario no metodo)

    # --- ACO ---
    ACO_FORMIGAS = 25
    ACO_ALFA = 1.0             # peso do feromonio (memoria)
    ACO_BETA = 4.0             # peso da visibilidade 1/d (guloso)
    ACO_EVAPORACAO = 0.10      # rho
    ACO_CANDIDATOS = 15        # tamanho da lista de candidatos
    ACO_DEPOSITO = 'melhor_global'
    ACO_LIMITES_MMAS = True    # tau_min/tau_max estilo MAX-MIN Ant System

    # --- Busca local ---
    BL_CANDIDATOS = 12         # k do 2-opt restrito
    BL_MAX_PASSADAS = 40       # trava de seguranca contra passada infinita

    def __init__(self):
        # Estrategias em dicionario, como as vizinhancas do labirinto: incluir
        # uma nova busca local e uma linha aqui + um metodo, sem tocar em
        # nenhum algoritmo.
        self.buscas_locais = {
            None: None,
            'nenhuma': None,
            '2opt': self._dois_opt_completo,
            '2opt_vizinhos': self._dois_opt_vizinhos,
        }

        self.mutacoes = {
            # inversao troca 2 arestas; troca simples mexe em 4; insercao em 3.
            # Em TSP simetrico a inversao e a mais alinhada ao objetivo -- e
            # exatamente o movimento do 2-opt, so que aplicado as cegas.
            'inversao': self._mutacao_inversao,
            'troca': self._mutacao_troca,
            'insercao': self._mutacao_insercao,
        }

        self.modos_pso = {
            'chaves': self._pso_chaves_aleatorias,
            'trocas': self._pso_sequencia_trocas,
        }

        # Convergencia da ULTIMA execucao, para os graficos.
        self.ultima_evolucao = None

        self.rng = random.Random()
        self.rng_np = np.random.default_rng()

    # ==================================================================
    # INFRAESTRUTURA COMUM
    # ==================================================================

    def _preparar(self, instancia, orcamento, semente, modo_orcamento=None):
        """Zera contadores, fixa a semente e devolve o orcamento efetivo.

        Semente fixa importa mais aqui do que no labirinto: as tres tecnicas
        sao estocasticas, e sem semente duas execucoes do mesmo codigo dao
        numeros diferentes. Comparar tecnicas exige poder repetir a rodada.
        """
        instancia.reiniciar_contadores()
        self.rng = random.Random(semente)
        self.rng_np = np.random.default_rng(semente)
        self._historico = []
        self._modo_orcamento = modo_orcamento or self.MODO_ORCAMENTO
        if self._modo_orcamento not in ('avaliacoes', 'esforco'):
            raise ValueError(f'Modo de orcamento desconhecido: {self._modo_orcamento}')
        return orcamento or self.ORCAMENTO_AVALIACOES

    def _esforco(self, instancia):
        """Quanto do orcamento ja foi gasto, na unidade do MODO em uso."""
        if self._modo_orcamento == 'avaliacoes':
            return float(instancia.avaliacoes)
        return self._esforco_real(instancia)

    @staticmethod
    def _esforco_real(instancia):
        """Esforco de fato gasto, sempre na mesma escala, independente do modo.

        Reportado no relatorio mesmo quando o orcamento e cobrado em avaliacoes
        -- e assim que fica visivel que um algoritmo memetico gastou muito mais
        do que o teto nominal sugeria.
        """
        return instancia.avaliacoes + instancia.consultas / instancia.dimensao

    def _cabe(self, instancia, orcamento, lote):
        """Se ainda cabe mais um lote (uma geracao, um enxame, uma colonia).

        O lote e contado em avaliacoes de rota; o que a busca local vai gastar
        DENTRO dele nao e previsivel, entao entra na conta da checagem seguinte.
        Ou seja, o orcamento pode ser estourado por uma fracao de lote -- o
        `esforco_final` do relatorio mostra por quanto.
        """
        return self._esforco(instancia) + lote <= orcamento

    def _registrar_evolucao(self, nome, parametros, instancia=None):
        self.ultima_evolucao = {
            'algoritmo': nome,
            'parametros': dict(parametros, modo_orcamento=self._modo_orcamento),
            'historico': list(self._historico),
            'esforco_final': self._esforco_real(instancia) if instancia else None,
        }

    def _anotar(self, iteracao, instancia, melhor, medio=None):
        """Um ponto da curva de convergencia. O custo MEDIO da populacao entra
        junto porque a distancia entre medio e melhor e o que mostra perda de
        diversidade: quando as duas curvas colam, o algoritmo parou de explorar.
        """
        self._historico.append({
            'iteracao': iteracao,
            'avaliacoes': instancia.avaliacoes,
            'consultas': instancia.consultas,
            # eixo x da convergencia: na unidade que esta pagando a conta, senao
            # a curva de um algoritmo memetico parece avancar de graca
            'esforco': self._esforco(instancia),
            'melhor': melhor,
            'medio': medio if medio is not None else melhor,
        })

    def _atingiu_otimo(self, instancia, custo):
        if not self.PARAR_NO_OTIMO:
            return False
        otimo = instancia.otimo_conhecido
        if otimo is None or not instancia.metrica_oficial:
            return False
        return custo <= otimo + 1e-9

    @staticmethod
    def _canonizar(rota):
        """Rotaciona o ciclo para comecar na cidade 0.

        A rota e um CICLO: as n rotacoes de uma mesma sequencia sao a mesma
        solucao com o mesmo custo. Ancorar a cidade 0 na primeira posicao corta
        n solucoes equivalentes do espaco de busca sem perder nenhuma solucao
        real, e ainda deixa individuos comparaveis entre si no cruzamento.
        """
        rota = list(rota)
        if rota[0] == 0:
            return rota
        i = rota.index(0)
        return rota[i:] + rota[:i]

    def _rota_aleatoria(self, n):
        resto = list(range(1, n))
        self.rng.shuffle(resto)
        return [0] + resto

    def _vizinho_mais_proximo(self, instancia, inicio=0):
        """Construcao gulosa: sempre para a cidade nao visitada mais proxima.

        E o baseline classico e tambem uma boa semente. Tipicamente fica 20-25%
        acima do otimo, e o defeito e sempre o mesmo: as ultimas cidades
        sobram espalhadas e a rota volta atravessando o mapa.
        """
        n = instancia.dimensao
        matriz = instancia.matriz
        naovisitadas = np.ones(n, dtype=bool)
        naovisitadas[inicio] = False
        rota = [inicio]
        atual = inicio

        for _ in range(n - 1):
            candidatas = np.flatnonzero(naovisitadas)
            proxima = int(candidatas[np.argmin(matriz[atual, candidatas])])
            naovisitadas[proxima] = False
            rota.append(proxima)
            atual = proxima

        instancia.registrar_consultas(n * (n - 1) // 2)
        return self._canonizar(rota)

    # ---- Busca local (2-opt) ----

    def _aplicar_busca_local(self, tipo, instancia, rota, custo):
        funcao = self.buscas_locais.get(tipo)
        if funcao is None:
            return rota, custo
        return funcao(instancia, rota, custo)

    def _dois_opt_completo(self, instancia, rota, custo):
        """2-opt classico: inverte um trecho, o que equivale a trocar DUAS
        arestas. Varredura completa com primeira melhora, repetida ate nao
        haver mais movimento vantajoso.

        Nunca recalcula a rota inteira: o ganho de um movimento e
            delta = d(a,c) + d(b,e) - d(a,b) - d(c,e)
        ou seja, 4 consultas em vez de n. E o que torna viavel rodar busca
        local dentro de uma meta-heuristica.

        Cada passada aplica TODAS as melhoras que encontra e so termina no fim
        da varredura. A versao que abandonava a varredura na primeira melhora
        parecia equivalente (o laco externo reinicia), mas gastava uma passada
        inteira por melhora: com o limite de seguranca em 40, uma rota aleatoria
        recebia 40 correcoes e paravam ali -- terminava em 841 no eil51 em vez
        de ~500. Por isso `a` e `b` sao relidos a cada teste: a inversao
        anterior pode ter mudado quem esta na posicao i.
        """
        rota = list(rota)
        n = len(rota)
        matriz = instancia.matriz
        consultas = 0
        passadas = 0

        melhorou = True
        while melhorou and passadas < self.BL_MAX_PASSADAS:
            melhorou = False
            passadas += 1
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    a, b = rota[i - 1], rota[i]
                    c, e = rota[j], rota[(j + 1) % n]
                    if a == e:
                        continue
                    consultas += 4
                    delta = (matriz[a, c] + matriz[b, e]
                             - matriz[a, b] - matriz[c, e])
                    if delta < -1e-12:
                        rota[i:j + 1] = reversed(rota[i:j + 1])
                        custo += delta
                        melhorou = True

        instancia.registrar_consultas(consultas)
        # float() nativo: o delta vem da matriz numpy e contaminaria o custo com
        # np.float64, que aparece feio no relatorio e nos dicionarios de saida
        return self._canonizar(rota), float(custo)

    def _dois_opt_vizinhos(self, instancia, rota, custo):
        """2-opt restrito as listas de candidatos.

        A varredura completa e O(n^2) POR PASSADA -- proibitivo acima de umas
        poucas centenas de cidades. Aqui, para cada cidade b, so testamos
        reconectar com seus k vizinhos mais proximos: se a aresta nova (a,c)
        precisa ser curta para o movimento compensar, olhar cidades distantes e
        desperdicio. Cai para O(nk) por passada.

        Preco: deixa de examinar movimentos que a varredura completa veria,
        entao NAO garante o mesmo otimo local.

        Na pratica isso nao significa resultado pior. Medido no eil51, a partir
        da mesma rota aleatoria (custo 1670): completo -> 478, restrito -> 449.
        Os dois sao primeira-melhora, so mudam a ORDEM em que os movimentos
        aparecem, e ordem diferente leva a otimo local diferente. Testar
        primeiro as reconexoes curtas -- que e o que a lista de candidatos faz --
        tende a levar a um otimo local melhor, alem de mais rapido.
        """
        rota = list(rota)
        n = len(rota)
        matriz = instancia.matriz
        vizinhos = instancia.vizinhos_proximos(self.BL_CANDIDATOS)
        consultas = 0
        passadas = 0

        melhorou = True
        while melhorou and passadas < self.BL_MAX_PASSADAS:
            melhorou = False
            passadas += 1
            posicao = np.empty(n, dtype=int)
            posicao[rota] = np.arange(n)

            for i in range(1, n - 1):
                a, b = rota[i - 1], rota[i]
                for c in vizinhos[b]:
                    j = int(posicao[c])
                    if j <= i:
                        continue
                    e = rota[(j + 1) % n]
                    if a == e:
                        continue
                    consultas += 4
                    delta = (matriz[a, c] + matriz[b, e]
                             - matriz[a, b] - matriz[c, e])
                    if delta < -1e-12:
                        rota[i:j + 1] = reversed(rota[i:j + 1])
                        # o trecho invertido precisa ter as posicoes corrigidas
                        # agora: `posicao` e o indice que localiza o candidato,
                        # e um indice desatualizado testaria movimentos que nao
                        # existem mais
                        posicao[np.asarray(rota[i:j + 1])] = np.arange(i, j + 1)
                        custo += delta
                        melhorou = True
                        break   # sai so do laco de candidatos: `b` mudou

        instancia.registrar_consultas(consultas)
        # float() nativo: o delta vem da matriz numpy e contaminaria o custo com
        # np.float64, que aparece feio no relatorio e nos dicionarios de saida
        return self._canonizar(rota), float(custo)

    # ==================================================================
    # REFERENCIA DE PARTIDA
    # ==================================================================

    def referencia_gulosa(self, instancia):
        """Melhor rota do vizinho mais proximo, testando todas as partidas.

        NAO e um dos algoritmos comparados -- e a linha de base contra a qual as
        tres meta-heuristicas se justificam. Custa n avaliacoes (51 no eil51,
        contra 20.000 das meta-heuristicas), entao qualquer tecnica que nao
        supere isso com folga nao esta pagando o proprio custo.

        Nao contabiliza esforco: e chamada fora da execucao dos algoritmos, para
        nao poluir os contadores de quem esta sendo medido.
        """
        melhor_rota, melhor_custo = None, float('inf')
        for cidade in range(instancia.dimensao):
            rota = self._vizinho_mais_proximo(instancia, inicio=cidade)
            custo = instancia.custo_silencioso(rota)
            if custo < melhor_custo:
                melhor_rota, melhor_custo = rota, custo
        instancia.reiniciar_contadores()
        return melhor_rota, melhor_custo

    # ==================================================================
    # ALGORITMO GENETICO
    # ==================================================================
    # REPRESENTACAO: permutacao das n cidades, com a cidade 0 ancorada na
    # posicao 0 (ver _canonizar). Cromossomo = a propria ordem de visita.
    #
    # Por que nao cruzamento de um ponto? Porque cortar e colar dois pedacos de
    # permutacoes diferentes gera cidade repetida e cidade faltando -- solucao
    # invalida. O OX (Order Crossover) copia um trecho de um pai e preenche o
    # resto na ORDEM RELATIVA do outro, o que sempre devolve permutacao valida
    # e preserva a informacao que importa em TSP: sequencia de vizinhanca.
    # ==================================================================

    def _mutacao_inversao(self, rota):
        """Inverte um trecho: mexe em exatamente 2 arestas."""
        n = len(rota)
        i, j = sorted(self.rng.sample(range(1, n), 2))
        rota[i:j + 1] = reversed(rota[i:j + 1])
        return rota

    def _mutacao_troca(self, rota):
        """Troca duas cidades de lugar: mexe em ate 4 arestas."""
        n = len(rota)
        i, j = self.rng.sample(range(1, n), 2)
        rota[i], rota[j] = rota[j], rota[i]
        return rota

    def _mutacao_insercao(self, rota):
        """Remove uma cidade e reinsere em outra posicao: mexe em 3 arestas."""
        n = len(rota)
        i, j = self.rng.sample(range(1, n), 2)
        cidade = rota.pop(i)
        rota.insert(j, cidade)
        return rota

    def _cruzamento_ox(self, pai, mae):
        """Order Crossover. Mantem o trecho [a,b] do pai e completa com as
        cidades restantes na ordem em que aparecem na mae."""
        n = len(pai)
        a, b = sorted(self.rng.sample(range(1, n), 2))

        filho = [-1] * n
        filho[0] = 0
        filho[a:b + 1] = pai[a:b + 1]

        usadas = set(filho[a:b + 1])
        usadas.add(0)
        resto = [c for c in mae if c not in usadas]

        indice = 0
        for posicao in list(range(1, a)) + list(range(b + 1, n)):
            filho[posicao] = resto[indice]
            indice += 1
        return filho

    def _torneio(self, populacao, custos, tamanho):
        """Seleciona o melhor de `tamanho` sorteados. Pressao seletiva ajustavel
        sem precisar normalizar custo em aptidao (o problema e de MINIMIZACAO,
        e roleta proporcional exigiria inverter e escalar os valores)."""
        candidatos = self.rng.sample(range(len(populacao)), tamanho)
        vencedor = min(candidatos, key=lambda i: custos[i])
        return populacao[vencedor]

    def ag_alg(self, instancia, busca_local=None, orcamento=None, semente=None,
               **params):
        """Algoritmo Genetico com OX, mutacao por inversao, torneio e elitismo.

        Params aceitos: populacao, elite, torneio, taxa_mutacao,
        taxa_cruzamento, fracao_gulosa, paciencia, mutacao.

        Quando `busca_local` esta ligado, o AG vira MEMETICO: cada filho tem
        chance `fracao_memetica` de ser refinado por 2-opt, e o refinamento e
        gravado no cromossomo (aprendizado lamarckiano).

        A fracao existe por um motivo medido, nao por economia: refinar apenas
        o MELHOR de cada geracao piorou o resultado no eil51 (437 contra 434 do
        AG puro). O refino cria um individuo muito superior aos demais, ele
        vence todos os torneios, a populacao vira copia dele e a busca morre.
        Espalhar o refino por uma fracao dos filhos leva a melhora para dentro
        do pool genetico em vez de concentra-la num unico cromossomo.
        """
        orcamento = self._preparar(instancia, orcamento, semente,
                                   params.get('modo_orcamento'))
        n = instancia.dimensao

        populacao_tam = params.get('populacao', self.AG_POPULACAO)
        elite = params.get('elite', self.AG_ELITE)
        torneio = params.get('torneio', self.AG_TORNEIO)
        taxa_mutacao = params.get('taxa_mutacao', self.AG_TAXA_MUTACAO)
        taxa_cruzamento = params.get('taxa_cruzamento', self.AG_TAXA_CRUZAMENTO)
        fracao_gulosa = params.get('fracao_gulosa', self.AG_FRACAO_GULOSA)
        fracao_memetica = params.get('fracao_memetica', self.AG_FRACAO_MEMETICA)
        paciencia = params.get('paciencia', self.AG_PACIENCIA)
        sem_clones = params.get('sem_clones', self.AG_SEM_CLONES)
        mutar = self.mutacoes[params.get('mutacao', self.AG_MUTACAO)]

        inicio = time.perf_counter()

        # --- populacao inicial: mistura gulosa + aleatoria ---
        # Semear com vizinho mais proximo poe o AG a ~20% do otimo na geracao 0
        # em vez de ~250%. O risco e a semente dominar e a busca virar refino
        # local de uma unica ideia, por isso e uma FRACAO, nao a populacao toda.
        quantidade_gulosa = max(0, min(int(populacao_tam * fracao_gulosa), n))
        populacao = [self._vizinho_mais_proximo(instancia, inicio=self.rng.randrange(n))
                     for _ in range(quantidade_gulosa)]
        populacao += [self._rota_aleatoria(n)
                      for _ in range(populacao_tam - quantidade_gulosa)]
        custos = [instancia.custo_rota(r) for r in populacao]

        indice_melhor = int(np.argmin(custos))
        melhor_rota = list(populacao[indice_melhor])
        melhor_custo = custos[indice_melhor]

        geracoes = 0
        estagnado = 0
        self._anotar(0, instancia, melhor_custo, float(np.mean(custos)))

        while self._cabe(instancia, orcamento, populacao_tam):
            if self._atingiu_otimo(instancia, melhor_custo):
                break
            geracoes += 1

            ordem = sorted(range(populacao_tam), key=lambda i: custos[i])
            nova_populacao = [list(populacao[i]) for i in ordem[:elite]]
            assinaturas = {tuple(r) for r in nova_populacao} if sem_clones else None

            while len(nova_populacao) < populacao_tam:
                pai = self._torneio(populacao, custos, torneio)
                if self.rng.random() < taxa_cruzamento:
                    mae = self._torneio(populacao, custos, torneio)
                    filho = self._cruzamento_ox(pai, mae)
                else:
                    filho = list(pai)
                if self.rng.random() < taxa_mutacao:
                    filho = mutar(filho)
                # a trava do orcamento entra AQUI porque um unico 2-opt completo
                # custa centenas de avaliacoes equivalentes: sem ela, uma geracao
                # inteira de refinamentos estourava o teto em ~12% antes da
                # proxima checagem
                if (busca_local and self.rng.random() < fracao_memetica
                        and self._cabe(instancia, orcamento, 0)):
                    filho, _ = self._aplicar_busca_local(
                        busca_local, instancia, filho, instancia.custo_silencioso(filho))

                # Clone na populacao e voto duplicado no torneio: acelera a
                # convergencia sem trazer informacao nova. Mutar ate diferir
                # custa pouco e mantem a pressao de diversidade.
                if sem_clones:
                    tentativas = 0
                    while tuple(filho) in assinaturas and tentativas < 5:
                        filho = mutar(filho)
                        tentativas += 1
                    assinaturas.add(tuple(filho))

                nova_populacao.append(filho)

            populacao = nova_populacao
            custos = [instancia.custo_rota(r) for r in populacao]

            indice_melhor = int(np.argmin(custos))
            if custos[indice_melhor] < melhor_custo:
                melhor_rota = list(populacao[indice_melhor])
                melhor_custo = custos[indice_melhor]
                estagnado = 0
            else:
                estagnado += 1

            # --- reinicio parcial ---
            # Estagnou = populacao convergiu para uma bacia. Trocar a cauda por
            # individuos novos e mais barato que aumentar mutacao (que degrada
            # tambem os bons) e preserva a elite ja conquistada.
            if estagnado >= paciencia:
                estagnado = 0
                mantidos = sorted(range(populacao_tam), key=lambda i: custos[i])[:elite]
                populacao = [list(populacao[i]) for i in mantidos]
                populacao += [self._rota_aleatoria(n)
                              for _ in range(populacao_tam - elite)]
                custos = [instancia.custo_rota(r) for r in populacao]

            self._anotar(geracoes, instancia, melhor_custo, float(np.mean(custos)))

        melhor_rota, melhor_custo = self._aplicar_busca_local(
            busca_local, instancia, melhor_rota, melhor_custo)
        self._anotar(geracoes, instancia, melhor_custo)

        tempo = time.perf_counter() - inicio
        self._registrar_evolucao('AG', {
            'populacao': populacao_tam, 'elite': elite, 'torneio': torneio,
            'taxa_mutacao': taxa_mutacao, 'taxa_cruzamento': taxa_cruzamento,
            'mutacao': params.get('mutacao', self.AG_MUTACAO),
            'geracoes': geracoes, 'busca_local': busca_local or 'nenhuma',
        }, instancia)
        return self._canonizar(melhor_rota), melhor_custo, geracoes, instancia.avaliacoes, tempo

    # ==================================================================
    # PSO
    # ==================================================================
    # O PSO nasceu continuo: posicao e velocidade sao vetores reais. TSP e
    # combinatorio, entao ou se adapta a REPRESENTACAO ou se adaptam os
    # OPERADORES. Os dois caminhos estao implementados porque produzem
    # comportamentos diferentes e a comparacao entre eles e informativa:
    #
    #  'chaves'  -> chaves aleatorias. A particula e um vetor real em [0,1]^n e
    #               a rota sai do argsort. Preserva as equacoes canonicas do
    #               PSO (inercia, cognitivo, social) intactas. Preco: a
    #               decodificacao e muitos-para-um, entao vizinhos no espaco
    #               continuo nem sempre sao vizinhos no espaco de rotas -- a
    #               paisagem chega deformada.
    #
    #  'trocas'  -> sequencia de trocas. A particula E a permutacao e a
    #               velocidade e uma LISTA DE TRANSPOSICOES. Subtrair posicoes
    #               = "que trocas levam x ate o alvo"; somar velocidades =
    #               concatenar listas; multiplicar por w = manter cada troca com
    #               probabilidade w. Opera direto no espaco certo, mas as
    #               equacoes deixam de ser as do PSO original.
    # ==================================================================

    def _decodificar_chaves(self, chaves):
        """Vetor real -> permutacao, pela ordem crescente das chaves."""
        return self._canonizar(list(np.argsort(chaves, kind='stable')))

    def _sequencia_de_trocas(self, origem, destino):
        """Lista de transposicoes que transforma `origem` em `destino`.

        E a "subtracao" do PSO discreto: destino - origem. Percorre as posicoes
        e, onde diverge, traz a cidade certa de onde ela estiver.
        """
        atual = list(origem)
        posicao = {cidade: i for i, cidade in enumerate(atual)}
        trocas = []
        for i in range(1, len(atual)):
            if atual[i] == destino[i]:
                continue
            j = posicao[destino[i]]
            trocas.append((i, j))
            posicao[atual[i]], posicao[atual[j]] = j, i
            atual[i], atual[j] = atual[j], atual[i]
        return trocas

    @staticmethod
    def _aplicar_trocas(rota, trocas):
        rota = list(rota)
        for i, j in trocas:
            rota[i], rota[j] = rota[j], rota[i]
        return rota

    def pso_alg(self, instancia, busca_local=None, orcamento=None, semente=None,
                **params):
        """Enxame de particulas. `modo` escolhe a adaptacao ao TSP.

        Params aceitos: particulas, modo, cognitivo, social, inercia_inicial,
        inercia_final, velocidade_max.

        A inercia decai linearmente do inicial ao final ao longo do orcamento:
        comeca exploratorio (particula mantem o proprio rumo) e termina
        intensificando (particula se rende ao melhor global). Inercia fixa alta
        nao converge; fixa baixa vira busca gulosa em volta do gbest.
        """
        modo = params.get('modo', self.PSO_MODO)
        funcao = self.modos_pso.get(modo)
        if funcao is None:
            raise ValueError(f'Modo de PSO desconhecido: {modo}')
        return funcao(instancia, busca_local, orcamento, semente, params)

    def _pso_chaves_aleatorias(self, instancia, busca_local, orcamento, semente, params):
        orcamento = self._preparar(instancia, orcamento, semente,
                                   params.get('modo_orcamento'))
        n = instancia.dimensao

        particulas = params.get('particulas', self.PSO_PARTICULAS)
        c1 = params.get('cognitivo', self.PSO_COGNITIVO)
        c2 = params.get('social', self.PSO_SOCIAL)
        w_ini = params.get('inercia_inicial', self.PSO_INERCIA_INICIAL)
        w_fim = params.get('inercia_final', self.PSO_INERCIA_FINAL)
        v_max = params.get('velocidade_max', self.PSO_VELOCIDADE_MAX)

        inicio = time.perf_counter()

        x = self.rng_np.random((particulas, n))
        v = self.rng_np.uniform(-v_max, v_max, (particulas, n))

        # Semeadura gulosa: uma fracao das particulas nasce sobre uma rota do
        # vizinho mais proximo, codificada de volta em chaves como ranks
        # normalizados. Sem isso o PSO por chaves aleatorias parte de ~1100 no
        # eil51 (rota sorteada) e termina em ~820: ele nao consegue montar a
        # estrutura global do zero, porque a decodificacao por argsort quebra a
        # vizinhanca -- mexer numa chave reordena varias cidades de uma vez.
        quantidade_gulosa = max(0, min(int(particulas * params.get(
            'fracao_gulosa', self.PSO_FRACAO_GULOSA)), n))
        for p in range(quantidade_gulosa):
            rota = self._vizinho_mais_proximo(instancia, inicio=self.rng.randrange(n))
            x[p, np.asarray(rota)] = np.linspace(0.0, 1.0, n)

        rotas = [self._decodificar_chaves(x[p]) for p in range(particulas)]
        custos = np.array([instancia.custo_rota(r) for r in rotas])

        p_melhor_x = x.copy()
        p_melhor_custo = custos.copy()
        g = int(np.argmin(custos))
        melhor_rota, melhor_custo = list(rotas[g]), float(custos[g])
        g_melhor_x = x[g].copy()

        iteracoes = 0
        self._anotar(0, instancia, melhor_custo, float(custos.mean()))

        while self._cabe(instancia, orcamento, particulas):
            if self._atingiu_otimo(instancia, melhor_custo):
                break
            iteracoes += 1

            progresso = min(1.0, instancia.avaliacoes / orcamento)
            w = w_ini + (w_fim - w_ini) * progresso

            r1 = self.rng_np.random((particulas, n))
            r2 = self.rng_np.random((particulas, n))
            v = (w * v
                 + c1 * r1 * (p_melhor_x - x)
                 + c2 * r2 * (g_melhor_x[None, :] - x))
            v = np.clip(v, -v_max, v_max)
            x = np.clip(x + v, 0.0, 1.0)

            rotas = [self._decodificar_chaves(x[p]) for p in range(particulas)]
            custos = np.array([instancia.custo_rota(r) for r in rotas])

            melhoraram = custos < p_melhor_custo
            p_melhor_x[melhoraram] = x[melhoraram]
            p_melhor_custo[melhoraram] = custos[melhoraram]

            g = int(np.argmin(custos))
            if custos[g] < melhor_custo:
                melhor_rota, melhor_custo = list(rotas[g]), float(custos[g])
                g_melhor_x = x[g].copy()

                if busca_local:
                    rota_refinada, custo_refinado = self._aplicar_busca_local(
                        busca_local, instancia, melhor_rota, melhor_custo)
                    if custo_refinado < melhor_custo:
                        melhor_rota, melhor_custo = rota_refinada, custo_refinado
                        # reinjeta o refino no enxame: as chaves da rota
                        # refinada sao reconstruidas como ranks normalizados,
                        # senao o 2-opt melhoraria o relatorio sem nunca
                        # influenciar a busca.
                        chaves = np.empty(n)
                        chaves[np.asarray(melhor_rota)] = np.linspace(0, 1, n)
                        g_melhor_x = chaves

            self._anotar(iteracoes, instancia, melhor_custo, float(custos.mean()))

        melhor_rota, melhor_custo = self._aplicar_busca_local(
            busca_local, instancia, melhor_rota, melhor_custo)
        self._anotar(iteracoes, instancia, melhor_custo)

        tempo = time.perf_counter() - inicio
        self._registrar_evolucao('PSO', {
            'modo': 'chaves aleatorias', 'particulas': particulas,
            'cognitivo': c1, 'social': c2, 'inercia': f'{w_ini}->{w_fim}',
            'iteracoes': iteracoes, 'busca_local': busca_local or 'nenhuma',
        }, instancia)
        return self._canonizar(melhor_rota), melhor_custo, iteracoes, instancia.avaliacoes, tempo

    def _pso_sequencia_trocas(self, instancia, busca_local, orcamento, semente, params):
        orcamento = self._preparar(instancia, orcamento, semente,
                                   params.get('modo_orcamento'))
        n = instancia.dimensao

        particulas = params.get('particulas', self.PSO_PARTICULAS)
        c1 = params.get('cognitivo', self.PSO_COGNITIVO)
        c2 = params.get('social', self.PSO_SOCIAL)
        w_ini = params.get('inercia_inicial', self.PSO_INERCIA_INICIAL)
        w_fim = params.get('inercia_final', self.PSO_INERCIA_FINAL)

        # c1 e c2 viram PROBABILIDADE de herdar cada troca, entao precisam
        # cair em [0,1]. Divido por 2 para manter a mesma escala de 1.5 que o
        # modo continuo usa, sem inventar outro parametro no menu.
        prob_cognitivo = min(1.0, c1 / 2.0)
        prob_social = min(1.0, c2 / 2.0)

        inicio = time.perf_counter()

        # teto da velocidade. Com o teto em n, uma unica iteracao podia aplicar
        # 51 transposicoes e reembaralhar a particula inteira -- PSO com custo
        # de PSO e comportamento de busca aleatoria (media 595 no eil51, com
        # desvio enorme entre sementes). Limitando a n/4 a particula passa a se
        # deslocar, nao a teletransportar.
        teto_trocas = max(2, int(n * params.get('fracao_trocas', self.PSO_FRACAO_TROCAS)))

        quantidade_gulosa = max(0, min(int(particulas * params.get(
            'fracao_gulosa', self.PSO_FRACAO_GULOSA)), n))
        rotas = [self._vizinho_mais_proximo(instancia, inicio=self.rng.randrange(n))
                 for _ in range(quantidade_gulosa)]
        rotas += [self._rota_aleatoria(n) for _ in range(particulas - quantidade_gulosa)]
        velocidades = [[] for _ in range(particulas)]
        custos = np.array([instancia.custo_rota(r) for r in rotas])

        p_melhor_rota = [list(r) for r in rotas]
        p_melhor_custo = custos.copy()
        g = int(np.argmin(custos))
        melhor_rota, melhor_custo = list(rotas[g]), float(custos[g])

        iteracoes = 0
        self._anotar(0, instancia, melhor_custo, float(custos.mean()))

        while self._cabe(instancia, orcamento, particulas):
            if self._atingiu_otimo(instancia, melhor_custo):
                break
            iteracoes += 1

            progresso = min(1.0, instancia.avaliacoes / orcamento)
            w = w_ini + (w_fim - w_ini) * progresso

            for p in range(particulas):
                # w * v : mantem cada troca antiga com probabilidade w
                nova_v = [t for t in velocidades[p] if self.rng.random() < w]
                # + c1 * (pbest - x)
                for troca in self._sequencia_de_trocas(rotas[p], p_melhor_rota[p]):
                    if self.rng.random() < prob_cognitivo:
                        nova_v.append(troca)
                # + c2 * (gbest - x)
                for troca in self._sequencia_de_trocas(rotas[p], melhor_rota):
                    if self.rng.random() < prob_social:
                        nova_v.append(troca)

                if len(nova_v) > teto_trocas:
                    nova_v = nova_v[:teto_trocas]

                velocidades[p] = nova_v
                rotas[p] = self._canonizar(self._aplicar_trocas(rotas[p], nova_v))

            custos = np.array([instancia.custo_rota(r) for r in rotas])
            for p in range(particulas):
                if custos[p] < p_melhor_custo[p]:
                    p_melhor_custo[p] = custos[p]
                    p_melhor_rota[p] = list(rotas[p])

            g = int(np.argmin(custos))
            if custos[g] < melhor_custo:
                melhor_rota, melhor_custo = list(rotas[g]), float(custos[g])
                if busca_local:
                    melhor_rota, melhor_custo = self._aplicar_busca_local(
                        busca_local, instancia, melhor_rota, melhor_custo)

            self._anotar(iteracoes, instancia, melhor_custo, float(custos.mean()))

        melhor_rota, melhor_custo = self._aplicar_busca_local(
            busca_local, instancia, melhor_rota, melhor_custo)
        self._anotar(iteracoes, instancia, melhor_custo)

        tempo = time.perf_counter() - inicio
        self._registrar_evolucao('PSO', {
            'modo': 'sequencia de trocas', 'particulas': particulas,
            'prob_cognitivo': prob_cognitivo, 'prob_social': prob_social,
            'inercia': f'{w_ini}->{w_fim}', 'iteracoes': iteracoes,
            'busca_local': busca_local or 'nenhuma',
        }, instancia)
        return self._canonizar(melhor_rota), melhor_custo, iteracoes, instancia.avaliacoes, tempo

    # ==================================================================
    # ACO
    # ==================================================================
    # REPRESENTACAO: a solucao nao esta na formiga, esta na MATRIZ DE FEROMONIO.
    # Cada formiga so constroi uma rota lendo tau (memoria coletiva) e eta=1/d
    # (visibilidade local) na regra de transicao:
    #
    #       p(i->j)  proporcional a  tau(i,j)^alfa * eta(i,j)^beta
    #
    # alfa e beta sao o dial exploracao x intensificacao mais direto que existe:
    #   beta = 0 -> ignora distancia, busca cega guiada so por reforco
    #   alfa = 0 -> ignora feromonio, e o vizinho mais proximo estocastico
    # O padrao (alfa=1, beta=4) e a faixa que a literatura reporta como boa em
    # TSP euclidiano: guloso o suficiente para nao perder tempo, com feromonio
    # pesando o bastante para corrigir o guloso.
    #
    # Deposito estilo MAX-MIN: apenas UMA formiga reforca por iteracao, com
    # tau preso entre tau_min e tau_max. O Ant System original deixa todas
    # depositarem, o que dilui o sinal; sem os limites, a melhor rota vira um
    # sumidouro de feromonio e o enxame estagna.
    # ==================================================================

    def aco_alg(self, instancia, busca_local=None, orcamento=None, semente=None,
                **params):
        """Colonia de formigas (MMAS-lite) com listas de candidatos.

        Params aceitos: formigas, alfa, beta, evaporacao, candidatos,
        deposito ('melhor_global' | 'melhor_iteracao'), limites.
        """
        orcamento = self._preparar(instancia, orcamento, semente,
                                   params.get('modo_orcamento'))
        n = instancia.dimensao

        formigas = params.get('formigas', self.ACO_FORMIGAS)
        alfa = params.get('alfa', self.ACO_ALFA)
        beta = params.get('beta', self.ACO_BETA)
        rho = params.get('evaporacao', self.ACO_EVAPORACAO)
        k_candidatos = min(params.get('candidatos', self.ACO_CANDIDATOS), n - 1)
        deposito = params.get('deposito', self.ACO_DEPOSITO)
        usar_limites = params.get('limites', self.ACO_LIMITES_MMAS)

        inicio = time.perf_counter()

        matriz = instancia.matriz
        # eta = 1/d. O piso evita divisao por zero quando duas cidades tem a
        # mesma coordenada (acontece em algumas instancias da TSPLIB).
        with np.errstate(divide='ignore'):
            eta = 1.0 / np.maximum(matriz, 1e-10)
        np.fill_diagonal(eta, 0.0)

        vizinhos = instancia.vizinhos_proximos(k_candidatos)

        # semente de referencia: o guloso define a escala inicial de tau
        rota_guloso = self._vizinho_mais_proximo(instancia, inicio=0)
        custo_guloso = instancia.custo_rota(rota_guloso)
        tau_0 = 1.0 / max(rho * custo_guloso, 1e-12)
        tau = np.full((n, n), tau_0)

        melhor_rota, melhor_custo = list(rota_guloso), custo_guloso
        iteracoes = 0
        self._anotar(0, instancia, melhor_custo)

        while self._cabe(instancia, orcamento, formigas):
            if self._atingiu_otimo(instancia, melhor_custo):
                break
            iteracoes += 1

            # a atracao e recalculada UMA vez por iteracao (n^2 vetorizado) e
            # depois so consultada por linha. Recalcular por passo de formiga
            # seria o gargalo do algoritmo.
            atracao = (tau ** alfa) * (eta ** beta)

            rotas_iteracao = []
            custos_iteracao = []
            for _ in range(formigas):
                rota = self._construir_rota_formiga(instancia, n, atracao, vizinhos)
                custo = instancia.custo_rota(rota)
                rotas_iteracao.append(rota)
                custos_iteracao.append(custo)

            indice = int(np.argmin(custos_iteracao))
            rota_iter = rotas_iteracao[indice]
            custo_iter = custos_iteracao[indice]

            # busca local so na melhor da iteracao: ACO + 2-opt e a combinacao
            # classica, porque a formiga acerta a estrutura global e o 2-opt
            # limpa os cruzamentos que sobraram
            if busca_local:
                rota_iter, custo_iter = self._aplicar_busca_local(
                    busca_local, instancia, rota_iter, custo_iter)

            if custo_iter < melhor_custo:
                melhor_rota, melhor_custo = list(rota_iter), custo_iter

            # --- evaporacao + deposito ---
            tau *= (1.0 - rho)

            if deposito == 'melhor_iteracao':
                rota_reforco, custo_reforco = rota_iter, custo_iter
            else:
                rota_reforco, custo_reforco = melhor_rota, melhor_custo

            incremento = 1.0 / max(custo_reforco, 1e-12)
            arestas = np.asarray(rota_reforco)
            proximas = np.roll(arestas, -1)
            tau[arestas, proximas] += incremento
            tau[proximas, arestas] += incremento   # instancia simetrica

            if usar_limites:
                tau_max = 1.0 / max(rho * melhor_custo, 1e-12)
                tau_min = tau_max / (2.0 * n)
                np.clip(tau, tau_min, tau_max, out=tau)

            self._anotar(iteracoes, instancia, melhor_custo,
                         float(np.mean(custos_iteracao)))

        melhor_rota, melhor_custo = self._aplicar_busca_local(
            busca_local, instancia, melhor_rota, melhor_custo)
        self._anotar(iteracoes, instancia, melhor_custo)

        tempo = time.perf_counter() - inicio
        self._registrar_evolucao('ACO', {
            'formigas': formigas, 'alfa': alfa, 'beta': beta, 'evaporacao': rho,
            'candidatos': k_candidatos, 'deposito': deposito,
            'limites_mmas': usar_limites, 'iteracoes': iteracoes,
            'busca_local': busca_local or 'nenhuma',
        }, instancia)
        return self._canonizar(melhor_rota), melhor_custo, iteracoes, instancia.avaliacoes, tempo

    def _construir_rota_formiga(self, instancia, n, atracao, vizinhos):
        """Uma formiga: parte de cidade aleatoria e escolhe por roleta.

        A lista de candidatos e consultada primeiro; so quando TODOS os k
        vizinhos proximos ja foram visitados e que a formiga olha o mapa
        inteiro. No fim da rota isso acontece sempre -- e justamente ali que o
        vizinho mais proximo puro se estraga, e o feromonio ajuda a decidir.
        """
        atual = int(self.rng_np.integers(n))
        rota = [atual]
        naovisitadas = np.ones(n, dtype=bool)
        naovisitadas[atual] = False

        for _ in range(n - 1):
            candidatas = vizinhos[atual][naovisitadas[vizinhos[atual]]]
            if candidatas.size == 0:
                candidatas = np.flatnonzero(naovisitadas)

            pesos = atracao[atual, candidatas]
            soma = float(pesos.sum())
            if soma <= 0.0 or not np.isfinite(soma):
                escolhida = int(candidatas[self.rng_np.integers(candidatas.size)])
            else:
                sorteio = self.rng_np.random() * soma
                escolhida = int(candidatas[np.searchsorted(np.cumsum(pesos), sorteio)])

            naovisitadas[escolhida] = False
            rota.append(escolhida)
            atual = escolhida

        # a construcao consultou a linha de atracao de cada passo restrita aos
        # candidatos: declarado aqui para que o modo 'esforco' cobre tambem o
        # trabalho da formiga, e nao so o do 2-opt
        instancia.registrar_consultas(n * vizinhos.shape[1])
        return self._canonizar(rota)


if __name__ == '__main__':
    import os
    from instancia import Instancia, PASTA_INSTANCIAS

    instancia = Instancia(os.path.join(PASTA_INSTANCIAS, 'eil51.tsp'))
    caixeiro = Caixeiro()

    _rota, custo_guloso = caixeiro.referencia_gulosa(instancia)
    ic('referencia gulosa', custo_guloso)

    for nome, funcao in (('AG', caixeiro.ag_alg),
                         ('PSO', caixeiro.pso_alg),
                         ('ACO', caixeiro.aco_alg)):
        rota, custo, iteracoes, avaliacoes, tempo = funcao(
            instancia, busca_local='2opt', semente=42)
        ic(nome, custo, iteracoes, avaliacoes, round(tempo, 2))