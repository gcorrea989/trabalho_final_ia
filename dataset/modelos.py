import time
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.inspection import permutation_importance
from icecream import ic


class Analista():
    """Os modelos supervisionados de concessao de credito.

    Mesmo desenho do Teseu e do Caixeiro:

    ASSINATURA UNIFORME
        alg(base, ajustar=False, limiar='padrao', semente=None, **params)

    RETORNO UNIFORME
        (modelo, metricas, tentativas, tempo)
        modelo = None sinaliza falha, mantendo a mesma aridade.

    `tentativas` e o analogo de "iteracoes/avaliacoes" dos desafios anteriores:
    quantas configuracoes de hiperparametro foram treinadas. E o que impede
    comparar um modelo que testou 12 combinacoes com outro que testou 1 como se
    tivessem custado o mesmo.

    O detalhe do experimento (grade percorrida, metricas antes do ajuste,
    importancias, curva ROC) sai por canal lateral em `ultimo_experimento`, pelo
    mesmo motivo de sempre: nao inflar a tupla que o menu e o comparativo
    consomem.
    """

    SEMENTE = 42

    # Fatia do TREINO reservada para escolher hiperparametro e limiar. Nao e o
    # teste: usar o teste para escolher qualquer coisa e escolher a resposta da
    # prova antes de fazer a prova, e a metrica final deixa de valer.
    FRACAO_VALIDACAO = 0.2

    # ------------------------------------------------------------------
    # METRICA PRINCIPAL: AUC-ROC.
    #
    # Acuracia esta no relatorio, mas nao decide nada. Com ~12% de positivos, um
    # modelo que responde "nao concede" para todo mundo acerta 88% -- e nao
    # detecta um unico caso. A referencia trivial existe no relatorio justamente
    # para deixar esse numero visivel ao lado dos outros.
    #
    # AUC mede a ordenacao (a chance de um positivo receber score maior que um
    # negativo) e nao depende de limiar, o que a torna comparavel entre modelos.
    # O KS entra junto porque e o indicador que o mercado de credito usa: a maior
    # distancia entre as distribuicoes de bons e maus.
    # ------------------------------------------------------------------
    METRICA_PRINCIPAL = 'auc'

    # Custo relativo dos dois erros. Nao sao simetricos em credito: conceder a
    # quem nao paga perde o principal; recusar quem pagaria perde a margem. A
    # proporcao 5:1 e uma HIPOTESE de negocio -- trocar aqui muda qual limiar o
    # modo 'custo' escolhe, e e assim que uma decisao de negocio entra no modelo
    # sem retreinar nada.
    CUSTO_FALSO_NEGATIVO = 5.0
    CUSTO_FALSO_POSITIVO = 1.0

    LIMIAR_PADRAO = 0.5

    # ------------------------------------------------------------------
    # IMPORTANCIA POR PERMUTACAO. O HistGradientBoosting nao expoe
    # `feature_importances_`, e ele e justamente o modelo que costuma vencer --
    # o relatorio ficava sem a parte de interpretacao para o melhor pipeline.
    #
    # A permutacao mede o que interessa de verdade: embaralha UMA coluna e ve
    # quanto a AUC piora. Se nao piora, a coluna nao estava sendo usada. Vale
    # para qualquer modelo, mas custa uma predicao por coluna por repeticao --
    # com 507 colunas e 3 repeticoes sao ~1.500 predicoes, e por isso roda numa
    # AMOSTRA do teste, nao no teste inteiro.
    #
    # Ressalva de leitura: com colunas correlacionadas (esta base tem 147
    # duplicatas exatas antes da limpeza) a permutacao DILUI a importancia entre
    # as irmas. Embaralhar uma delas nao machuca o modelo, que continua lendo a
    # outra. Logo importancia baixa aqui nao prova que a variavel e inutil --
    # prova que ela e substituivel.
    # ------------------------------------------------------------------
    PERMUTACAO_AMOSTRA = 5000
    PERMUTACAO_REPETICOES = 3

    # Numero de faixas da tabela de ganhos. 10 (decis) e o padrao de credito.
    FAIXAS_GANHO = 10

    def __init__(self):
        # Estrategias em dicionario, como as vizinhancas do labirinto e as
        # buscas locais do TSP.
        self.limiares = {
            'padrao': self._limiar_fixo,
            'f1': self._limiar_por_f1,
            'custo': self._limiar_por_custo,
        }

        # Grades pequenas de proposito: sem validacao cruzada, cada combinacao e
        # um treino completo. Grade grande com uma unica particao de validacao
        # nao acha o melhor modelo, acha o que deu sorte naquela particao.
        self.grades = {
            'Regressao Logistica': {
                'modelo__C': [0.01, 0.1, 1.0],
                'modelo__class_weight': [None, 'balanced'],
            },
            'Arvore de Decisao': {
                'modelo__max_depth': [4, 8, 16],
                'modelo__min_samples_leaf': [1, 50],
                'modelo__class_weight': [None, 'balanced'],
            },
            # Grade da floresta deliberadamente curta: cada combinacao sao 100
            # arvores treinadas, e o custo domina o experimento inteiro. Ficam as
            # duas decisoes que mais mexem no resultado -- profundidade (controla
            # decoreba) e peso de classe (controla o vies para a maioria).
            'Random Forest': {
                'modelo__max_depth': [None, 12],
                'modelo__class_weight': [None, 'balanced'],
            },
            'Gradient Boosting': {
                'modelo__learning_rate': [0.05, 0.1],
                'modelo__max_leaf_nodes': [31, 63],
                'modelo__l2_regularization': [0.0, 1.0],
            },
        }

        self.ultimo_experimento = None

    # ==================================================================
    # METRICAS
    # ==================================================================

    def _metricas(self, y_verdadeiro, probabilidade, limiar):
        """Todas as metricas de uma vez, a partir do score continuo.

        O score vem separado do rotulo predito porque limiar e DECISAO, nao
        propriedade do modelo: o mesmo modelo com limiar 0.5 e com limiar 0.2
        tem a mesma AUC e recall completamente diferentes.
        """
        predito = (probabilidade >= limiar).astype(int)
        matriz = confusion_matrix(y_verdadeiro, predito, labels=[0, 1])
        vn, fp, fn, vp = matriz.ravel()

        falso_positivo, verdadeiro_positivo, _ = roc_curve(y_verdadeiro, probabilidade)

        return {
            'acuracia': accuracy_score(y_verdadeiro, predito),
            'precisao': precision_score(y_verdadeiro, predito, zero_division=0),
            'recall': recall_score(y_verdadeiro, predito, zero_division=0),
            'f1': f1_score(y_verdadeiro, predito, zero_division=0),
            'auc': roc_auc_score(y_verdadeiro, probabilidade),
            'ks': float(np.max(verdadeiro_positivo - falso_positivo)),
            'limiar': float(limiar),
            'matriz': (int(vn), int(fp), int(fn), int(vp)),
            'custo': float(fn * self.CUSTO_FALSO_NEGATIVO
                           + fp * self.CUSTO_FALSO_POSITIVO),
            'roc': (falso_positivo.tolist(), verdadeiro_positivo.tolist()),
        }

    def ganhos_por_faixa(self, y_verdadeiro, probabilidade, faixas=None):
        """Tabela de ganhos: ordena pelo score e fatia a populacao em faixas.

        E o relatorio que o mercado de credito usa, e responde algo que a matriz
        de confusao nao responde: o modelo nao decide, ele ORDENA. A matriz
        mostra o resultado de UM limiar; esta tabela mostra o valor do
        ordenamento inteiro, limiar nenhum.

        Por faixa:
          taxa    - % de eventos dentro da faixa
          lift    - quantas vezes a taxa da faixa supera a taxa geral
          captura - % de todos os eventos que caiu nesta faixa ou acima dela

        Faixa 1 = os scores mais altos. Um modelo util concentra evento no topo:
        lift alto na faixa 1 caindo monotonicamente ate a faixa 10. Se o lift
        oscilar, o ordenamento nao e confiavel mesmo com AUC razoavel.
        """
        faixas = faixas or self.FAIXAS_GANHO
        y_verdadeiro = np.asarray(y_verdadeiro)
        probabilidade = np.asarray(probabilidade)

        ordem = np.argsort(probabilidade)[::-1]
        y_ordenado = y_verdadeiro[ordem]
        score_ordenado = probabilidade[ordem]

        total_eventos = int(y_ordenado.sum())
        taxa_geral = y_verdadeiro.mean()
        if total_eventos == 0 or taxa_geral == 0:
            return []

        # array_split lida com divisao nao exata (30.000/10 e redondo, mas a base
        # inteira nao sera) sem descartar linha nenhuma
        blocos = np.array_split(np.arange(len(y_ordenado)), faixas)

        tabela, acumulado = [], 0
        for numero, bloco in enumerate(blocos, start=1):
            eventos = int(y_ordenado[bloco].sum())
            acumulado += eventos
            taxa = eventos / len(bloco)
            tabela.append({
                'faixa': numero,
                'linhas': len(bloco),
                'eventos': eventos,
                'taxa': float(taxa),
                'lift': float(taxa / taxa_geral),
                'captura': float(acumulado / total_eventos),
                'score_minimo': float(score_ordenado[bloco].min()),
            })
        return tabela

    # ---- escolha de limiar (sempre na validacao, nunca no teste) ----

    def _limiar_fixo(self, y_validacao, probabilidade):
        return self.LIMIAR_PADRAO

    def _limiar_por_f1(self, y_validacao, probabilidade):
        """Limiar que maximiza F1 na validacao.

        Em base desbalanceada o 0.5 e arbitrario: ele vem da suposicao de
        classes de tamanho igual, que aqui e falsa. Varrer o limiar costuma
        multiplicar o recall sem retreinar nada.
        """
        return self._varrer_limiar(y_validacao, probabilidade,
                                   lambda m: -m['f1'])

    def _limiar_por_custo(self, y_validacao, probabilidade):
        """Limiar que minimiza o custo esperado dos erros (5:1)."""
        return self._varrer_limiar(y_validacao, probabilidade,
                                   lambda m: m['custo'])

    def _varrer_limiar(self, y_validacao, probabilidade, penalidade):
        melhor, melhor_valor = self.LIMIAR_PADRAO, float('inf')
        for limiar in np.linspace(0.02, 0.98, 49):
            valor = penalidade(self._metricas(y_validacao, probabilidade, limiar))
            if valor < melhor_valor:
                melhor, melhor_valor = float(limiar), valor
        return melhor

    # ==================================================================
    # PIPELINES
    # ==================================================================

    def _montar_pipeline(self, construtor, escalar, imputar, params):
        """Monta o pipeline de um modelo.

        Cada modelo declara o que PRECISA, e e por isso que "pipeline" e a
        resposta certa aqui em vez de um pre-processamento unico:

        - imputacao: obrigatoria para modelo linear e para as arvores do
          sklearn nas versoes anteriores a 1.3. O boosting por histograma trata
          ausencia NATIVAMENTE (aprende para que lado o NaN desce em cada corte),
          entao imputar nele seria jogar informacao fora.
        - `add_indicator=True`: junto com a mediana, entra uma coluna binaria
          "este valor estava ausente". Em credito a ausencia e informativa --
          nao ter historico e um fato sobre o cliente, nao um buraco no dado.
        - escala: so o modelo linear precisa. Arvore compara valores dentro da
          mesma coluna, entao padronizar nao muda nenhum corte.
        """
        etapas = []
        if imputar:
            etapas.append(('imputador', SimpleImputer(strategy='median',
                                                      add_indicator=True)))
        if escalar:
            etapas.append(('escala', StandardScaler()))
        etapas.append(('modelo', construtor()))
        return Pipeline(etapas)

    @staticmethod
    def _aceita(construtor, parametro):
        """Se a classe do sklearn instalado aceita este parametro.

        `class_weight` no HistGradientBoosting so existe a partir do sklearn 1.4.
        Perguntar em vez de assumir evita que o programa quebre em ambiente com
        versao anterior.

        Pergunta ao OBJETO via get_params(), nao a assinatura do `construtor`:
        construtor e um lambda que embrulha a classe, e a assinatura de um lambda
        sem argumentos e vazia. Inspecionar o lambda respondia "nao aceita" para
        TODOS os parametros, a grade chegava vazia no ParameterGrid e o ajuste
        rodava uma unica configuracao sem reclamar de nada -- o menu dizia
        "ajuste: sim" e nada era ajustado.
        """
        return parametro in construtor().get_params()

    # ==================================================================
    # EXPERIMENTO (o miolo compartilhado pelos quatro modelos)
    # ==================================================================

    def _experimento(self, nome, base, construtor, escalar, imputar,
                     ajustar, limiar_modo, semente, params):
        """Treina, ajusta se pedido, escolhe limiar e mede no teste.

        Sequencia, que e a resposta a "qual foi o pipeline":
          1. separa validacao DENTRO do treino;
          2. treina a configuracao padrao e mede na validacao;
          3. se ajustar, percorre a grade e guarda a melhor por AUC de validacao;
          4. escolhe o limiar na validacao, reusando o score ja calculado;
          5. RETREINA a vencedora no treino completo (treino + validacao);
          6. mede uma unica vez no teste.

        O passo 5 existe porque descartar a validacao depois de usar seria jogar
        20% dos dados fora; o passo 6 acontece uma vez so, para o numero final
        nao ser contaminado por escolha nenhuma.
        """
        if base.X_treino is None:
            raise ValueError('Chame base.preparar_divisao() antes de treinar.')

        semente = self.SEMENTE if semente is None else semente
        inicio = time.perf_counter()

        X_treino, X_validacao, y_treino, y_validacao = train_test_split(
            base.X_treino, base.y_treino, test_size=self.FRACAO_VALIDACAO,
            random_state=semente, stratify=base.y_treino)

        def treinar(configuracao):
            pipeline = self._montar_pipeline(construtor, escalar, imputar, params)
            pipeline.set_params(**configuracao)
            pipeline.fit(X_treino, y_treino)
            probabilidade = pipeline.predict_proba(X_validacao)[:, 1]
            return probabilidade, self._metricas(y_validacao, probabilidade,
                                                 self.LIMIAR_PADRAO)

        probabilidade_padrao, metricas_padrao = treinar({})
        melhor_config = {}
        melhor_valor = metricas_padrao[self.METRICA_PRINCIPAL]
        # a probabilidade do vencedor e GUARDADA aqui: sem isso, escolher o
        # limiar exigiria treinar a configuracao vencedora de novo, um treino
        # inteiro a mais por modelo -- o que na Random Forest custa dezenas de
        # segundos para reproduzir um resultado que ja tinhamos em maos
        melhor_probabilidade = probabilidade_padrao
        busca = [({}, melhor_valor)]

        if ajustar:
            grade = {chave: valores
                     for chave, valores in self.grades.get(nome, {}).items()
                     # descarta parametro que a versao instalada nao conhece
                     if self._aceita(construtor, chave.split('__')[-1])}
            for configuracao in ParameterGrid(grade):
                probabilidade, metricas = treinar(configuracao)
                valor = metricas[self.METRICA_PRINCIPAL]
                busca.append((dict(configuracao), valor))
                if valor > melhor_valor:
                    melhor_config = dict(configuracao)
                    melhor_valor = valor
                    melhor_probabilidade = probabilidade

        # limiar escolhido na validacao, com o score do modelo vencedor
        limiar = self.limiares[limiar_modo](y_validacao, melhor_probabilidade)

        # retreino no treino completo e medicao unica no teste
        modelo = self._montar_pipeline(construtor, escalar, imputar, params)
        modelo.set_params(**melhor_config)
        modelo.fit(base.X_treino, base.y_treino)
        probabilidade_teste = modelo.predict_proba(base.X_teste)[:, 1]
        metricas = self._metricas(base.y_teste, probabilidade_teste, limiar)
        # fora de _metricas de proposito: a varredura de limiar chama _metricas
        # 49 vezes, e recalcular a tabela de ganhos em cada uma seria desperdicio
        metricas['faixas'] = self.ganhos_por_faixa(base.y_teste, probabilidade_teste)

        tempo = time.perf_counter() - inicio
        self.ultimo_experimento = {
            'modelo': nome,
            'parametros': melhor_config or 'padrao da biblioteca',
            'ajustado': bool(ajustar),
            'tentativas': len(busca),
            'busca': busca,
            'metricas_validacao_padrao': metricas_padrao,
            'auc_validacao': melhor_valor,
            'limiar_modo': limiar_modo,
        }

        # A permutacao custa uma predicao por coluna por repeticao. Numa rodada
        # com varias particoes ela seria refeita a cada uma para produzir
        # praticamente a mesma lista, entao quem chama pode desligar.
        if params.get('importancias', True):
            importancias, origem = self._importancias(modelo, base)
        else:
            importancias, origem = None, None
        self.ultimo_experimento['importancias'] = importancias
        self.ultimo_experimento['importancias_origem'] = origem
        return modelo, metricas, len(busca), tempo

    def _importancias(self, pipeline, base):
        """Top 15 atributos, com a origem do numero declarada.

        Tres caminhos, em ordem de preco:
          coeficientes    - regressao. |coef| das colunas padronizadas, que por
                            isso sao comparaveis entre si.
          impureza        - arvore e floresta. `feature_importances_`, o ganho
                            acumulado nos cortes. Vem de graca do treino.
          permutacao      - o resto (boosting). Embaralha cada coluna e mede a
                            queda de AUC. Custa caro, mas e o unico jeito de
                            interpretar o modelo que costuma vencer.

        Devolve (lista, origem) porque a origem MUDA a interpretacao: impureza e
        vies do treino, permutacao e efeito medido no teste. Apresentar os dois
        como "importancia" sem dizer qual e qual e enganoso.
        """
        modelo = pipeline.named_steps['modelo']

        if 'imputador' in pipeline.named_steps:
            nomes = list(pipeline.named_steps['imputador'].get_feature_names_out(
                base.X_treino.columns))
        else:
            nomes = list(base.X_treino.columns)

        if hasattr(modelo, 'coef_'):
            pesos = np.abs(modelo.coef_[0])
            origem = 'coeficientes padronizados'
        elif hasattr(modelo, 'feature_importances_'):
            pesos = np.asarray(modelo.feature_importances_)
            origem = 'ganho de impureza (treino)'
        else:
            pesos, origem = self._importancias_permutacao(pipeline, base)
            if pesos is None:
                return None, None

        ordem = np.argsort(pesos)[::-1][:15]
        return [(nomes[i], float(pesos[i])) for i in ordem], origem

    def _importancias_permutacao(self, pipeline, base):
        """Queda de AUC ao embaralhar cada coluna, numa amostra do teste."""
        try:
            tamanho = min(self.PERMUTACAO_AMOSTRA, len(base.X_teste))
            X = base.X_teste.iloc[:tamanho]
            y = base.y_teste.iloc[:tamanho]
            resultado = permutation_importance(
                pipeline, X, y, scoring='roc_auc',
                n_repeats=self.PERMUTACAO_REPETICOES,
                random_state=self.SEMENTE, n_jobs=-1)
            return resultado.importances_mean, (
                f'permutacao: queda de AUC em {tamanho} linhas do teste')
        except Exception as erro:
            # nao derrubar o experimento inteiro por causa do relatorio
            print(f'  (importancia por permutacao indisponivel: {erro})')
            return None, None

    # ==================================================================
    # REFERENCIA TRIVIAL
    # ==================================================================

    def referencia_trivial(self, base):
        """Modelo que responde sempre a classe majoritaria.

        NAO e um dos modelos comparados -- e a linha que denuncia a acuracia.
        Ele nao detecta um unico positivo, tem AUC 0.5 (ordenacao aleatoria) e
        ainda assim exibe a acuracia mais alta que muita gente reporta como
        resultado.
        """
        modelo = DummyClassifier(strategy='most_frequent')
        modelo.fit(base.X_treino, base.y_treino)
        probabilidade = modelo.predict_proba(base.X_teste)[:, 1]
        return self._metricas(base.y_teste, probabilidade, self.LIMIAR_PADRAO)

    # ==================================================================
    # MODELOS
    # ==================================================================

    def logistica_alg(self, base, ajustar=False, limiar='padrao', semente=None,
                      **params):
        """Regressao Logistica: fronteira linear sobre os atributos padronizados.

        Entra como o modelo interpretavel do conjunto -- cada coeficiente e uma
        direcao com sinal, o que em credito importa para justificar recusa. Em
        troca, e o mais sensivel a todo o resto do pipeline: exige imputacao,
        exige escala e nao captura interacao entre variaveis a menos que alguem
        a construa na mao.

        `max_iter` alto porque com centenas de colunas correlacionadas o lbfgs
        nao converge no default de 100 e o sklearn passa a avisar a cada treino.
        """
        semente = self.SEMENTE if semente is None else semente
        construtor = lambda: LogisticRegression(max_iter=1000,
                                                random_state=semente)
        return self._experimento('Regressao Logistica', base, construtor,
                                 escalar=True, imputar=True, ajustar=ajustar,
                                 limiar_modo=limiar, semente=semente, params=params)

    def arvore_alg(self, base, ajustar=False, limiar='padrao', semente=None,
                   **params):
        """Arvore de Decisao unica: cortes sucessivos em uma variavel por vez.

        E a mais legivel de todas (da para desenhar a regra) e a que mais
        depende do ajuste: sem limite de profundidade ela decora o treino e
        chega perto de AUC 0.5 no teste. E o modelo em que a diferenca
        "antes e depois do ajuste" aparece com mais clareza.
        """
        semente = self.SEMENTE if semente is None else semente
        construtor = lambda: DecisionTreeClassifier(random_state=semente)
        return self._experimento('Arvore de Decisao', base, construtor,
                                 escalar=False, imputar=True, ajustar=ajustar,
                                 limiar_modo=limiar, semente=semente, params=params)

    def floresta_alg(self, base, ajustar=False, limiar='padrao', semente=None,
                     **params):
        """Random Forest: muitas arvores em amostras e subconjuntos de colunas.

        A media de arvores descorrelacionadas corrige justamente o defeito da
        arvore unica (variancia alta). Com centenas de colunas anonimas e o
        modelo que exige menos decisao de pre-processamento para ir bem.

        `n_jobs=-1` porque cada arvore e independente: esta e a unica paralelizacao
        de graca do conjunto.
        """
        semente = self.SEMENTE if semente is None else semente
        # 100 arvores, nao 200. Medido na amostra sintetica: 200 arvores deram
        # AUC 0.9299 contra 0.9157 de 100, custando o dobro do tempo (56s contra
        # 20s). E uma troca CONSCIENTE de 0.014 de AUC por metade do tempo --
        # em base com centenas de milhares de linhas e a diferenca entre minutos
        # e dezenas de minutos. Suba para 200 na chamada se o tempo sobrar.
        construtor = lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                                    random_state=semente)
        return self._experimento('Random Forest', base, construtor,
                                 escalar=False, imputar=True, ajustar=ajustar,
                                 limiar_modo=limiar, semente=semente, params=params)

    def boosting_alg(self, base, ajustar=False, limiar='padrao', semente=None,
                     **params):
        """Gradient Boosting por histograma: arvores rasas em sequencia, cada
        uma corrigindo o erro residual da anterior.

        Duas razoes para ser ele e nao o GradientBoostingClassifier classico:
        agrupa os valores em faixas antes de procurar corte (ordens de grandeza
        mais rapido em base grande) e trata ausencia NATIVAMENTE. E o unico do
        conjunto que roda sem imputador -- o NaN entra como caso do proprio
        corte, e o modelo aprende para que lado ele desce.
        """
        semente = self.SEMENTE if semente is None else semente
        construtor = lambda: HistGradientBoostingClassifier(max_iter=200,
                                                            random_state=semente)
        return self._experimento('Gradient Boosting', base, construtor,
                                 escalar=False, imputar=False, ajustar=ajustar,
                                 limiar_modo=limiar, semente=semente, params=params)


if __name__ == '__main__':
    import os
    from dados import BaseCredito, PASTA_BASES

    base = BaseCredito(os.path.join(PASTA_BASES, 'amostra_sintetica.csv'))
    base.preparar_divisao()
    analista = Analista()

    ic(analista.referencia_trivial(base)['acuracia'])

    for nome, funcao in (('Logistica', analista.logistica_alg),
                         ('Arvore', analista.arvore_alg),
                         ('Floresta', analista.floresta_alg),
                         ('Boosting', analista.boosting_alg)):
        _modelo, metricas, tentativas, tempo = funcao(base, ajustar=False)
        ic(nome, round(metricas['auc'], 4), round(metricas['f1'], 4),
           tentativas, round(tempo, 2))