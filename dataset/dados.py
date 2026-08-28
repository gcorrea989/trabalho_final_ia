import os
import csv
import numpy as np
import pandas as pd
from icecream import ic

DIR = os.path.dirname(os.path.abspath(__file__))
PASTA_BASES = os.path.join(DIR, 'bases')


class BaseCredito():
    """A base de concessao de credito lida de um arquivo tabular.

    Mesmo papel que o Labirinto e a Instancia tiveram nos desafios anteriores:
    os modelos NAO leem o arquivo nem decidem o que fazer com valor faltante.
    Eles pedem `dividir()` e recebem treino e teste ja limpos. Trocar o
    tratamento de faltantes ou a regra de descarte de coluna nao exige mexer em
    nenhum modelo.
    """

    COLUNA_ID = 'ID'
    COLUNA_ALVO = 'Y'

    # ------------------------------------------------------------------
    # SENTINELAS: esta base NAO tem celula vazia. Ela tem valores CODIFICADOS
    # que significam "nao se aplica" ou "sem informacao": -999, -997, -9999,
    # -9997. Sao os numeros que aparecem em blocos inteiros de colunas nas
    # amostras.
    #
    # Deixa-los como numero e o erro mais caro que se pode cometer aqui:
    #  - a media de uma coluna com -9999 vira lixo, e a padronizacao junto;
    #  - a regressao logistica le -9999 como "muito baixo", nao como "ausente",
    #    e o coeficiente aprende a distancia entre -9999 e 2.27;
    #  - a arvore ate sobrevive (corta abaixo de -900 e isola o grupo), o que
    #    explica por que arvore e boosting sofrem menos com isso do que modelo
    #    linear. Esse contraste e um dos resultados do experimento.
    # ------------------------------------------------------------------
    SENTINELAS = (-9999.0, -9997.0, -999.0, -997.0)

    # O -1 e caso separado e por isso NAO entra na lista acima por padrao. Nas
    # amostras ele aparece em colunas de razao ao lado de valores legitimos
    # (0.923, 1.0), o que sugere "sem historico para calcular" -- informacao
    # util, e nao ausencia. Ligar `tratar_menos_um=True` move o -1 para faltante
    # e permite medir se a decisao muda o resultado.
    SENTINELA_DUVIDOSA = -1.0

    # Colunas de texto com mais categorias que isso sao descartadas em vez de
    # codificadas: one-hot de alta cardinalidade explode a largura da matriz e
    # quase sempre vira ruido.
    MAX_CATEGORIAS = 15

    # ------------------------------------------------------------------
    # QUAL CLASSE E O EVENTO. Precisao, recall e F1 sao metricas de UMA classe,
    # e por padrao o sklearn usa a classe 1. Quando o 1 e a MAIORIA, essas tres
    # metricas passam a medir o acerto no caso facil e ficam altas sem que o
    # modelo detecte nada do que interessa.
    #
    # Medido na base real: com 79% de Y=1, o modelo campeao teve F1 0.8842 e a
    # referencia trivial ("responda 1 sempre") teve F1 0.8830. Empate tecnico
    # com um modelo que nao olha nenhuma coluna.
    #
    # Por isso o alvo e REMAPEADO: o evento vira 1 e o resto vira 0, e as
    # metricas passam a falar da classe que se quer detectar. 'minoritaria'
    # escolhe automaticamente a classe rara, que e o caso normal em credito
    # (inadimplencia, fraude, perda). Passar 0 ou 1 forca a escolha para quem
    # conhece o dicionario de dados.
    # ------------------------------------------------------------------
    EVENTO_PADRAO = 'minoritaria'

    # Coluna com ausencia acima disso e descartada em vez de imputada. Imputar a
    # mediana de 0,1% das linhas para preencher os outros 99,9% nao recupera
    # informacao: inventa uma coluna quase constante e ainda gasta uma vaga de
    # atributo. A base real tem 36 colunas acima de 50% e algumas acima de 99%.
    LIMITE_AUSENCIA = 0.95

    # Teto de memoria da matriz de atributos (linhas x colunas x 4 bytes em
    # float32). Acima disso o programa EXIGE amostragem em vez de tentar e
    # travar a maquina -- mesma logica do limite de cidades no desafio do TSP.
    LIMITE_MEMORIA_GB = 3.0

    def __init__(self, arquivo, amostra=None, semente=42, evento=None,
                 tratar_menos_um=False, descartar_redundantes=True):
        self.arquivo = arquivo
        self.nome = os.path.basename(arquivo).split('.')[0]
        self.semente = semente
        self.tratar_menos_um = tratar_menos_um

        self.quadro = self._carregar(amostra)
        self.alvo_original = self.quadro[self.COLUNA_ALVO].astype(int)
        self.atributos = self.quadro.drop(
            columns=[c for c in (self.COLUNA_ID, self.COLUNA_ALVO)
                     if c in self.quadro.columns])

        self.classe_evento = self._definir_evento(evento or self.EVENTO_PADRAO)
        self.alvo = (self.alvo_original == self.classe_evento).astype(int)

        self.diagnostico = {}
        self._codificar_texto()
        self._marcar_faltantes()
        self._descartar_muito_faltantes()
        if descartar_redundantes:
            self._descartar_redundantes()

        # preenchidos por preparar_divisao()
        self.X_treino = self.X_teste = None
        self.y_treino = self.y_teste = None
        self.fracao_teste = None

    def _definir_evento(self, evento):
        """Decide qual valor de Y e o evento a detectar e avisa em voz alta.

        Avisar importa porque a escolha muda a leitura de tres das seis metricas
        do relatorio. Quem conhece o significado de Y deve conferir esta linha
        antes de acreditar em qualquer recall.
        """
        contagem = self.alvo_original.value_counts()
        if evento == 'minoritaria':
            escolhido = int(contagem.idxmin())
        else:
            escolhido = int(evento)
            if escolhido not in contagem.index:
                raise ValueError(
                    f'{self.nome}: a coluna {self.COLUNA_ALVO} nao tem o valor '
                    f'{escolhido}. Valores presentes: {list(contagem.index)}.')

        proporcao = 100.0 * contagem[escolhido] / len(self.alvo_original)
        print(f'Evento a detectar: {self.COLUNA_ALVO}={escolhido} '
              f'({proporcao:.2f}% das linhas). Precisao, recall e F1 se referem '
              f'a esta classe.')
        if proporcao > 50:
            print('  ATENCAO: o evento escolhido e a classe MAIORITARIA. '
                  'Recall e F1 vao parecer altos mesmo sem o modelo aprender nada.')
        return escolhido

    # ==================================================================
    # LEITURA
    # ==================================================================

    @staticmethod
    def _detectar_separador(arquivo):
        """Descobre o separador lendo o comeco do arquivo.

        A base pode chegar como .csv com virgula, .csv com ponto-e-virgula
        (padrao brasileiro) ou .txt com tabulacao. Sniffar e mais barato que
        errar e ler 700 colunas como uma so.
        """
        with open(arquivo, 'r', encoding='utf-8', errors='ignore') as f:
            amostra = f.read(64 * 1024)
        try:
            return csv.Sniffer().sniff(amostra, delimiters=';,\t|').delimiter
        except csv.Error:
            # sem consenso: chuta o candidato mais frequente na primeira linha
            primeira = amostra.splitlines()[0]
            return max(';,\t|', key=primeira.count)

    @staticmethod
    def _contar_linhas(arquivo):
        with open(arquivo, 'rb') as f:
            return sum(bloco.count(b'\n')
                       for bloco in iter(lambda: f.read(1024 * 1024), b''))

    def _carregar(self, amostra):
        separador = self._detectar_separador(self.arquivo)

        cabecalho = pd.read_csv(self.arquivo, sep=separador, nrows=0)
        n_colunas = len(cabecalho.columns)
        total_linhas = self._contar_linhas(self.arquivo) - 1

        if self.COLUNA_ALVO not in cabecalho.columns:
            raise ValueError(
                f'{self.nome}: nao encontrei a coluna alvo "{self.COLUNA_ALVO}". '
                f'Ajuste BaseCredito.COLUNA_ALVO.')

        memoria_total = total_linhas * n_colunas * 4 / 1024 ** 3
        print(f'Base: {self.nome} | {total_linhas} linhas x {n_colunas} colunas '
              f'| separador "{separador}" | ~{memoria_total:.2f} GB em float32')

        if amostra is None and memoria_total > self.LIMITE_MEMORIA_GB:
            raise ValueError(
                f'{self.nome} ocuparia {memoria_total:.1f} GB, acima do limite de '
                f'{self.LIMITE_MEMORIA_GB} GB. Escolha uma amostra de linhas no '
                f'menu (ou aumente BaseCredito.LIMITE_MEMORIA_GB).')

        pular = None
        if amostra is not None and amostra < total_linhas:
            # Amostra ALEATORIA, nao as primeiras N linhas. Arquivo de credito
            # costuma vir ordenado por data ou por safra; pegar o inicio pegaria
            # um periodo especifico e a amostra deixaria de representar a base.
            gerador = np.random.default_rng(self.semente)
            manter = set(gerador.choice(total_linhas, size=amostra, replace=False))
            pular = lambda i: i > 0 and (i - 1) not in manter
            print(f'Amostrando {amostra} de {total_linhas} linhas (semente '
                  f'{self.semente}).')

        quadro = pd.read_csv(self.arquivo, sep=separador, skiprows=pular,
                             low_memory=False)

        # float32 corta a memoria pela metade sem perda relevante: os valores
        # aqui tem no maximo 10 casas e nenhuma conta acumula erro.
        for coluna in quadro.columns:
            if coluna == self.COLUNA_ID:
                continue
            if pd.api.types.is_float_dtype(quadro[coluna]):
                quadro[coluna] = quadro[coluna].astype(np.float32)

        return quadro

    # ==================================================================
    # LIMPEZA
    # ==================================================================

    def _codificar_texto(self):
        """One-hot nas colunas de texto de baixa cardinalidade.

        Na amostra que vi a base e toda numerica, mas isso nao esta garantido em
        todas as safras do arquivo. Codificar aqui, e nao no pipeline de cada
        modelo, mantem a largura da matriz identica para os quatro modelos -- se
        cada um codificasse do seu jeito, os numeros deixariam de ser comparaveis.
        """
        texto = [c for c in self.atributos.columns
                 if not pd.api.types.is_numeric_dtype(self.atributos[c])]
        if not texto:
            self.diagnostico['colunas_texto'] = 0
            return

        codificar, descartar = [], []
        for coluna in texto:
            if self.atributos[coluna].nunique(dropna=True) <= self.MAX_CATEGORIAS:
                codificar.append(coluna)
            else:
                descartar.append(coluna)

        if descartar:
            self.atributos = self.atributos.drop(columns=descartar)
        if codificar:
            self.atributos = pd.get_dummies(self.atributos, columns=codificar,
                                            dummy_na=True, dtype=np.float32)

        self.diagnostico['colunas_texto'] = len(texto)
        self.diagnostico['texto_codificado'] = len(codificar)
        self.diagnostico['texto_descartado'] = len(descartar)
        print(f'Colunas de texto: {len(texto)} ({len(codificar)} codificadas, '
              f'{len(descartar)} descartadas por cardinalidade)')

    def _marcar_faltantes(self):
        """Troca os codigos de ausencia por NaN e mede o estrago.

        A contagem por coluna nao e curiosidade: coluna com 95% de sentinela nao
        tem informacao para imputar, e imputar a media dos 5% restantes inventa
        dado. O relatorio mostra quais sao para a decisao ser consciente.
        """
        sentinelas = list(self.SENTINELAS)
        if self.tratar_menos_um:
            sentinelas.append(self.SENTINELA_DUVIDOSA)

        numericas = self.atributos.select_dtypes(include=[np.number]).columns
        antes = int(self.atributos[numericas].isna().sum().sum())

        mascara = self.atributos[numericas].isin(sentinelas)
        self.atributos[numericas] = self.atributos[numericas].mask(mascara)

        depois = int(self.atributos[numericas].isna().sum().sum())
        taxa = self.atributos.isna().mean()

        self.diagnostico['faltantes_originais'] = antes
        self.diagnostico['faltantes_por_sentinela'] = depois - antes
        self.diagnostico['taxa_faltante'] = taxa
        self.diagnostico['sentinelas_usadas'] = sentinelas
        self.diagnostico['colunas_muito_faltantes'] = int((taxa > 0.5).sum())

        total = self.atributos.shape[0] * self.atributos.shape[1]
        print(f'Faltantes: {antes} celulas vazias no arquivo + '
              f'{depois - antes} sentinelas convertidas = '
              f'{100.0 * depois / max(total, 1):.1f}% da matriz')
        print(f'Colunas com mais de 50% de ausencia: '
              f'{self.diagnostico["colunas_muito_faltantes"]}')

    def _descartar_muito_faltantes(self):
        """Descarta coluna com ausencia acima de LIMITE_AUSENCIA."""
        taxa = self.atributos.isna().mean()
        vazias = [c for c in self.atributos.columns
                  if taxa[c] > self.LIMITE_AUSENCIA]
        if vazias:
            self.atributos = self.atributos.drop(columns=vazias)
        self.diagnostico['muito_faltantes'] = len(vazias)
        print(f'Colunas descartadas por ausencia acima de '
              f'{100 * self.LIMITE_AUSENCIA:.0f}%: {len(vazias)}')

    def _descartar_redundantes(self):
        """Remove colunas constantes e colunas duplicadas.

        Constante nao separa ninguem: entra no modelo como peso morto e, na
        padronizacao, como divisao por desvio zero. Duplicada e pior no modelo
        linear -- duas colunas identicas dividem o mesmo coeficiente ao meio e o
        efeito real da variavel fica escondido nas duas metades.

        A deteccao de duplicatas usa HASH por coluna. Comparar 700 colunas duas
        a duas seria 245 mil comparacoes de vetores inteiros; agrupar por hash e
        conferir so dentro do grupo resolve numa passada.
        """
        antes = self.atributos.shape[1]

        constantes = [c for c in self.atributos.columns
                      if self.atributos[c].nunique(dropna=False) <= 1]
        if constantes:
            self.atributos = self.atributos.drop(columns=constantes)

        assinaturas = {}
        duplicadas = []
        for coluna in self.atributos.columns:
            chave = hash(self.atributos[coluna].values.tobytes())
            if chave in assinaturas:
                original = assinaturas[chave]
                if self.atributos[coluna].equals(self.atributos[original]):
                    duplicadas.append(coluna)
                    continue
            assinaturas[chave] = coluna
        if duplicadas:
            self.atributos = self.atributos.drop(columns=duplicadas)

        self.diagnostico['constantes'] = len(constantes)
        self.diagnostico['duplicadas'] = len(duplicadas)
        print(f'Colunas descartadas: {len(constantes)} constantes + '
              f'{len(duplicadas)} duplicadas -> {antes} viraram '
              f'{self.atributos.shape[1]}')

    # ==================================================================
    # INTERFACE DE CONSULTA
    # ==================================================================

    @property
    def n_linhas(self):
        return self.atributos.shape[0]

    @property
    def n_colunas(self):
        return self.atributos.shape[1]

    @property
    def taxa_positivos(self):
        return float(self.alvo.mean())

    @property
    def rotulo_evento(self):
        return f'{self.COLUNA_ALVO}={self.classe_evento} (evento)'

    @property
    def rotulo_nao_evento(self):
        outros = sorted(set(self.alvo_original.unique()) - {self.classe_evento})
        texto = ','.join(str(v) for v in outros)
        return f'{self.COLUNA_ALVO}={texto} (nao-evento)'

    def preparar_divisao(self, fracao_teste=0.2, semente=None, silencioso=False):
        """Divide em treino e teste UMA vez, de forma estratificada.

        Estratificada porque a base e desbalanceada: numa divisao aleatoria
        simples a proporcao de positivos no teste oscila e as metricas de
        modelos diferentes deixam de ser comparaveis entre si.

        A divisao acontece ANTES de qualquer imputacao ou padronizacao. Calcular
        media para imputar usando o conjunto inteiro vazaria informacao do teste
        para o treino e inflaria o resultado -- por isso imputador e escalador
        vivem dentro do Pipeline de cada modelo, que so ve o treino.

        `semente` permite REPARTIR a mesma base. Com os modelos treinando de
        forma deterministica, a particao e a unica fonte de variacao que sobra:
        repetir o experimento com sementes diferentes e o que mede se a
        diferenca entre dois modelos e real ou sorte de um sorteio.
        """
        from sklearn.model_selection import train_test_split

        self.fracao_teste = fracao_teste
        semente = self.semente if semente is None else semente
        self.X_treino, self.X_teste, self.y_treino, self.y_teste = train_test_split(
            self.atributos, self.alvo, test_size=fracao_teste,
            random_state=semente, stratify=self.alvo)

        # numa rodada com varias particoes esta linha se repete identica a cada
        # reparticao (os tamanhos e a estratificacao nao mudam), entao quem
        # repete pede silencio
        if not silencioso:
            print(f'Divisao: {len(self.X_treino)} treino / {len(self.X_teste)} '
                  f'teste | eventos: {100 * self.y_treino.mean():.2f}% treino, '
                  f'{100 * self.y_teste.mean():.2f}% teste')
        return self.X_treino, self.X_teste, self.y_treino, self.y_teste

    def colunas_mais_faltantes(self, quantidade=10):
        taxa = self.diagnostico.get('taxa_faltante')
        if taxa is None:
            return []
        presentes = [c for c in taxa.index if c in self.atributos.columns]
        return taxa[presentes].sort_values(ascending=False).head(quantidade)

    def resumo(self):
        print(f"""{'-' * 78}
Resumo da base {self.nome}
- Linhas: {self.n_linhas}
- Atributos utilizaveis: {self.n_colunas}
- Evento: {self.rotulo_evento} -> {100 * self.taxa_positivos:.2f}% das linhas
- Sentinelas tratadas como ausencia: {self.diagnostico.get('sentinelas_usadas')}
- Colunas com >50% de ausencia: {self.diagnostico.get('colunas_muito_faltantes')}
{'-' * 78}""")


def listar_bases(diretorio=PASTA_BASES):
    """Arquivos tabulares da pasta de bases."""
    if not os.path.isdir(diretorio):
        return []
    extensoes = ('.csv', '.txt', '.tsv', '.csv.gz', '.txt.gz')
    return sorted(f for f in os.listdir(diretorio) if f.endswith(extensoes))


if __name__ == '__main__':
    # Rodar direto valida a leitura e imprime o diagnostico de cada base.
    for nome in listar_bases():
        try:
            base = BaseCredito(os.path.join(PASTA_BASES, nome), amostra=20000)
            base.resumo()
            ic(base.colunas_mais_faltantes(5))
        except ValueError as erro:
            print(f'RECUSADA: {erro}')