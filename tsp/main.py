import os
import csv
import numpy as np
import matplotlib.pyplot as plt

from instancia import Instancia, PASTA_INSTANCIAS, listar_instancias
from metaheuristicas import Caixeiro

DIR = os.path.dirname(os.path.abspath(__file__))

linha = '=' * 78

# Semente base. A repeticao r usa SEMENTE_BASE + r, entao qualquer rodada do
# comparativo pode ser reproduzida exatamente.
SEMENTE_BASE = 42

# Acima disso, o 2-opt completo e o ACO ficam lentos e o menu avisa.
AVISO_INSTANCIA_GRANDE = 300

METRICAS_DISPONIVEIS = {
    '1': (None, 'Declarada no arquivo (mantem o otimo conhecido valido)'),
    '2': ('EUC_REAL', 'Euclidiana sem arredondamento'),
    '3': ('CHEBYSHEV', 'Chebyshev (maior deslocamento entre x e y)'),
    '4': ('MINKOWSKI', 'Minkowski (ordem p definida na classe Instancia)'),
}

# "Busca local" e o refinamento aplicado DEPOIS que a meta-heuristica decide a
# rota: o 2-opt desfaz cruzamentos trocando duas arestas de lugar. A opcao 1
# desliga esse refinamento e mede a meta-heuristica sozinha -- e o que permite
# separar o merito do AG/PSO/ACO do merito do 2-opt.
BUSCAS_DISPONIVEIS = {
    '1': (None, 'Nao refinar (so o AG/PSO/ACO decidem a rota)'),
    '2': ('2opt', '2-opt completo: desfaz cruzamentos testando todos os pares'),
    '3': ('2opt_vizinhos', '2-opt rapido: testa so os vizinhos proximos '
                           '(use em instancia grande)'),
}

# Em que unidade o orcamento e cobrado. 'avaliacoes' conta rotas completas;
# 'esforco' converte tambem as consultas de aresta do 2-opt para a mesma escala
# (1 avaliacao = n consultas). Rodar os dois e o experimento que mostra quanto
# da vantagem de um algoritmo memetico vem da busca local.
MODOS_ORCAMENTO_DISPONIVEIS = {
    '1': ('avaliacoes', 'Avaliacoes de rota (classico - o refino sai quase de graca)'),
    '2': ('esforco', 'Esforco total (cobra tambem as consultas do 2-opt)'),
}

ORCAMENTOS_DISPONIVEIS = {
    '1': (5000, '5.000 avaliacoes de rota (rapido)'),
    '2': (20000, '20.000 avaliacoes de rota (padrao)'),
    '3': (50000, '50.000 avaliacoes de rota'),
    '4': (200000, '200.000 avaliacoes de rota (demorado)'),
}

REPETICOES_DISPONIVEIS = {
    '1': (1, '1 execucao (rapido, mas nao mede a variabilidade)'),
    '2': (3, '3 execucoes por algoritmo'),
    '3': (5, '5 execucoes por algoritmo (conclusao mais defensavel)'),
}

# Como o PSO foi adaptado de continuo para combinatorio. Aparece so quando o
# PSO e escolhido sozinho; no comparativo vale o padrao da classe.
MODOS_PSO_DISPONIVEIS = {
    '1': ('chaves', 'Chaves aleatorias (mantem as equacoes originais do PSO)'),
    '2': ('trocas', 'Sequencia de trocas (opera direto sobre a permutacao)'),
}


def escolher_instancia(diretorio=PASTA_INSTANCIAS):
    """Menu de instancias que ja devolve o objeto carregado.

    Carregar aqui, e nao no programa principal, e o que permite tratar o erro
    sem derrubar o programa: instancia grande demais ou com formato de matriz
    nao suportado volta para o menu em vez de estourar um traceback.
    """
    arquivos = listar_instancias(diretorio)

    if not arquivos:
        print(f'Nenhum arquivo .tsp encontrado em {diretorio}')
        return None

    print(f"""{linha}
Selecao de Instancia
{linha}""")
    for i, arquivo in enumerate(arquivos):
        print(f'{i + 1}. {arquivo}')
    print(linha)

    while True:
        escolha = input('Digite o numero da instancia (0 para sair): ')
        if escolha == '0':
            return None
        if not (escolha.isdigit() and 1 <= int(escolha) <= len(arquivos)):
            print('Opcao invalida!')
            continue

        caminho = os.path.join(diretorio, arquivos[int(escolha) - 1])
        try:
            instancia = Instancia(caminho)
        except (ValueError, IndexError) as erro:
            print(f'\nNao foi possivel usar esta instancia:\n  {erro}\n'
                  f'Escolha outra.\n')
            continue

        # A metrica alternativa so existe se houver coordenadas para recalcular.
        if instancia.coordenadas is not None:
            metrica = escolher_opcao('Metrica de Distancia', METRICAS_DISPONIVEIS)
            if metrica:
                instancia = Instancia(caminho, metrica=metrica)
        else:
            print('Instancia com matriz de pesos pronta: os pesos JA SAO o '
                  'problema, nao ha metrica a escolher.')

        if instancia.dimensao > AVISO_INSTANCIA_GRANDE:
            print(f'\nAtencao: {instancia.dimensao} cidades. Prefira o 2-opt '
                  f'rapido e orcamento de 5.000 avaliacoes, senao a execucao '
                  f'passa de vários minutos.')
        return instancia


def escolher_opcao(titulo, opcoes):
    """Menu generico: opcoes e um dict {chave: (valor_interno, rotulo)}."""
    print(f"""{linha}
{titulo}
{linha}""")
    for chave, (_, rotulo) in opcoes.items():
        print(f'{chave}. {rotulo}')
    print(linha)

    while True:
        escolha = input('Digite o numero da opcao: ')
        if escolha in opcoes:
            return opcoes[escolha][0]
        print('Opcao invalida!')


def relatorio_exec(algoritmo, resultado, instancia, referencia=None,
                   parametros=None):
    """Relatorio de uma execucao. Custo vem primeiro porque e o objetivo; o
    esforco vem depois, porque so faz sentido lido junto com a qualidade."""
    if resultado is None or resultado[0] is None:
        print(f'{algoritmo}: nenhuma rota valida produzida')
        return False

    rota, custo, iteracoes, avaliacoes, tempo = resultado
    esforco = f'{avaliacoes + instancia.consultas / instancia.dimensao:.0f}'
    gap = instancia.gap(custo)
    texto_gap = f'{gap:+.2f}%' if gap is not None else 'indisponivel'

    print(f"""{linha}
Resultados para {algoritmo}:
- Custo da rota: {instancia.formatar_custo(custo)}
- Gap sobre o otimo conhecido: {texto_gap}
- Iteracoes/Geracoes: {iteracoes}
- Avaliacoes de rota: {avaliacoes}
- Consultas de aresta (refinamento): {instancia.consultas}
- Esforco total (aval. + consultas/n): {esforco}
- Tempo de execucao: {tempo:.3f}s""")
    if referencia is not None:
        ganho = 100.0 * (referencia - custo) / referencia
        print(f'- Referencia (vizinho mais proximo): '
              f'{instancia.formatar_custo(referencia)} -> ganho de {ganho:+.2f}%')
    if parametros:
        print(f'- Parametros: {parametros}')
    print(linha)
    return True


def executar(funcao, instancia, extras, busca_local, orcamento, semente,
             modo_orcamento='avaliacoes'):
    """Chamada unica, com os mesmos argumentos para qualquer algoritmo. Toda a
    variacao entre tecnicas mora em `extras`, que vem da tabela de despacho."""
    return funcao(instancia, busca_local=busca_local, orcamento=orcamento,
                  semente=semente, modo_orcamento=modo_orcamento, **extras)


def resumir_repeticoes(nome, custos, tempos, avaliacoes, instancia):
    media = float(np.mean(custos))
    return {
        'nome': nome,
        'melhor': float(min(custos)),
        'media': media,
        'pior': float(max(custos)),
        'desvio': float(np.std(custos)),
        'gap': instancia.gap(float(min(custos))),
        'gap_medio': instancia.gap(media),
        'tempo': float(np.mean(tempos)),
        'avaliacoes': int(np.mean(avaliacoes)),
        'execucoes': len(custos),
    }


def imprimir_tabela(resumos, instancia, referencia=None):
    """Tabela comparativa. Media e desvio importam mais que o melhor valor:
    tecnica estocastica que acerta o otimo uma vez em cinco nao e melhor que a
    que entrega dois pontos acima sempre -- e a diferenca entre as duas so
    aparece no desvio."""
    print(f'\n{linha}')
    print(f'COMPARATIVO - {instancia.nome} ({instancia.dimensao} cidades) | '
          f'metrica {instancia.metrica}')
    if instancia.otimo_conhecido is not None and instancia.metrica_oficial:
        print(f'Otimo conhecido: {instancia.formatar_custo(instancia.otimo_conhecido)}')
    else:
        print('Otimo conhecido indisponivel nesta metrica: gap desligado.')
    if referencia is not None:
        print(f'Referencia (vizinho mais proximo, {instancia.dimensao} avaliacoes): '
              f'{instancia.formatar_custo(referencia)}')
    print(linha)

    print(f'{"Algoritmo":<20}{"Melhor":>10}{"Media":>10}{"Pior":>10}'
          f'{"Desvio":>9}{"Gap":>9}{"Aval.":>9}{"Tempo(s)":>10}')
    print('-' * 78)

    for r in sorted(resumos, key=lambda x: x['media']):
        gap = f'{r["gap"]:+.2f}%' if r['gap'] is not None else '-'
        print(f'{r["nome"]:<20}'
              f'{instancia.formatar_custo(r["melhor"]):>10}'
              f'{r["media"]:>10.1f}'
              f'{instancia.formatar_custo(r["pior"]):>10}'
              f'{r["desvio"]:>9.1f}'
              f'{gap:>9}'
              f'{r["avaliacoes"]:>9}'
              f'{r["tempo"]:>10.2f}')
    print(linha)


def exportar_csv(resumos, instancia, contexto):
    """Grava a tabela em CSV ao lado do codigo. A apresentacao pede evidencia, e
    copiar numeros do terminal na mao e onde erro de transcricao aparece."""
    nome_arquivo = os.path.join(DIR, f'resultados_{instancia.nome}.csv')
    with open(nome_arquivo, 'w', newline='', encoding='utf-8') as f:
        escritor = csv.writer(f, delimiter=';')
        escritor.writerow(['instancia', 'cidades', 'metrica', 'orcamento',
                           'refinamento', 'otimo', 'referencia_gulosa',
                           'algoritmo', 'execucoes', 'melhor', 'media', 'pior',
                           'desvio', 'gap_melhor', 'gap_medio', 'avaliacoes',
                           'tempo_s'])
        for r in sorted(resumos, key=lambda x: x['media']):
            escritor.writerow([
                instancia.nome, instancia.dimensao, instancia.metrica,
                f'{contexto["orcamento"]} '
                f'({contexto.get("modo_orcamento", "avaliacoes")})',
                contexto['busca_local'] or 'nenhum',
                instancia.otimo_conhecido if instancia.metrica_oficial else '',
                f'{contexto["referencia"]:.2f}' if contexto.get('referencia') else '',
                r['nome'], r['execucoes'],
                f'{r["melhor"]:.2f}', f'{r["media"]:.2f}', f'{r["pior"]:.2f}',
                f'{r["desvio"]:.2f}',
                f'{r["gap"]:.4f}' if r['gap'] is not None else '',
                f'{r["gap_medio"]:.4f}' if r['gap_medio'] is not None else '',
                r['avaliacoes'], f'{r["tempo"]:.3f}',
            ])
    print(f'Tabela exportada para {nome_arquivo}')


# ======================================================================
# GRAFICOS
# ======================================================================
# Paleta fixa por algoritmo: a mesma cor identifica a tecnica na barra e na
# curva de convergencia, para os dois graficos poderem ser lidos juntos.
CORES = {
    'AG': '#1F77B4',
    'PSO': '#FF7F0E',
    'ACO': '#2CA02C',
}
COR_OTIMO = '#111111'
COR_REFERENCIA = '#8C8C8C'


def cor_de(nome):
    return CORES.get(nome, '#666666')


def gerar_grafico_comparativo(resumos, instancia, contexto):
    """Tres paineis: custo, gap e tempo.

    Paineis separados pelo mesmo motivo do desafio anterior: as escalas nao se
    comparam. Custo esta na casa das centenas, gap em unidades percentuais e
    tempo em segundos com uma ordem de grandeza de diferenca entre as tecnicas.
    Junta-los num eixo unico esconderia justamente o que interessa.
    """
    if not resumos:
        print('Nenhum resultado para plotar.')
        return

    resumos = sorted(resumos, key=lambda x: x['media'])
    nomes = [r['nome'] for r in resumos]
    cores = [cor_de(n) for n in nomes]
    referencia = contexto.get('referencia')

    fig, eixos = plt.subplots(1, 3, figsize=(17, 5.5))
    fig.suptitle(
        f'{instancia.nome} ({instancia.dimensao} cidades) | metrica '
        f'{instancia.metrica} | orcamento {contexto["orcamento"]} '
        f'({contexto.get("modo_orcamento", "avaliacoes")}) | '
        f'refinamento: {contexto["busca_local"] or "nenhum"}', fontsize=12)

    # --- painel 1: custo (media com faixa melhor-pior) ---
    eixo = eixos[0]
    medias = [r['media'] for r in resumos]
    # Barras de erro assimetricas: distancia da media ao melhor e ao pior. Em
    # algoritmo estocastico a faixa e a informacao, nao o ponto.
    #
    # O max(0.0, ...) nao e paranoia: quando as execucoes dao exatamente o mesmo
    # custo, np.mean pode devolver um valor 1e-14 abaixo do minimo por
    # arredondamento binario, e o matplotlib recusa yerr negativo. Aparecia so
    # em metrica de custo fracionario, onde os valores nao sao inteiros.
    erro_baixo = [max(0.0, r['media'] - r['melhor']) for r in resumos]
    erro_alto = [max(0.0, r['pior'] - r['media']) for r in resumos]
    eixo.bar(nomes, medias, color=cores,
             yerr=[erro_baixo, erro_alto], capsize=4, ecolor='#333333')

    marcos = []
    if instancia.otimo_conhecido is not None and instancia.metrica_oficial:
        eixo.axhline(instancia.otimo_conhecido, color=COR_OTIMO, linestyle='--',
                     linewidth=1.2)
        marcos.append(instancia.otimo_conhecido)
        eixo.plot([], [], color=COR_OTIMO, linestyle='--',
                  label=f'Otimo ({instancia.formatar_custo(instancia.otimo_conhecido)})')
    if referencia is not None:
        eixo.axhline(referencia, color=COR_REFERENCIA, linestyle=':', linewidth=1.6)
        marcos.append(referencia)
        eixo.plot([], [], color=COR_REFERENCIA, linestyle=':',
                  label=f'Vizinho mais proximo ({instancia.formatar_custo(referencia)})')
    if marcos:
        eixo.legend(fontsize=8, loc='upper left')

    eixo.set_title('Custo da rota (media, faixa = melhor..pior)')

    # Eixo TRUNCADO, e o rotulo diz isso. Comecando em zero, 426 e 452 viram
    # duas barras visualmente identicas -- a diferenca de 6% que separa o
    # vencedor da referencia desaparece justamente no grafico que deveria
    # mostra-la. Truncar sem avisar seria enganoso; truncar avisando e o unico
    # jeito de a escala servir para algo.
    piso_real = min(medias + marcos)
    piso = piso_real * 0.97
    teto = min(max(medias + marcos) * 1.03, piso_real * 1.8)
    eixo.set_ylim(piso, teto)
    eixo.set_ylabel('Custo (eixo truncado)')

    for i, m in enumerate(medias):
        if m > teto:
            eixo.annotate(f'{m:.0f}\nfora da escala',
                          xy=(i, piso + (teto - piso) * 0.80), ha='center',
                          fontsize=8, color='white', weight='bold')
        else:
            # anota acima do TOPO DA BARRA DE ERRO, nao do topo da barra: o
            # rotulo colidia com o tracinho do pior caso
            eixo.annotate(f'{m:.1f}', xy=(i, m + erro_alto[i]), xytext=(0, 8),
                          textcoords='offset points', ha='center', fontsize=9)

    # --- painel 2: gap (ou excesso, quando nao ha otimo valido) ---
    eixo = eixos[1]
    if all(r['gap_medio'] is not None for r in resumos):
        valores = [r['gap_medio'] for r in resumos]
        eixo.set_title('Gap medio sobre o otimo conhecido')
        eixo.set_ylabel('Gap (%)')
    else:
        # sem otimo valido (metrica trocada ou instancia sem .opt.tour), a
        # referencia gulosa assume o papel de base de comparacao
        base = referencia or min(r['media'] for r in resumos)
        valores = [100.0 * (r['media'] - base) / base for r in resumos]
        eixo.set_title('Ganho sobre a referencia gulosa\n(otimo indisponivel)')
        eixo.set_ylabel('Diferenca (%) - negativo e melhor')
        eixo.axhline(0, color=COR_REFERENCIA, linewidth=1.0)

    eixo.bar(nomes, valores, color=cores)
    # folga vertical: sem ela o rotulo de uma barra negativa fica cortado na
    # borda inferior do painel
    eixo.margins(y=0.18)
    for i, v in enumerate(valores):
        eixo.annotate(f'{v:+.1f}%', xy=(i, v),
                      xytext=(0, 5 if v >= 0 else -13),
                      textcoords='offset points', ha='center', fontsize=9)

    # --- painel 3: tempo ---
    eixo = eixos[2]
    tempos = [r['tempo'] for r in resumos]
    eixo.bar(nomes, tempos, color=cores)
    eixo.set_title('Tempo medio por execucao')
    eixo.set_ylabel('Segundos')
    eixo.margins(y=0.15)
    for i, t in enumerate(tempos):
        eixo.annotate(f'{t:.2f}s', xy=(i, t), xytext=(0, 4),
                      textcoords='offset points', ha='center', fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.show()


def gerar_grafico_convergencia(curvas, instancia, contexto):
    """Melhor custo x avaliacoes consumidas.

    O eixo x nunca e iteracoes: um AG de populacao 60 e um ACO de 25 formigas
    avancariam no mesmo ritmo aparente gastando orcamentos completamente
    diferentes. Ele e a unidade que esta pagando a conta -- avaliacoes ou
    esforco, conforme o modo escolhido.
    """
    if not curvas:
        return

    referencia = contexto.get('referencia')
    plt.figure(figsize=(12, 6.5))
    plt.title(f'Convergencia - {instancia.nome} | orcamento '
              f'{contexto["orcamento"]} ({contexto.get("modo_orcamento", "avaliacoes")}) '
              f'| refinamento: {contexto["busca_local"] or "nenhum"}', fontsize=12)

    piso = instancia.otimo_conhecido if instancia.metrica_oficial else None
    if piso is None:
        piso = min(min(p['melhor'] for p in h) for h in curvas.values())

    unidade = 'esforco' if contexto.get('modo_orcamento') == 'esforco' else 'avaliacoes'
    for nome, historico in curvas.items():
        xs = [p.get(unidade, p['avaliacoes']) for p in historico]
        plt.plot(xs, [p['melhor'] for p in historico], color=cor_de(nome),
                 linewidth=1.8, label=nome)
        # A linha pontilhada e o custo MEDIO da populacao. A distancia entre as
        # duas e a diversidade que ainda existe: quando colam, a populacao virou
        # copia do melhor individuo e o algoritmo parou de explorar.
        plt.plot(xs, [p['medio'] for p in historico], color=cor_de(nome),
                 linewidth=0.8, linestyle=':', alpha=.45)

    if instancia.otimo_conhecido is not None and instancia.metrica_oficial:
        plt.axhline(instancia.otimo_conhecido, color=COR_OTIMO, linestyle='--',
                    linewidth=1.2, label='Otimo conhecido')
    if referencia is not None:
        plt.axhline(referencia, color=COR_REFERENCIA, linestyle=':',
                    linewidth=1.6, label='Vizinho mais proximo')

    plt.ylim(piso * 0.98, piso * 1.35)
    plt.grid(alpha=.25)
    plt.xlabel('Esforco consumido (aval. + consultas/n)' if unidade == 'esforco'
               else 'Avaliacoes de rota consumidas')
    plt.ylabel('Custo (linha cheia: melhor | pontilhada: media da populacao)')
    plt.legend(fontsize=9, loc='upper right')
    plt.tight_layout()
    plt.show()


# ======================================================================
# PROGRAMA
# ======================================================================

if __name__ == '__main__':
    print(f"Desafio do Caixeiro Viajante {'=' * 46}")

    instancia = escolher_instancia()
    if instancia is None:
        print('Nenhuma instancia carregada. Encerrando.')
        exit()

    solver = Caixeiro()

    # A referencia gulosa e calculada uma vez e reaproveitada em todo relatorio.
    _rota_guloso, referencia = solver.referencia_gulosa(instancia)
    print(f'Referencia do vizinho mais proximo: '
          f'{instancia.formatar_custo(referencia)}')

    # Tabela de despacho. O terceiro elemento sao os parametros que
    # diferenciam a entrada, e nao um argumento a mais na chamada.
    ALGORITMOS_BASE = {
        '1': ('AG', solver.ag_alg, {}),
        '2': ('PSO', solver.pso_alg, {}),
        '3': ('ACO', solver.aco_alg, {}),
    }

    ultimos_resumos = []
    ultimo_contexto = {}

    while True:
        print('\nMenu - Escolha o algoritmo que deseja testar')
        print(linha)
        print("""1 - AG  - Algoritmo Genetico
2 - PSO - Enxame de Particulas
3 - ACO - Colonia de Formigas
8 - Todos (comparativo com repeticoes, graficos e tabela)
9 - Exportar o ultimo comparativo em CSV
0 - Sair
        """)

        escolha = input('Digite o numero de sua escolha: ')

        if escolha == '0':
            print('Encerrando...')
            break

        elif escolha in ALGORITMOS_BASE:
            nome, funcao, extras = ALGORITMOS_BASE[escolha]
            extras = dict(extras)

            if nome == 'PSO':
                extras['modo'] = escolher_opcao('Adaptacao do PSO ao TSP',
                                                MODOS_PSO_DISPONIVEIS)

            busca_local = escolher_opcao('Refinamento por Busca Local',
                                         BUSCAS_DISPONIVEIS)
            modo_orcamento = escolher_opcao('Unidade do Orcamento',
                                            MODOS_ORCAMENTO_DISPONIVEIS)
            orcamento = escolher_opcao('Tamanho do Orcamento',
                                       ORCAMENTOS_DISPONIVEIS)
            contexto = {'orcamento': orcamento, 'busca_local': busca_local,
                        'referencia': referencia, 'modo_orcamento': modo_orcamento}

            print(f'\nExecutando {nome}...')
            resultado = executar(funcao, instancia, extras, busca_local,
                                 orcamento, SEMENTE_BASE, modo_orcamento)

            evolucao = solver.ultima_evolucao
            rotulo = f'{nome} [refino={busca_local or "nenhum"}]'

            if relatorio_exec(rotulo, resultado, instancia, referencia=referencia,
                              parametros=evolucao['parametros'] if evolucao else None):
                gerar_grafico_convergencia({nome: evolucao['historico']},
                                           instancia, contexto)
                # destaca as 3 arestas mais longas: em TSP euclidiano aresta
                # longa costuma ser sintoma de cruzamento remanescente
                instancia.exibir_rota(resultado[0], algoritmo=rotulo,
                                      custo=resultado[1], destacar_piores=3)

        elif escolha == '8':
            busca_local = escolher_opcao('Refinamento por Busca Local '
                                         '(aplicado a todos)', BUSCAS_DISPONIVEIS)
            modo_orcamento = escolher_opcao('Unidade do Orcamento (aplicada a todos)',
                                            MODOS_ORCAMENTO_DISPONIVEIS)
            orcamento = escolher_opcao('Tamanho do Orcamento (aplicado a todos)',
                                       ORCAMENTOS_DISPONIVEIS)
            repeticoes = escolher_opcao('Repeticoes por Algoritmo',
                                        REPETICOES_DISPONIVEIS)
            contexto = {'orcamento': orcamento, 'busca_local': busca_local,
                        'referencia': referencia, 'modo_orcamento': modo_orcamento}

            resumos = []
            curvas = {}
            melhor_geral = {'custo': float('inf'), 'rota': None, 'nome': ''}

            for chave in sorted(ALGORITMOS_BASE):
                nome, funcao, extras = ALGORITMOS_BASE[chave]
                print(f'\nExecutando {nome} ({repeticoes}x)...')

                custos, tempos, avaliacoes = [], [], []
                for r in range(repeticoes):
                    resultado = executar(funcao, instancia, extras, busca_local,
                                         orcamento, SEMENTE_BASE + r,
                                         modo_orcamento)
                    rota, custo, _iter, aval, tempo = resultado
                    custos.append(custo)
                    tempos.append(tempo)
                    avaliacoes.append(aval)

                    print(f'  execucao {r + 1}: custo '
                          f'{instancia.formatar_custo(custo)} em {tempo:.2f}s')

                    if custo < melhor_geral['custo']:
                        melhor_geral = {'custo': custo, 'rota': rota, 'nome': nome}
                    # guarda a curva da PRIMEIRA execucao: todas usam a mesma
                    # semente base, entao a curva e reproduzivel e comparavel
                    if r == 0:
                        curvas[nome] = solver.ultima_evolucao['historico']

                resumos.append(resumir_repeticoes(nome, custos, tempos,
                                                  avaliacoes, instancia))

            imprimir_tabela(resumos, instancia, referencia=referencia)
            ultimos_resumos = resumos
            ultimo_contexto = contexto

            gerar_grafico_comparativo(resumos, instancia, contexto)
            gerar_grafico_convergencia(curvas, instancia, contexto)

            if melhor_geral['rota'] is not None:
                instancia.exibir_rota(
                    melhor_geral['rota'],
                    algoritmo=f'melhor rota do comparativo - {melhor_geral["nome"]}',
                    custo=melhor_geral['custo'], destacar_piores=3)

        elif escolha == '9':
            if not ultimos_resumos:
                print('Rode a opcao 8 antes de exportar.')
            else:
                exportar_csv(ultimos_resumos, instancia, ultimo_contexto)

        else:
            print('Escolha invalida.')